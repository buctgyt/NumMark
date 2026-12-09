#!/usr/bin/env python3
"""Generate a detectable fit-only sensor-null QIM mechanism control.

The control projects the first 240 dictionary columns onto the intersection
of the frozen spatial-protection subspace's orthogonal complement and the
sensor-input null space.  It recomputes its own Gram, host features, and QIM
embedding.  It is not a masked copy of the frozen TA-QIM field and is not a
same-dictionary ablation.  Evaluation-period values are never opened.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.rp2_da.generate_verify_task_qim_candidate_v1 import (
    BASE, BITS, DATASET_ID, ETA, M, N, RHO, ROOT, SOURCE, TABLE,
    build_operator, decode_record, dither_for, sha256,
)
from src.watermark.payload import encode_payload
from src.watermark.rp2_da.task_qim import QIMSpec, qim_embed_coefficients

OUT = ROOT / "results/rp2_independent_confirmation_v2/downstream/task_qim_comparison"
H_PATH = BASE / "task_grams/sensor_response_fit.npy"


def sensor_null_gram(energy_raw: np.ndarray, sensor_response: np.ndarray,
                     k_inverse: np.ndarray, week_chunk: int = 64) -> np.ndarray:
    """Return D0.T D0 - H.T K^-1 H without materializing the new dictionary."""
    h = np.asarray(sensor_response)
    if h.ndim != 3 or energy_raw.shape != (h.shape[2], h.shape[2]):
        raise ValueError("sensor response and energy Gram dimensions disagree")
    if k_inverse.shape != (h.shape[0], h.shape[0]) or week_chunk < 1:
        raise ValueError("invalid sensor inverse or chunk")
    correction = np.zeros_like(energy_raw, dtype=np.float64)
    for start in range(0, h.shape[1], week_chunk):
        block = np.asarray(h[:, start:start + week_chunk, :], dtype=np.float64)
        mapped = (k_inverse @ block.reshape(h.shape[0], -1)).reshape(block.shape)
        correction += block.reshape(-1, h.shape[2]).T @ mapped.reshape(-1, h.shape[2])
    result = np.asarray(energy_raw, dtype=np.float64) - correction
    return (result + result.T) / 2.0


def project_qs_complement_to_sensor_null(field: np.ndarray, q_s: np.ndarray,
                                         sensors: np.ndarray, k_inverse: np.ndarray,
                                         row_chunk: int = 2048) -> np.ndarray:
    """Project a Q_s-orthogonal field to sensor-null, retaining Q_s protection.

    The input is already in Q_s's orthogonal complement.  With
    K = I - Q_s[sensors] Q_s[sensors].T, the correction is P_s S K^-1 S.T X.
    A new field is returned; no post-hoc scaling or sensor masking is applied.
    """
    out = np.array(field, dtype=np.float64, copy=True)
    solved = k_inverse @ out[sensors]
    small = q_s[sensors].T @ solved
    for start in range(0, out.shape[0], row_chunk):
        out[start:start + row_chunk] += q_s[start:start + row_chunk] @ small
    out[sensors] -= solved
    return out


def sensor_null_adjoint_from_parts(raw_adjoint: np.ndarray, field: np.ndarray,
                                    q_s: np.ndarray, sensors: np.ndarray,
                                    sensor_response: np.ndarray,
                                    k_inverse: np.ndarray) -> np.ndarray:
    """Exact D_null.T X for arbitrary X; unlike apply, X need not be Q_s-null."""
    projected_sensor = field[sensors] - q_s[sensors] @ (q_s.T @ field)
    solved = k_inverse @ projected_sensor
    correction = np.einsum("rmd,rm->d", sensor_response, solved, optimize=True)
    return np.asarray(raw_adjoint, dtype=np.float64) - correction


def inverse_sqrt_positive(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    if values[0] <= 1e-10 * max(1.0, float(values[-1])):
        raise ValueError(f"sensor-null dictionary is rank deficient: min eigenvalue {values[0]:.3g}")
    return (vectors * (1.0 / np.sqrt(values))) @ vectors.T, values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "sensor_null_manifest.json"
    candidate_path = output / "sensor_null_qim.npy"
    owned_paths = (manifest_path, candidate_path, output / "sensor_null_energy_raw.npy",
                   output / "sensor_null_energy_normalized.npy", output / "sensor_null_W.npy")
    if any(path.exists() or path.is_symlink() for path in owned_paths):
        parser.error("refusing to overwrite existing sensor-null output; use a new output directory")
    report: dict = {
        "schema_version": "rp2_sensor_null_qim_control_v1",
        "status": "PREPARING", "method_id": "SENSOR_NULL_QIM_CONTROL",
        "fit_indices": [0, M], "test_access": False, "eval_source_opened": False,
        "candidate_generated": False, "downstream_evaluation": False,
        "control_role": "different_dictionary_mechanism_control_not_same_dictionary_ablation",
    }
    try:
        for path in (SOURCE, TABLE, H_PATH, BASE / "energy_gram/energy_gram.npy"):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        frozen_manifest = json.loads((BASE / "task_qim_formal_candidate/ta_qim_formal_candidate_manifest.json").read_text())
        frozen_hashes = frozen_manifest["inputs"]
        for path, field in ((SOURCE, "source_sha256"), (TABLE, "table_sha256"),
                            (BASE / "energy_gram/energy_gram.npy", "energy_sha256"),
                            (BASE / "energy_gram/energy_gram_normalized.npy", "normalized_energy_sha256")):
            if sha256(path) != frozen_hashes[field]:
                raise ValueError(f"input changed since formal candidate freeze: {path.name}")
        x = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, M) or x.dtype != np.float64:
            raise ValueError("Original fit host must be the frozen float64 field")
        op = build_operator()
        q_s, sensors = op.Q_s, op.sensor_indices
        h_all = np.load(H_PATH, mmap_mode="r", allow_pickle=False)
        if h_all.shape != (sensors.size, M, 480) or h_all.dtype != np.float64:
            raise ValueError("frozen sensor response shape or dtype mismatch")
        h = h_all[:, :, :BITS]
        k = np.eye(sensors.size) - q_s[sensors] @ q_s[sensors].T
        k_values = np.linalg.eigvalsh(k)
        if k_values[0] <= 1e-10:
            raise ValueError("sensor projection is rank deficient")
        k_inverse = np.linalg.solve(k, np.eye(sensors.size))
        e_old = np.load(BASE / "energy_gram/energy_gram.npy", allow_pickle=False)
        e_old_normalized = np.load(BASE / "energy_gram/energy_gram_normalized.npy", allow_pickle=False)
        denominator = N * M * RHO ** 2
        if not np.allclose(e_old / denominator, e_old_normalized, atol=1e-12, rtol=1e-12):
            raise ValueError("frozen field energy normalization disagrees with N*M*rho^2")
        e_raw = sensor_null_gram(e_old[:BITS, :BITS], h, k_inverse)
        e_norm = e_raw / denominator
        w, energy_eigenvalues = inverse_sqrt_positive(e_norm)
        metric_residual = float(np.linalg.norm(w.T @ e_norm @ w - np.eye(BITS), ord=np.inf))
        if metric_residual > 1e-8:
            raise ValueError("sensor-null energy orthogonality failed")
        np.save(output / "sensor_null_energy_raw.npy", e_raw, allow_pickle=False)
        np.save(output / "sensor_null_energy_normalized.npy", e_norm, allow_pickle=False)
        np.save(output / "sensor_null_W.npy", w, allow_pickle=False)

        def adjoint(field: np.ndarray) -> np.ndarray:
            return sensor_null_adjoint_from_parts(op.adjoint(field)[:BITS], field,
                                                  q_s, sensors, h, k_inverse)

        host = np.linalg.solve(e_raw, adjoint(x))
        _, coded = encode_payload(DATASET_ID)
        table_digest = sha256(TABLE)
        step = 2.0 * ETA / np.sqrt(BITS)
        spec = QIMSpec(step, dither_for("embed_001", step, table_digest), BITS)
        embedded, _, feature_delta = qim_embed_coefficients(host, e_norm, w, coded, spec)
        coefficient_delta = embedded - host
        raw_delta = op.apply(np.concatenate((coefficient_delta, np.zeros(BITS, dtype=np.float64))))
        delta = project_qs_complement_to_sensor_null(raw_delta, q_s, sensors, k_inverse)
        del raw_delta
        sensor_residual = float(np.max(np.abs(delta[sensors])))
        if sensor_residual > 1e-12:
            raise ValueError(f"sensor-null projection residual {sensor_residual:.3g} is excessive")
        # Remove only floating-point cancellation at entries analytically zero.
        # This is after a verified joint projection, never a mask of TA-QIM.
        delta[sensors] = 0.0
        qs_residual = float(np.linalg.norm(q_s.T @ delta, ord="fro"))
        delta_norm = float(np.linalg.norm(delta, ord="fro"))
        if qs_residual > 1e-8 * max(1.0, delta_norm):
            raise ValueError("sensor-null field lost frozen spatial protection")
        candidate = np.lib.format.open_memmap(candidate_path, mode="w+", dtype=np.float64, shape=x.shape)
        candidate[:] = x + delta
        candidate.flush()
        rms_actual = float(np.sqrt(np.mean(delta * delta)))
        max_delta = float(np.max(np.abs(delta)))
        del candidate, delta
        reopened = np.load(candidate_path, mmap_mode="r", allow_pickle=False)
        decoded_coefficients = np.linalg.solve(e_raw, adjoint(reopened))
        correct = decode_record(decoded_coefficients, e_norm, w, spec, DATASET_ID)
        original = decode_record(host, e_norm, w, spec, DATASET_ID)
        wrong = {
            f"wrong_{i:03d}": decode_record(decoded_coefficients, e_norm, w,
                QIMSpec(step, dither_for(f"wrong_{i:03d}", step, table_digest), BITS), DATASET_ID)
            for i in range(1, 21)
        }
        wrong_accepts = int(sum(record["accepted"] for record in wrong.values()))
        sensors_exact = bool(np.array_equal(reopened[sensors], x[sensors]))
        energy = float(coefficient_delta @ e_norm @ coefficient_delta)
        energy_relative_error = abs(rms_actual ** 2 - RHO ** 2 * energy) / max(RHO ** 2 * energy, 1e-30)
        passed = (correct["accepted"] and not original["accepted"] and wrong_accepts == 0
                  and sensors_exact and rms_actual <= RHO * ETA * (1.0 + 1e-10)
                  and energy_relative_error < 1e-7)
        report.update({
            "status": "FIT_ONLY_SENSOR_NULL_QIM_READY" if passed else "SENSOR_NULL_QIM_CHECK_FAILED",
            "candidate_generated": True,
            "protocol": {
                "save_format": "float64 .npy", "two_decimal_rounding": False,
                "dataset_id_hex": f"{DATASET_ID:016x}", "encoding": "64-bit ID + CRC16 + repetition-3",
                "coded_bits": BITS, "eta_qim": ETA, "step": step,
                "dither": "same deterministic configuration as frozen TA-QIM; not a secret-key claim",
                "dictionary": "first 240 carriers jointly projected away from Q_s and sensor rows",
                "gram": "E_00 - sum_t H_t.T K^-1 H_t, K=I-Q_s[sensors] Q_s[sensors].T",
                "directions": "principal symmetric inverse square root of normalized sensor-null Gram",
                "numerical_sensor_cleanup": "set analytically zero entries to exact zero after residual <= 1e-12",
            },
            "inputs": {"source_sha256": sha256(SOURCE), "table_sha256": table_digest,
                       "sensor_response_sha256": sha256(H_PATH),
                       "original_energy_sha256": sha256(BASE / "energy_gram/energy_gram.npy")},
            "geometry": {"direction_count": BITS, "minimum_normalized_energy_eigenvalue": float(energy_eigenvalues[0]),
                         "minimum_K_eigenvalue": float(k_values[0]), "energy_orthogonality_inf": metric_residual,
                         "sensor_residual_before_numerical_cleanup_celsius": sensor_residual,
                         "spatial_projection_residual_fro": qs_residual,
                         "sensor_inputs_exactly_equal_to_original": sensors_exact,
                         "analytic_vs_measured_energy_relative_error": energy_relative_error},
            "candidate": {"path": str(candidate_path.relative_to(ROOT)), "sha256": sha256(candidate_path),
                          "shape": list(x.shape), "dtype": "float64", "normalized_energy": energy,
                          "rms_celsius": rms_actual, "max_abs_delta_celsius": max_delta,
                          "theoretical_rms_bound_celsius": RHO * ETA,
                          "max_feature_displacement": float(np.max(np.abs(feature_delta)))},
            "benchmark_constraints": {"rms_limit_celsius": RHO, "max_abs_limit_celsius": 0.01,
                                     "rms_pass": bool(rms_actual <= RHO), "max_abs_pass": bool(max_delta <= 0.01),
                                     "role": "reported separately; an envelope failure does not suppress downstream diagnostics"},
            "blind_detection": {"correct_slot": correct, "original_null": original,
                                "wrong_slots": wrong, "wrong_slot_accept_count": wrong_accepts,
                                "acceptance_rule": "exact 240 coded bits + expected ID + CRC16"},
            "scientific_claim": "mechanism control only; fixed sensor-input pipeline should match Original exactly",
        })
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "manifest": str(manifest_path),
                          "correct_bit_errors": correct["coded_bit_errors"], "rms_celsius": rms_actual,
                          "sensor_inputs_exact": sensors_exact}, ensure_ascii=False))
        return 0 if passed else 2
    except Exception as exc:
        report.update({"status": "BLOCKED_SENSOR_NULL_QIM", "blocker": f"{type(exc).__name__}: {exc}"})
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
