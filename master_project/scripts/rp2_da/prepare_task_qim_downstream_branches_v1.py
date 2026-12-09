#!/usr/bin/env python3
"""Create fit-period QIM controls without changing the frozen TA-QIM candidate.

Task-off uses the first canonical coordinates after energy whitening; random
directions use one fixed Gaussian QR draw after the same whitening. Neither
control reads task Grams or downstream scores. All share the frozen host,
dictionary, payload, dither and QIM step. Sensor-null is generated separately
with an explicitly different sensor-orthogonal dictionary, then included by
``--finalize-only``. This is preparation for an in-sample comparison only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import numpy as np
from scripts.rp2_da.generate_verify_task_qim_candidate_v1 import (
    BASE, BITS, DATASET_ID, FIT_BASIS, M, N, OUT as FORMAL_DIR, ROOT, SOURCE,
    TABLE, TASK_BASIS, build_operator, decode_record, dither_for, sha256,
)
from src.watermark.payload import encode_payload
from src.watermark.rp2_da.task_qim import QIMSpec, qim_embed_coefficients

OUT = ROOT / "results/rp2_independent_confirmation_v2/downstream/task_qim_comparison"
RANDOM_SEED = 20261011


def control_directions(energy: np.ndarray, count: int, seed: int) -> dict[str, np.ndarray]:
    """Return deterministic task-free and random E-orthonormal directions."""
    vals, vecs = np.linalg.eigh((energy + energy.T) / 2)
    if vals[0] <= 0 or not 1 <= count <= energy.shape[0]:
        raise ValueError("Positive-definite energy and a valid direction count are required")
    invsqrt = (vecs / np.sqrt(vals)) @ vecs.T
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(energy.shape[0], count)))
    q *= np.where(np.diag(r) < 0, -1.0, 1.0)
    result = {"task_off": invsqrt[:, :count], "random_direction": invsqrt @ q}
    for w in result.values():
        for j in range(count):
            if w[np.argmax(np.abs(w[:, j])), j] < 0:
                w[:, j] *= -1
        residual = float(np.linalg.norm(w.T @ energy @ w - np.eye(count), ord=np.inf))
        if residual > 1e-8:
            raise RuntimeError(f"Control energy orthonormality failed: {residual}")
    return result


def field_metrics(candidate: np.ndarray, original: np.ndarray, sensors: np.ndarray) -> dict:
    # Chunking avoids holding a second full field in memory during bookkeeping.
    squared, maximum, count = 0.0, 0.0, 0
    for a in range(0, original.shape[1], 64):
        d = np.asarray(candidate[:, a:a + 64]) - np.asarray(original[:, a:a + 64])
        if not np.isfinite(d).all():
            raise RuntimeError("Nonfinite candidate field")
        squared += float(np.sum(d * d))
        maximum = max(maximum, float(np.max(np.abs(d))))
        count += d.size
    sensor_d = np.asarray(candidate[sensors]) - np.asarray(original[sensors])
    return {"rms_celsius": float(np.sqrt(squared / count)),
            "max_abs_delta_celsius": maximum,
            "sensor_rms_celsius": float(np.sqrt(np.mean(sensor_d ** 2))),
            "sensor_max_abs_delta_celsius": float(np.max(np.abs(sensor_d)))}


def finalize(output: Path) -> dict:
    path = output / "branch_manifest.json"
    manifest = json.loads(path.read_text())
    sensor_path = output / "sensor_null_manifest.json"
    sensor = json.loads(sensor_path.read_text())
    row = sensor["candidate"]
    if (sensor["status"] != "FIT_ONLY_SENSOR_NULL_QIM_READY"
            or not sensor["blind_detection"]["correct_slot"]["accepted"]
            or sensor["blind_detection"]["original_null"]["accepted"]
            or sensor["blind_detection"]["wrong_slot_accept_count"] != 0
            or not sensor["geometry"]["sensor_inputs_exactly_equal_to_original"]):
        raise RuntimeError("Sensor-null QIM readback failed")
    if sensor["inputs"]["source_sha256"] != manifest["source_sha256"]:
        raise RuntimeError("Sensor-null and other branches have different Original sources")
    if (sensor["protocol"]["step"] != manifest["shared_qim"]["step"]
            or sensor["protocol"]["dataset_id_hex"] != manifest["shared_qim"]["dataset_id_hex"]
            or sensor["inputs"]["table_sha256"] != manifest["shared_qim"]["table_sha256"]):
        raise RuntimeError("Sensor-null uses a different message, step or carrier table")
    manifest["branches"]["sensor_null"] = {
        **row, "control_type": "sensor_orthogonal_dictionary_qim",
        "manifest": str(sensor_path.relative_to(ROOT)),
        "manifest_sha256": sha256(sensor_path),
        "same_dictionary_as_ta_qim": False,
        "detection": sensor["blind_detection"]["correct_slot"],
    }
    for name, branch in manifest["branches"].items():
        if sha256(ROOT / branch["path"]) != branch["sha256"]:
            raise RuntimeError(f"Changed candidate: {name}")
        branch["physical_benchmark"] = {
            "rms_limit_celsius": 0.00105, "max_abs_limit_celsius": 0.01,
            "rms_within_limit": branch["rms_celsius"] <= 0.00105,
            "max_abs_within_limit": branch["max_abs_delta_celsius"] <= 0.01,
            "scope": "Research comparison limits, not universal scientific safety thresholds",
        }
    if set(manifest["branches"]) != {"ta_qim", "task_off", "random_direction", "sensor_null"}:
        raise RuntimeError("Incomplete branch set")
    manifest["status"] = "FIT_PERIOD_BRANCHES_READY"
    manifest["finalization_script_sha256"] = sha256(Path(__file__))
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.finalize_only:
        result = finalize(output)
        print(result["status"], flush=True)
        return
    manifest_path = output / "branch_manifest.json"
    if manifest_path.exists():
        raise FileExistsError("Refusing to overwrite an existing comparison manifest")
    formal_path = FORMAL_DIR / "ta_qim_formal_candidate_manifest.json"
    formal = json.loads(formal_path.read_text())
    if not formal["blind_detection"]["correct_slot"]["accepted"]:
        raise RuntimeError("Frozen TA-QIM candidate has not passed readback")
    frozen_inputs = {SOURCE: "source_sha256", TABLE: "table_sha256",
                     TASK_BASIS / "W_task_qim.npy": "basis_sha256",
                     BASE / "energy_gram/energy_gram.npy": "energy_sha256",
                     BASE / "energy_gram/energy_gram_normalized.npy": "normalized_energy_sha256"}
    for path, key in frozen_inputs.items():
        if sha256(path) != formal["inputs"][key]:
            raise RuntimeError(f"Frozen input changed: {path}")
    candidate_path = ROOT / formal["candidate"]["path"]
    if sha256(candidate_path) != formal["candidate"]["sha256"]:
        raise RuntimeError("Frozen TA-QIM candidate changed")
    x = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    if x.shape != (N, M) or x.dtype != np.float64:
        raise ValueError("Unexpected Original shape/dtype")
    op = build_operator()
    e_raw = np.load(BASE / "energy_gram/energy_gram.npy", allow_pickle=False)
    e_norm = np.load(BASE / "energy_gram/energy_gram_normalized.npy", allow_pickle=False)
    step = formal["protocol"]["step"]
    spec = QIMSpec(step, dither_for("embed_001", step, formal["inputs"]["table_sha256"]), BITS)
    _, bits = encode_payload(DATASET_ID)
    print("[controls] projecting fit Original", flush=True)
    host = np.linalg.solve(e_raw, op.adjoint(x))
    directions = control_directions(e_norm, BITS, RANDOM_SEED)
    ta = np.load(candidate_path, mmap_mode="r", allow_pickle=False)
    branches = {"ta_qim": {**formal["candidate"],
                           "detection": formal["blind_detection"]["correct_slot"],
                           "formal_manifest": str(formal_path.relative_to(ROOT)),
                           "formal_manifest_sha256": sha256(formal_path),
                           "measured_field_metrics": field_metrics(ta, x, op.sensor_indices)}}
    for name, w in directions.items():
        print(f"[controls] generating {name}", flush=True)
        path = output / f"qim_{name}.npy"
        if path.exists():
            raise FileExistsError(path)
        basis_path = output / f"W_{name}.npy"
        np.save(basis_path, w, allow_pickle=False)
        coefficients, _, _ = qim_embed_coefficients(host, e_norm, w, bits, spec)
        delta = op.apply(coefficients - host)
        candidate = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=x.shape)
        candidate[:] = x + delta
        candidate.flush()
        del candidate, delta
        reopened = np.load(path, mmap_mode="r", allow_pickle=False)
        projected = np.linalg.solve(e_raw, op.adjoint(reopened))
        detected = decode_record(projected, e_norm, w, spec, DATASET_ID)
        original_null = decode_record(host, e_norm, w, spec, DATASET_ID)
        wrong = {f"wrong_{i:03d}": decode_record(
            projected, e_norm, w,
            QIMSpec(step, dither_for(f"wrong_{i:03d}", step, formal["inputs"]["table_sha256"]), BITS),
            DATASET_ID) for i in range(1, 21)}
        metrics = field_metrics(reopened, x, op.sensor_indices)
        if not detected["accepted"] or original_null["accepted"] or any(v["accepted"] for v in wrong.values()):
            raise RuntimeError(f"Readback or null check failed for {name}")
        theoretical_bound = float(formal["candidate"]["theoretical_rms_bound_celsius"])
        if metrics["rms_celsius"] > theoretical_bound + 1e-12:
            raise RuntimeError(f"Energy bound failed for {name}")
        branches[name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                          "shape": list(x.shape), "dtype": "float64", **metrics,
                          "basis_path": str(basis_path.relative_to(ROOT)), "basis_sha256": sha256(basis_path),
                          "detection": detected, "original_null": original_null,
                          "wrong_dither_slots": wrong, "wrong_dither_accept_count": sum(r["accepted"] for r in wrong.values()),
                          "theoretical_rms_bound_celsius": theoretical_bound,
                          "same_dictionary_as_ta_qim": True}
        print(f"[controls] {name}: bit errors={detected['coded_bit_errors']}, RMS={metrics['rms_celsius']:.9g}", flush=True)
    manifest = {"schema_version": "rp2_task_qim_downstream_branches_v1",
                "status": "AWAITING_SENSOR_NULL", "fit_indices": [0, M],
                "eval_source_opened": False, "test_access": False,
                "source_sha256": sha256(SOURCE), "formal_candidate_sha256": formal["candidate"]["sha256"],
                "shared_qim": {"dataset_id_hex": formal["protocol"]["dataset_id_hex"],
                               "coded_bits": BITS, "eta": formal["protocol"]["eta_qim"], "step": step,
                               "table_sha256": formal["inputs"]["table_sha256"],
                               "dither_slot": "embed_001", "random_seed": RANDOM_SEED},
                "definitions": {"task_off": "First 240 canonical directions after symmetric E whitening; no task cost",
                                "random_direction": "One Gaussian QR draw after symmetric E whitening; fixed seed; no selection",
                                "matching": "Same host, payload, dictionary, step, dither and worst-case RMS bound; realized RMS need not be identical",
                                "sensor_null": "Separate sensor-orthogonal dictionary; mechanism comparator, not identical-dictionary ablation"},
                "branches": branches,
                "limitations": ["Fit-period diagnostic; no future-period equivalence claim",
                                "Wrong dither checks are configuration negatives, not calibrated false-positive or security evidence"],
                "script_sha256": sha256(Path(__file__))}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(str(manifest_path), flush=True)


if __name__ == "__main__":
    main()
