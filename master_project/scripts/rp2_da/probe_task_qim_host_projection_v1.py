#!/usr/bin/env python3
"""Probe the host-to-coefficient QIM interface on one fit-only 52-week window.

The probe reads the frozen Original fit matrix only.  It computes a fixed
dictionary projection, performs QIM in coefficient space, and decodes the
result.  It deliberately does not write a watermarked SST matrix, inspect the
evaluation period, or tune parameters from task output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.rp2_da.fitseason_dictionary import FitSeasonDictionaryOperator
from src.watermark.rp2_da.task_qim import QIMSpec, qim_decode_coefficients, qim_embed_coefficients

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy"
OPERATOR = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary/carrier_fit_embed001.npz"
BASE = ROOT / "results/rp2_independent_confirmation_v2/development"
BASIS_DIR = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
SUPPORT_DIR = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
RHO = 0.00105
N = 44219
FIT_WEEKS = 1253
PAIRS = 624
BITS = 240
QUANTIZATION_VALIDITY = "INVALID_SUPPORT_TRUNCATION_AND_ANOMALY_ROUNDING"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--operator", type=Path, default=OPERATOR)
    parser.add_argument("--basis", type=Path, default=BASE / "task_qim_basis")
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--output", type=Path, default=BASE / "task_qim_host_probe")
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    operator_path = args.operator if args.operator.is_absolute() else ROOT / args.operator
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "task_qim_host_probe_manifest.json"
    try:
        for path in (source, operator_path, basis / "W_task_qim.npy", BASE / "energy_gram" / "energy_gram.npy",
                     BASE / "energy_gram" / "energy_gram_normalized.npy"):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        if not np.isfinite(args.eta) or not 0 < args.eta <= 1:
            raise ValueError("eta must be in (0,1] for the registered benchmark")
        x = np.load(source, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, FIT_WEEKS) or x.dtype != np.float64:
            raise ValueError(f"Original fit matrix must have shape ({N},{FIT_WEEKS}) float64")
        with np.load(operator_path, allow_pickle=False) as table:
            op = FitSeasonDictionaryOperator(
                Q_s=np.load(BASIS_DIR / "Q_s.npy", allow_pickle=False),
                Q_tau=np.load(SUPPORT_DIR / "Q_tau_fit.npy", allow_pickle=False),
                J=np.load(SUPPORT_DIR / "J_fit.npy", allow_pickle=False),
                sensor_indices=np.load(BASIS_DIR / "sensor_indices.npy", allow_pickle=False),
                carrier_offsets=table["carrier_offsets"],
                carrier_indices=table["carrier_indices"],
                carrier_signs=table["carrier_signs"],
                coded_signs=table["coded_signs"],
            )
        if op.n_weeks != FIT_WEEKS or op.n_pairs != PAIRS:
            raise ValueError("operator is not the registered fit-season support")
        # One complete 52-week window, antithetic pair representation.  The
        # dictionary's own adjoint applies the fixed spatial/seasonal projectors.
        pair_field = np.zeros((N, PAIRS), dtype=np.float64)
        pair_field[:, :26] = (np.asarray(x[:, op._positive_weeks[:26]]) -
                              np.asarray(x[:, op._negative_weeks[:26]])) / np.sqrt(2.0)
        rhs = op.adjoint_pair(pair_field)
        e_raw = np.asarray(np.load(BASE / "energy_gram" / "energy_gram.npy", allow_pickle=False), dtype=np.float64)
        e_norm = np.asarray(np.load(BASE / "energy_gram" / "energy_gram_normalized.npy", allow_pickle=False), dtype=np.float64)
        w = np.asarray(np.load(basis / "W_task_qim.npy", allow_pickle=False), dtype=np.float64)
        if rhs.shape != (480,) or e_raw.shape != (480, 480) or e_norm.shape != e_raw.shape or w.shape != (480, BITS):
            raise ValueError("fit-only probe dimensions are inconsistent")
        host_coefficients = np.linalg.solve(e_raw, rhs)
        step = 2.0 * args.eta / np.sqrt(BITS)
        rng = np.random.default_rng(args.seed)
        dither = rng.uniform(0.0, step, size=BITS)
        bits = (np.arange(BITS, dtype=np.uint8) * 7 + 3) % 2
        spec = QIMSpec(step=step, dither=dither, bit_count=BITS)
        watermarked_coefficients, target, feature_delta = qim_embed_coefficients(
            host_coefficients, e_norm, w, bits, spec)
        decoded, confidence = qim_decode_coefficients(watermarked_coefficients, e_norm, w, spec)
        # Apply the coefficient delta through the actual field operator and
        # read it back through the same adjoint projection.  This exercises the
        # field path without writing a 44,219 x 1,253 candidate to disk.
        delta_pair = op.apply_pair(watermarked_coefficients - host_coefficients)
        projected_host_pair = op._project_pair_field(pair_field.copy())
        readback_coefficients = np.linalg.solve(e_raw, op.adjoint_pair(projected_host_pair + delta_pair))
        readback_feature_bits, readback_confidence = qim_decode_coefficients(readback_coefficients, e_norm, w, spec)
        readback_error = float(np.linalg.norm(readback_coefficients - watermarked_coefficients, ord=np.inf))
        # Historical diagnostic, NOT a valid storage round trip: this branch
        # truncates a 624-pair perturbation to 26 pairs and rounds anomalies,
        # not physical SST. Preserve its number only with explicit invalidity.
        positive = np.asarray(x[:, op._positive_weeks[:26]]) + delta_pair[:, :26] / np.sqrt(2.0)
        negative = np.asarray(x[:, op._negative_weeks[:26]]) - delta_pair[:, :26] / np.sqrt(2.0)
        rounded_pair = np.zeros_like(pair_field)
        rounded_pair[:, :26] = (np.round(positive, 2) - np.round(negative, 2)) / np.sqrt(2.0)
        rounded_coefficients = np.linalg.solve(e_raw, op.adjoint_pair(rounded_pair))
        rounded_bits, rounded_confidence = qim_decode_coefficients(rounded_coefficients, e_norm, w, spec)
        energy = float((watermarked_coefficients - host_coefficients) @ e_norm @ (watermarked_coefficients - host_coefficients))
        mismatch = int(np.count_nonzero(decoded != bits))
        if mismatch != 0:
            raise ValueError(f"exact coefficient-space round trip decoded {mismatch} incorrect bits")
        manifest = {
            "schema_version": "rp2_task_qim_host_probe_v1",
            "status": "FIT_ONLY_TASK_QIM_HOST_PROBE_READY",
            "method_id": "RP2-TA-QIM-OISST-LSTM-SDEIM-DESIGN-v1",
            "fit_window_weeks": [0, 52],
            "fit_indices": [0, FIT_WEEKS],
            "test_access": False,
            "eval_source_opened": False,
            "eval_labels_opened": False,
            "candidate_generated": False,
            "full_field_written": False,
            "field_operator_readback": True,
            "detection": False,
            "downstream_evaluation": False,
            "message_validation": "NOT_RUN_ALTERNATING_TEST_BITS_ONLY",
            "quantization_diagnostic_validity": QUANTIZATION_VALIDITY,
            "inputs": {"source_sha256": sha256(source), "operator_sha256": sha256(operator_path),
                       "energy_sha256": sha256(BASE / "energy_gram" / "energy_gram.npy"),
                       "normalized_energy_sha256": sha256(BASE / "energy_gram" / "energy_gram_normalized.npy"),
                       "basis_sha256": sha256(basis / "W_task_qim.npy")},
            "qim": {"bit_count": BITS, "eta_qim": float(args.eta), "step": float(step),
                    "seed": args.seed, "max_feature_displacement": float(np.max(np.abs(feature_delta)),),
                    "energy_normalized": energy, "rms_bound_celsius": float(RHO * np.sqrt(max(energy, 0.0))),
                    "theoretical_rms_bound_celsius": float(RHO * args.eta),
                    "decoded_bit_errors": mismatch, "min_confidence": float(np.min(confidence)),
                    "max_confidence": float(np.max(confidence)),
                    "field_max_abs_celsius": float(np.max(np.abs(delta_pair)) / np.sqrt(2.0)),
                    "field_readback_coefficient_inf_error": readback_error,
                    "field_readback_bit_errors": int(np.count_nonzero(readback_feature_bits != bits)),
                    "field_readback_min_confidence": float(np.min(readback_confidence)),
                    "roundtrip_0p01C_bit_errors": int(np.count_nonzero(rounded_bits != bits)),
                    "roundtrip_0p01C_min_confidence": float(np.min(rounded_confidence))},
            "interpretation": "algebraic test-bit readback only; quantization comparison is invalid due to support truncation and anomaly rounding; no message, storage or false-positive validation",
            "next_action": "Use a real ID/CRC payload and identical full support for physical-SST storage/readback and rounding tests; do not infer quantization failure from this diagnostic.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)),
                          "decoded_bit_errors": mismatch, "rms_bound_celsius": manifest["qim"]["rms_bound_celsius"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_task_qim_host_probe_v1", "status": "BLOCKED_FIT_ONLY_TASK_QIM_HOST_PROBE",
                  "fit_indices": [0, FIT_WEEKS], "test_access": False, "eval_source_opened": False,
                  "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
