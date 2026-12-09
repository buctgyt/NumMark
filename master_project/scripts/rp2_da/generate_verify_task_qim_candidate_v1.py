#!/usr/bin/env python3
"""Generate and verify one complete fit-only TA-QIM candidate.

The candidate is an ordinary float64 ``.npy`` field in the same anomaly
representation used by the fit-only RP2 operator.  It carries the registered
80-bit ID+CRC message with repetition-3 (240 coded bits).  The script writes
the field, reopens it from disk, and performs blind QIM decoding with the
correct dither and 20 wrong dither slots.  It does not open evaluation data,
run LSTM-SDEIM, or perform a two-decimal rounding experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.payload import bit_signs, decode_scores, encode_payload
from src.watermark.rp2_da.fitseason_dictionary import FitSeasonDictionaryOperator
from src.watermark.rp2_da.task_qim import QIMSpec, qim_decode_coefficients, qim_embed_coefficients

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy"
BASE = ROOT / "results/rp2_independent_confirmation_v2/development"
TABLE = BASE / "dictionary/carrier_fit_embed001.npz"
FIT_BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
TASK_BASIS = BASE / "task_qim_basis"
SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
OUT = BASE / "task_qim_formal_candidate"
N, M, P, D, BITS = 44219, 1253, 624, 480, 240
RHO = 0.00105
DATASET_ID = 0x4F49535354563231
ETA = 0.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dither_for(slot: str, step: float, table_digest: str) -> np.ndarray:
    """Derive a deterministic private-slot dither without writing raw keys."""
    seed_bytes = hashlib.sha256(("RP2-TA-QIM-dither-v1:" + slot + ":" + table_digest).encode()).digest()
    seed = int.from_bytes(seed_bytes[:8], "big", signed=False)
    return np.random.default_rng(seed).uniform(0.0, step, size=BITS)


def build_operator() -> FitSeasonDictionaryOperator:
    with np.load(TABLE, allow_pickle=False) as table:
        return FitSeasonDictionaryOperator(
            Q_s=np.load(FIT_BASIS / "Q_s.npy", allow_pickle=False),
            Q_tau=np.load(SUPPORT / "Q_tau_fit.npy", allow_pickle=False),
            J=np.load(SUPPORT / "J_fit.npy", allow_pickle=False),
            sensor_indices=np.load(FIT_BASIS / "sensor_indices.npy", allow_pickle=False),
            carrier_offsets=table["carrier_offsets"],
            carrier_indices=table["carrier_indices"],
            carrier_signs=table["carrier_signs"],
            coded_signs=table["coded_signs"],
        )


def decode_record(coefficients: np.ndarray, e_norm: np.ndarray, w: np.ndarray,
                  spec: QIMSpec, expected_id: int) -> dict:
    bits, confidence = qim_decode_coefficients(coefficients, e_norm, w, spec)
    scores = (2.0 * bits.astype(np.float64)) - 1.0
    decoded = decode_scores(scores)
    _, expected_coded = encode_payload(expected_id)
    return {
        "dataset_id_hex": decoded["dataset_id_hex"],
        "expected_dataset_id_hex": f"{expected_id:016x}",
        "payload_match": bool(decoded["dataset_id"] == expected_id),
        "crc_pass": bool(decoded["crc_pass"]),
        "coded_bit_errors": int(np.count_nonzero(bits != expected_coded)),
        "coded_ber": float(np.count_nonzero(bits != expected_coded) / BITS),
        "min_qim_confidence": float(np.min(confidence)),
        "mean_qim_confidence": float(np.mean(confidence)),
        "accepted": bool(decoded["dataset_id"] == expected_id and decoded["crc_pass"]
                         and np.array_equal(bits, expected_coded)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eta", type=float, default=ETA)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = output / "ta_qim_fit_candidate.npy"
    manifest_path = output / "ta_qim_formal_candidate_manifest.json"
    try:
        for path in (SOURCE, TABLE, TASK_BASIS / "W_task_qim.npy", BASE / "energy_gram/energy_gram.npy",
                     BASE / "energy_gram/energy_gram_normalized.npy"):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        if not 0 < args.eta <= 1 or not np.isfinite(args.eta):
            raise ValueError("eta must be in (0,1] for the current physical benchmark")
        x = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, M) or x.dtype != np.float64:
            raise ValueError(f"fit Original field must be ({N},{M}) float64")
        op = build_operator()
        if op.n_pairs != P or op.n_weeks != M:
            raise ValueError("fit operator dimensions do not match the locked fit scope")
        e_raw = np.asarray(np.load(BASE / "energy_gram/energy_gram.npy", allow_pickle=False), dtype=np.float64)
        e_norm = np.asarray(np.load(BASE / "energy_gram/energy_gram_normalized.npy", allow_pickle=False), dtype=np.float64)
        w = np.asarray(np.load(TASK_BASIS / "W_task_qim.npy", allow_pickle=False), dtype=np.float64)
        # Host projection and formal ID+CRC/repetition-3 payload.
        host_coefficients = np.linalg.solve(e_raw, op.adjoint(np.asarray(x)))
        uncoded, coded = encode_payload(DATASET_ID)
        step = 2.0 * args.eta / np.sqrt(BITS)
        table_digest = sha256(TABLE)
        correct_spec = QIMSpec(step, dither_for("embed_001", step, table_digest), BITS)
        watermarked_coefficients, _, feature_delta = qim_embed_coefficients(
            host_coefficients, e_norm, w, coded, correct_spec)
        coefficient_delta = watermarked_coefficients - host_coefficients
        delta_field = op.apply(coefficient_delta)
        candidate = np.lib.format.open_memmap(candidate_path, mode="w+", dtype=np.float64, shape=x.shape)
        candidate[:] = np.asarray(x) + delta_field
        candidate.flush()
        del candidate, delta_field
        # Reopen exactly what was written, then blind-decode it.
        reopened = np.load(candidate_path, mmap_mode="r", allow_pickle=False)
        reopened_coefficients = np.linalg.solve(e_raw, op.adjoint(np.asarray(reopened)))
        correct_record = decode_record(reopened_coefficients, e_norm, w, correct_spec, DATASET_ID)
        wrong_records = {}
        for index in range(1, 21):
            slot = f"wrong_{index:03d}"
            wrong_spec = QIMSpec(step, dither_for(slot, step, table_digest), BITS)
            wrong_records[slot] = decode_record(reopened_coefficients, e_norm, w, wrong_spec, DATASET_ID)
        original_record = decode_record(host_coefficients, e_norm, w, correct_spec, DATASET_ID)
        energy_norm = float(coefficient_delta @ e_norm @ coefficient_delta)
        manifest = {
            "schema_version": "rp2_task_qim_formal_candidate_v1",
            "status": "FIT_ONLY_TAQIM_CANDIDATE_READY" if correct_record["accepted"] else "FIT_ONLY_TAQIM_DETECTION_FAILED",
            "method_id": "RP2-TA-QIM-OISST-LSTM-SDEIM-DESIGN-v1",
            "fit_indices": [0, M], "fit_pair_indices": [0, 1248],
            "test_access": False, "eval_source_opened": False,
            "candidate_generated": True, "downstream_evaluation": False,
            "scientific_claim": "none",
            "protocol": {"save_format": "float64 .npy", "two_decimal_rounding": False,
                         "dataset_id_hex": f"{DATASET_ID:016x}", "coded_bits": BITS,
                         "encoding": "64-bit ID + CRC16 + repetition-3",
                         "eta_qim": float(args.eta), "step": float(step), "dither_slots": "embed_001 and wrong_001..wrong_020",
                         "dither_derivation": "SHA256 of private fit carrier-table digest and slot label; raw key material not written"},
            "inputs": {"source_sha256": sha256(SOURCE), "table_sha256": table_digest,
                       "basis_sha256": sha256(TASK_BASIS / "W_task_qim.npy"),
                       "energy_sha256": sha256(BASE / "energy_gram/energy_gram.npy"),
                       "normalized_energy_sha256": sha256(BASE / "energy_gram/energy_gram_normalized.npy")},
            "candidate": {"path": str(candidate_path.relative_to(ROOT)), "sha256": sha256(candidate_path),
                          "shape": list(x.shape), "dtype": "float64",
                          "normalized_energy": energy_norm, "rms_celsius": float(RHO * np.sqrt(max(energy_norm, 0.0))),
                          "theoretical_rms_bound_celsius": float(RHO * args.eta),
                          "max_feature_displacement": float(np.max(np.abs(feature_delta)))},
            "blind_detection": {"correct_slot": correct_record, "original_null": original_record,
                                "wrong_slots": wrong_records,
                                "wrong_slot_accept_count": int(sum(v["accepted"] for v in wrong_records.values())),
                                "acceptance_rule": "exact 240 coded bits + expected ID + CRC16"},
            "next_action": "If correct-slot and wrong-slot records pass review, run TA-QIM downstream and scientific endpoint confirmation; do not reuse this fit candidate as evaluation evidence.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)),
                          "correct": correct_record, "wrong_accept_count": manifest["blind_detection"]["wrong_slot_accept_count"]}, ensure_ascii=False))
        return 0 if correct_record["accepted"] and manifest["blind_detection"]["wrong_slot_accept_count"] == 0 else 2
    except Exception as exc:
        report = {"schema_version": "rp2_task_qim_formal_candidate_v1", "status": "BLOCKED_FIT_ONLY_TAQIM_CANDIDATE",
                  "fit_indices": [0, M], "test_access": False, "eval_source_opened": False,
                  "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
