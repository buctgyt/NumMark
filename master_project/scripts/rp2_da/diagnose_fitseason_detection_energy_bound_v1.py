#!/usr/bin/env python3
"""Compute a dictionary-independent RP2-A physical-energy lower bound.

Only the fit Original anomalies and the locked fit carrier table are read.
The script does not load ``R_all.npy``, a POD basis, a solver output, or any
evaluation data.  It proves a lower bound for this fixed key, payload and V1
detection statistic; it is not a universal impossibility theorem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.rp2_da.detection_energy_bound import cone_distance, physical_rms_lower_bound

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy"
DICT = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary/carrier_fit_embed001.npz"
SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/feasibility/detection_energy_bound_manifest.json"
N, M, P, BITS = 44219, 1253, 624, 240
RHO = 0.00105


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--dictionary", type=Path, default=DICT)
    p.add_argument("--support", type=Path, default=SUPPORT)
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    dictionary = args.dictionary if args.dictionary.is_absolute() else ROOT / args.dictionary
    support = args.support if args.support.is_absolute() else ROOT / args.support
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        x = np.load(source, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, M) or x.dtype != np.float64:
            raise ValueError("fit Original anomaly matrix shape/dtype mismatch")
        j = np.load(support / "J_fit.npy", allow_pickle=False)
        if j.shape != (M, P) or j.dtype != np.float64:
            raise ValueError("J_fit shape/dtype mismatch")
        pos, neg = np.argmax(j, axis=0), np.argmin(j, axis=0)
        with np.load(dictionary, allow_pickle=False) as table:
            offsets = table["carrier_offsets"]
            indices = table["carrier_indices"]
            signs = table["carrier_signs"]
            coded = table["coded_signs"]
        if offsets.shape != (BITS + 1,) or coded.shape != (BITS,):
            raise ValueError("carrier table dimensions do not match 240-bit lock")
        target = N * P
        if indices.size != target or np.unique(indices).size != target or int(indices.min()) != 0 or int(indices.max()) != target - 1:
            raise ValueError("carrier indices must be a disjoint complete partition")
        if not np.all(np.diff(offsets) > 0) or int(offsets[-1]) != target:
            raise ValueError("carrier offsets are not strictly increasing and complete")
        rows = []
        distances = []
        for bit in range(BITS):
            lo, hi = int(offsets[bit]), int(offsets[bit + 1])
            ix = indices[lo:hi].astype(np.int64, copy=False)
            count = hi - lo
            if count % P:
                raise ValueError(f"bit {bit} carrier count is not pair-major")
            pair_ids = (ix % P).reshape(P, count // P)
            if not np.all(pair_ids == np.arange(P, dtype=np.int64)[:, None]):
                raise ValueError(f"bit {bit} carrier rows are not in pair-major order")
            point_ids = ix // P
            pair_ids_flat = ix % P
            raw = (np.asarray(x[point_ids, pos[pair_ids_flat]]) - np.asarray(x[point_ids, neg[pair_ids_flat]])) / 2.0
            raw = raw.reshape(P, count // P)
            sign = signs[lo:hi].reshape(P, count // P).astype(np.float64, copy=False)
            centered_signed = (raw - raw.mean(axis=1, keepdims=True)) * sign
            norm = float(np.linalg.norm(centered_signed.ravel()))
            signed_sum = float(coded[bit] * centered_signed.sum())
            result = cone_distance(norm, signed_sum, count, gamma=0.05)
            distances.append(result.distance)
            rows.append({"bit": bit, "rows": count, "host_norm": norm, "payload_signed_sum": signed_sum,
                         "axial": result.axial, "radial": result.radial, "distance": result.distance,
                         "inside": result.inside, "polar": result.polar})
        distances = np.asarray(distances)
        rms = physical_rms_lower_bound(distances, N, M)
        manifest = {
            "schema_version": "rp2_fitseason_detection_energy_bound_v1",
            "status": "FIT_ONLY_DETECTION_ENERGY_BOUND_READY",
            "fit_indices": [0, M], "fit_pair_indices": [0, 1248],
            "test_access": False, "eval_source_opened": False, "candidate_generated": False,
            "basis_or_solver_opened": False,
            "bits": BITS, "rows_total": int(indices.size), "gamma": 0.05,
            "rho_celsius": RHO, "n_points": N, "m_fit": M, "n_pairs": P,
            "carrier_partition": {"complete": True, "unique": True, "pair_major": True},
            "distance_sum_squared": float(distances @ distances),
            "field_squared_norm_lower_bound": float(2.0 * (distances @ distances)),
            "physical_rms_lower_bound_celsius": rms,
            "budget_ratio_lower_bound": float(rms / RHO),
            "normalized_energy_lower_bound": float((rms / RHO) ** 2),
            "rows": rows,
            "source_sha256": sha256(source), "dictionary_sha256": sha256(dictionary),
            "support_manifest_sha256": sha256(support / "option_a_temporal_support_manifest.json"),
            "interpretation": "This is a rigorous geometric lower bound for the registered key, payload, carrier partition and V1 detection statistic on fit Original data. It is independent of the RP2 dictionary and downstream objective, but it is not a universal claim over other keys, payloads, thresholds or data.",
            "next_action": "The locked physical budget is infeasible for this registered detector before any downstream objective is considered; revise detection normalization/payload/carrier design or physical budget before generating an RP2 candidate.",
        }
        output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: manifest[k] for k in ("status", "physical_rms_lower_bound_celsius", "budget_ratio_lower_bound", "normalized_energy_lower_bound")}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_detection_energy_bound_v1", "status": "FIT_ONLY_DETECTION_ENERGY_BOUND_FAILED", "fit_indices": [0, M], "test_access": False, "eval_source_opened": False, "blocker": f"{type(exc).__name__}: {exc}"}
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())

