#!/usr/bin/env python3
"""Generate Shehab development-only null scores without fitting a threshold.

This script deliberately calls only the native ``partitions`` and ``tail``
functions.  It does not call embedding, detection, or the native payload-bit
``threshold`` fitter.  The latter is not an ownership calibration rule.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "shehab_calibration_v1.29"
TRAIN = ROOT / "data" / "processed" / "oisst_train_original.nc"
MASK = ROOT / "data" / "lsmask.nc"
DATASET_MANIFEST = ROOT / "manifests" / "dataset_manifest_v1.24.1.json"
CONFIG = ROOT / "configs" / "shehab_v0.8.3_replay.json"

DEV_START = "1989-12-31"
DEV_END = "2019-12-29"
M = 128
C = 0.75
MINIMUM = 10
BLOCK_WEEKS = 52
KEY = hashlib.sha256(b"OWB-Shehab-v081-development").digest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def dates_and_dev_indices(ds):
    t = ds.variables["time"]
    dates = nc.num2date(
        t[:], t.units, getattr(t, "calendar", "standard"),
        only_use_cftime_datetimes=False, only_use_python_datetimes=True,
    )
    labels = [d.strftime("%Y-%m-%d") for d in dates]
    indices = [i for i, label in enumerate(labels) if DEV_START <= label <= DEV_END]
    if labels[indices[0]] != DEV_START or labels[indices[-1]] != DEV_END:
        raise RuntimeError("development boundaries do not match the locked manifest")
    return labels, indices


def score_rows(values, pk, null_type, block_id, block_start, block_end, groups=None):
    # Import the native statistic implementation; no local reimplementation.
    from SciWaterBench.shehab_v083.method import partitions, tail

    if groups is None:
        groups = partitions(pk, KEY, M)
    rows = []
    for partition in range(M):
        ids = np.flatnonzero(groups == partition)
        if len(ids) < MINIMUM:
            continue
        # Native detector sorts by PK before applying its statistic.  The
        # statistic itself is order invariant, but retain the exact contract.
        ids = ids[np.lexsort((pk[ids, 2], pk[ids, 1], pk[ids, 0]))]
        rows.append({
            "split": "development",
            "null_type": null_type,
            "block_id": int(block_id),
            "block_start": block_start,
            "block_end": block_end,
            "partition": int(partition),
            "n": int(len(ids)),
            "tail_score": float(tail(values[ids], C)),
        })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(TRAIN) as ds, nc.Dataset(MASK) as mask_ds:
        labels, dev_indices = dates_and_dev_indices(ds)
        mask = np.asarray(mask_ds.variables["mask"][0]) == 1
        if mask.shape != (180, 360):
            raise RuntimeError(f"unexpected mask shape: {mask.shape}")
        sst = ds.variables["sst"]
        # Use the locked manifest representation, not an additional fitted
        # scale.  Missing packed values are excluded before decoding.
        missing = int(getattr(sst, "missing_value", 32767))
        valid_range = tuple(int(x) for x in np.asarray(sst.valid_range))
        rows = []
        block_records = []
        for block_id, begin in enumerate(range(0, len(dev_indices), BLOCK_WEEKS)):
            chosen = dev_indices[begin : begin + BLOCK_WEEKS]
            block_start, block_end = labels[chosen[0]], labels[chosen[-1]]
            raw = np.asarray(sst[chosen, :, :])
            valid = (raw != missing) & (raw >= valid_range[0]) & (raw <= valid_range[1])
            valid &= mask[None, :, :]
            # OISST's packed representation is integral hundredths of a degree.
            physical = raw.astype(np.float64) * 0.01
            flat_valid = valid.reshape(-1)
            flat_values = physical.reshape(-1)[flat_valid]
            ti, yi, xi = np.nonzero(valid)
            absolute_t = np.asarray(chosen, dtype=np.uint64)[ti]
            pk = np.column_stack((absolute_t, yi, xi)).astype(np.uint32, copy=False)
            if len(pk) != len(np.unique(pk, axis=0)):
                raise RuntimeError("development PK uniqueness failed")

            # Compute the keyed grouping once per block and reuse it for the
            # structured null.  This is equivalent to native detect grouping.
            from SciWaterBench.shehab_v083.method import partitions
            groups = partitions(pk, KEY, M)
            rows.extend(score_rows(flat_values, pk, "original", block_id, block_start, block_end, groups))

            # Structured diagnostic null: a deterministic half-block temporal
            # rotation.  It preserves the development block, mask, PK support,
            # and packed value support.  It is not a threshold selection rule.
            shift = max(1, len(chosen) // 2)
            structured = np.roll(physical, shift=shift, axis=0)
            structured_values = structured.reshape(-1)[flat_valid]
            rows.extend(score_rows(structured_values, pk, "structured_temporal_rotation", block_id, block_start, block_end, groups))
            block_records.append({
                "block_id": block_id,
                "start": block_start,
                "end": block_end,
                "weeks": len(chosen),
                "valid_ocean_values": int(len(flat_values)),
                "structured_null_shift_weeks": shift,
            })
            print(f"processed development block {block_id + 1}/{(len(dev_indices) + BLOCK_WEEKS - 1) // BLOCK_WEEKS}", file=sys.stderr, flush=True)

    scores_path = OUT / "development_null_scores.csv"
    fieldnames = ["split", "null_type", "block_id", "block_start", "block_end", "partition", "n", "tail_score"]
    with scores_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    config_obj = {
        "method": "Shehab",
        "native_statistic": "tail(x,c)=mean(x >= mean(x)+c*std(x,ddof=0))",
        "partition_m": M,
        "tail_c": C,
        "minimum": MINIMUM,
        "key_derivation": "SHA256(OWB-Shehab-v081-development)",
        "development_start": DEV_START,
        "development_end": DEV_END,
        "source": "data/processed/oisst_train_original.nc",
        "block_weeks": BLOCK_WEEKS,
        "structured_null": "deterministic half-block temporal rotation",
        "threshold_rule": "MISSING_CALIBRATION_RULE; no threshold fitted",
    }
    config_hash = canonical_hash(config_obj)
    native_config_hash = sha256_file(CONFIG)
    dataset_hash = sha256_file(DATASET_MANIFEST)
    null_hash = sha256_file(scores_path)
    (OUT / "calibration_config.json").write_text(json.dumps({**config_obj, "config_hash": config_hash, "native_config_sha256": native_config_hash}, indent=2) + "\n")
    threshold_record = {
        "status": "MISSING_CALIBRATION_RULE",
        "threshold": None,
        "percentile": None,
        "rule": None,
        "threshold_hash": None,
        "reason": "No pre-registered rule maps development null scores to a Shehab ownership threshold. Native threshold() is the payload-bit Gaussian fit and cannot be promoted to ownership calibration.",
    }
    (OUT / "threshold.json").write_text(json.dumps(threshold_record, indent=2) + "\n")
    manifest = {
        "artifact": "Shehab development-only calibration v1.29",
        "status": "SCORES_GENERATED_THRESHOLD_NOT_GENERATED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": {"name": "development", "start": DEV_START, "end": DEV_END, "indices": [dev_indices[0], dev_indices[-1]], "weeks": len(dev_indices)},
        "prohibited_splits_read": ["validation", "confirmation", "test"],
        "source_paths": {"host": str(TRAIN.relative_to(ROOT)), "mask": str(MASK.relative_to(ROOT)), "dataset_manifest": str(DATASET_MANIFEST.relative_to(ROOT)), "native_config": str(CONFIG.relative_to(ROOT))},
        "dataset_manifest_sha256": dataset_hash,
        "config_sha256": config_hash,
        "native_config_sha256": native_config_hash,
        "null_scores_sha256": null_hash,
        "row_count": len(rows),
        "null_types": sorted({r["null_type"] for r in rows}),
        "blocks": block_records,
        "threshold": threshold_record,
        "contract_status": "NOT_CLOSED",
    }
    (OUT / "calibration_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # A discovery record validates only the callable/config/schema paths; it
    # intentionally does not invoke embedding or detection.
    discovery = {
        "status": "PASS_WITH_CALIBRATION_RULE_GAP",
        "embedding_invoked": False,
        "detector_invoked": False,
        "native_statistic_entry": "SciWaterBench.shehab_v083.method:tail",
        "native_partition_entry": "SciWaterBench.shehab_v083.method:partitions",
        "config_exists": CONFIG.exists(),
        "side_information_schema": (ROOT / "configs/schemas/shehab_side_information.json").exists(),
        "missing_calibration_rule": True,
    }
    (OUT / "discovery.json").write_text(json.dumps(discovery, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "config_sha256": config_hash, "dataset_manifest_sha256": dataset_hash, "null_scores_sha256": null_hash, "threshold_generated": False}, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
