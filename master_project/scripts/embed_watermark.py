#!/usr/bin/env python3
"""Prepare Train/Test subsets and embed watermark into Train only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import netCDF4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.carrier import read_key
from watermark.data import load_config, load_ocean_mask, ocean_flat_indices, resolve, select_time_indices, validate_weekly, write_time_subset
from watermark.embed import embed_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_key", help="Secret master-key file")
    parser.add_argument("--config", default=str(ROOT / "configs/watermark_v1.yaml"))
    parser.add_argument("--output")
    parser.add_argument("--summary")
    parser.add_argument("--max-blocks", type=int)
    parser.add_argument("--lambda-value", type=float)
    args = parser.parse_args()
    cfg, root = load_config(args.config)
    source = resolve(root, cfg["inputs"]["main_sst"])
    train_path = resolve(root, cfg["outputs"]["train_original"])
    test_path = resolve(root, cfg["outputs"]["test_original"])
    with netCDF4.Dataset(source) as nc:
        train_idx = select_time_indices(nc, cfg["time"]["train_start"], cfg["time"]["train_end"])
        test_idx = select_time_indices(nc, cfg["time"]["test_start"], cfg["time"]["test_end"])
        validate_weekly(nc, train_idx, cfg["time"]["expected_step_days"])
        validate_weekly(nc, test_idx, cfg["time"]["expected_step_days"])
    write_time_subset(source, train_path, train_idx, cfg["processing"]["compression_level"])
    write_time_subset(source, test_path, test_idx, cfg["processing"]["compression_level"])
    mask = load_ocean_mask(
        resolve(root, cfg["inputs"]["land_sea_mask"]),
        cfg["inputs"]["mask_variable"], cfg["inputs"]["ocean_mask_value"],
    )
    ocean_idx = ocean_flat_indices(mask)
    destination = Path(args.output) if args.output else resolve(root, cfg["outputs"]["train_watermarked"])
    if not destination.is_absolute():
        destination = root / destination
    summary = embed_file(
        train_path, destination, read_key(args.candidate_key), ocean_idx,
        int(cfg["payload"]["dataset_id_hex"], 16),
        args.lambda_value if args.lambda_value is not None else float(cfg["strength"]["lambda"]),
        float(cfg["strength"]["max_abs_delta"]),
        int(cfg["time"]["block_weeks"]), int(cfg["time"]["partial_block_min_weeks"]),
        cfg["inputs"]["sst_variable"], int(cfg["processing"]["compression_level"]), args.max_blocks,
    )
    summary.update({"train_original": str(train_path), "test_original": str(test_path), "watermarked": str(destination)})
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

