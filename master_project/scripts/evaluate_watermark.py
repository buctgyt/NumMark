#!/usr/bin/env python3
"""Evaluate scientific integrity and save metrics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.data import load_config, load_ocean_mask, ocean_flat_indices, resolve
from watermark.metrics import evaluate_integrity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/watermark_v1.yaml"))
    parser.add_argument("--original")
    parser.add_argument("--watermarked")
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg, root = load_config(args.config)
    original = Path(args.original) if args.original else resolve(root, cfg["outputs"]["train_original"])
    watermarked = Path(args.watermarked) if args.watermarked else resolve(root, cfg["outputs"]["train_watermarked"])
    output = Path(args.output) if args.output else resolve(root, cfg["outputs"]["metrics"])
    mask = load_ocean_mask(
        resolve(root, cfg["inputs"]["land_sea_mask"]),
        cfg["inputs"]["mask_variable"], cfg["inputs"]["ocean_mask_value"],
    )
    result = evaluate_integrity(original, watermarked, ocean_flat_indices(mask), cfg["inputs"]["sst_variable"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "temporal_power_spectrum"}, indent=2))
    print(f"Full metrics: {output}")


if __name__ == "__main__":
    main()

