#!/usr/bin/env python3
"""Blind detection: candidate NetCDF + secret key + public config only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.carrier import read_key
from watermark.data import load_config, load_ocean_mask, ocean_flat_indices, resolve
from watermark.detect import detect_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", help="Candidate NetCDF")
    parser.add_argument("secret_key", help="Secret master-key file")
    parser.add_argument("public_config", help="Public watermark YAML")
    parser.add_argument("--output")
    parser.add_argument("--max-blocks", type=int)
    args = parser.parse_args()
    cfg, root = load_config(args.public_config)
    mask = load_ocean_mask(
        resolve(root, cfg["inputs"]["land_sea_mask"]),
        cfg["inputs"]["mask_variable"], cfg["inputs"]["ocean_mask_value"],
    )
    result = detect_file(
        args.candidate, read_key(args.secret_key), ocean_flat_indices(mask),
        int(cfg["payload"]["dataset_id_hex"], 16), int(cfg["payload"]["coded_bits"]),
        int(cfg["time"]["block_weeks"]), int(cfg["time"]["partial_block_min_weeks"]),
        cfg["inputs"]["sst_variable"], args.max_blocks,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

