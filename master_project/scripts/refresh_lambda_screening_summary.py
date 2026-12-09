#!/usr/bin/env python3
"""Rebuild Stage-A CSV from immutable detailed results without rerunning detection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/lambda_sweep"
DETAILS = RESULTS / "details"


def main() -> None:
    old_rows = list(csv.DictReader((RESULTS / "watermark_screening.csv").open()))
    refreshed = []
    for row in old_rows:
        label = row["lambda_label"]
        path = DETAILS / f"detection_correct_lambda_{label}.json"
        detection = json.loads(path.read_text())
        blocks = detection["per_block"]
        for block in blocks:
            block["success"] = bool(block["crc_pass"] and block["payload_match"])
        path.write_text(json.dumps(detection, indent=2) + "\n")
        row["block_success_rate"] = str(float(np.mean([item["success"] for item in blocks])))
        refreshed.append(row)
    with (RESULTS / "watermark_screening.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(refreshed[0]))
        writer.writeheader()
        writer.writerows(refreshed)
    manifest_path = DETAILS / "stage_a_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    by_label = {row["lambda_label"]: row for row in refreshed}
    for row in manifest["rows"]:
        row["block_success_rate"] = float(by_label[row["lambda_label"]]["block_success_rate"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
