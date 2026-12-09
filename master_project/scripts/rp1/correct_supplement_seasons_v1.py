#!/usr/bin/env python3
"""Recompute only T4 in the saved 2021 RP1 supplement from saved anomalies."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import netCDF4
import numpy as np

from run_supplement_v1 import ROOT, json_dump, seasonal_metrics, sha256_file, summarize_values


def main() -> None:
    output = ROOT / "results/rp1_multitask_v2/RP1_SUPPLEMENT_20261009"
    receipt_path = output / "seasonal_correction.json"
    if receipt_path.exists():
        raise SystemExit("T4 correction is already recorded; refusing to replace its original provenance")
    rows_path, summary_path = output / "per_artifact_results.json", output / "summary.json"
    manifest_path = output / "input_manifest.json"
    rows = json.loads(rows_path.read_text())
    summary = json.loads(summary_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    start, stop = manifest["time_indices"]
    with netCDF4.Dataset(ROOT / manifest["source"]) as dataset:
        time_var = dataset.variables["time"]
        times = netCDF4.num2date(time_var[start:stop], time_var.units,
                                calendar=getattr(time_var, "calendar", "standard"))
        dates = [date(d.year, d.month, d.day) for d in times]
    task = "T4_seasonal_regional_monitor"
    old_task = [{"method": r["method"], "key": r["key"], task: r[task]} for r in rows]
    unchanged_rows = [{k: v for k, v in r.items() if k != task} for r in rows]
    unchanged_summary = {m: {k: v for k, v in x.items() if not k.startswith(task + ".")}
                         for m, x in summary["methods"].items()}
    receipt = {
        "date": "2026-10-10",
        "scope": "T4 only; saved 2021 anomalies; existing in-sample T5 unchanged",
        "time_indices": [start, stop], "test_access": False,
        "before_sha256": {p.name: sha256_file(p) for p in [rows_path, summary_path, manifest_path]},
        "previous_T4": old_task,
        "calculation": "Every expected Sunday in a calendar season required; DJF December belongs to following year; absolute seasonal mean difference; equal weight per complete season",
        "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
                        [Path(__file__), ROOT / "scripts/rp1/run_supplement_v1.py"]},
    }
    for row in rows:
        series = row["T2_nino34_like_weekly_anomaly"]
        row[task] = seasonal_metrics(np.asarray(series["original_anomaly"]),
                                     np.asarray(series["candidate_anomaly"]), dates)
        assert row[task]["complete_season_count"] == 3
    for method, values in summary["methods"].items():
        for metric in ("seasonal_anomaly_mae", "seasonal_anomaly_bias"):
            values[task + "." + metric] = summarize_values(np.asarray(
                [r[task][metric] for r in rows if r["method"] == method]))
    assert unchanged_rows == [{k: v for k, v in r.items() if k != task} for r in rows]
    assert unchanged_summary == {
        m: {k: v for k, v in x.items() if not k.startswith(task + ".")}
        for m, x in summary["methods"].items()}
    json_dump(rows_path, rows)
    json_dump(summary_path, summary)
    receipt["after_sha256"] = {p.name: sha256_file(p) for p in [rows_path, summary_path]}
    receipt["complete_seasons"] = ["MAM2021", "JJA2021", "SON2021"]
    json_dump(receipt_path, receipt)
    manifest.setdefault("amendments", []).append({
        "scope": "T4 seasonal correction", "receipt": receipt_path.name,
        "sha256": sha256_file(receipt_path)})
    manifest["generated_files"].append(receipt_path.name)
    json_dump(manifest_path, manifest)
    print(json.dumps({m: s[task + ".seasonal_anomaly_mae"] for m, s in summary["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
