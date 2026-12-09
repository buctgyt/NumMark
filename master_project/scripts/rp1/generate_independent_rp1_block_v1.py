#!/usr/bin/env python3
"""Generate one independent 52-week RP1 artifact block.

This reuses the frozen four-method embedding implementation but supplies a
new, immutable temporal manifest and writes only to the requested output
namespace. It never reads the OISST Test file and never runs detection or
downstream training.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_MANIFEST = ROOT / "manifests/rq1_formal_host_blocks_v1.34.json"
GENERATOR_PATH = ROOT / "scripts/regenerate_rq1_artifacts_v1_38.py"


def read_dates() -> list[date]:
    with netCDF4.Dataset(ROOT / "data/processed/oisst_train_original.nc") as ds:
        tv = ds.variables["time"]
        values = netCDF4.num2date(tv[:], tv.units,
                                  calendar=getattr(tv, "calendar", "standard"),
                                  only_use_cftime_datetimes=False)
    return [date(int(x.year), int(x.month), int(x.day)) for x in values]


def load_generator():
    spec = importlib.util.spec_from_file_location("rp1_frozen_generator", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen RP1 generator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: generate_independent_rp1_block_v1.py START STOP OUTPUT")
    start, stop, output_arg = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    if stop - start != 52:
        raise ValueError("independent RP1 block must contain exactly 52 weeks")
    output = ROOT / output_arg
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refuse to overwrite nonempty output: {output}")
    dates = read_dates()
    indices = list(range(start, stop))
    if start < 0 or stop > len(dates):
        raise ValueError("time interval is outside the local Original train archive")
    manifest = copy.deepcopy(json.loads(BASE_MANIFEST.read_text()))
    manifest["manifest_version"] = "1.34-independent-rp1"
    manifest["status"] = "LOCKED_INDEPENDENT_GENERATION_NOT_EXECUTED"
    manifest["purpose"] = "Independent RP1 confirmation artifact block; no Test access."
    manifest["split"]["confirmation"] = {
        "start_date": dates[start].isoformat(), "end_date": dates[stop - 1].isoformat(),
        "time_indices": indices, "weeks": 52,
    }
    manifest["temporal_blocks"] = [{
        "block_id": f"INDEPENDENT_{dates[start].year}_{dates[stop - 1].year}",
        "start_date": dates[start].isoformat(), "end_date": dates[stop - 1].isoformat(),
        "time_indices": indices, "weeks": 52,
    }]
    manifest_path = output / "host_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    module = load_generator()
    module.OUT = output
    module.HOST_PATH = manifest_path
    output.mkdir(parents=True, exist_ok=True)
    generation = module.Generation()
    sys.setprofile(generation.guard)
    try:
        generation.generate_ak()
        generation.generate_srp()
        generation.generate_st()
        generation.generate_hgw()
    finally:
        sys.setprofile(None)
        generation.finish()
    summary = json.loads((output / "summary.json").read_text())
    if summary.get("status") != "ARTIFACT_REGENERATION_PASS":
        raise RuntimeError(f"independent artifact gate failed: {summary.get('status')}")
    print(json.dumps({"status": "PASS", "start": start, "stop": stop,
                      "dates": [dates[start].isoformat(), dates[stop - 1].isoformat()],
                      "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
