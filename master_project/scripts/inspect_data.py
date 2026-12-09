#!/usr/bin/env python3
"""Inspect source OISST files and write reports/data_inspection.md."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.data import date_strings, load_config, load_ocean_mask, resolve, select_time_indices, validate_weekly


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_file(path: Path, variable: str) -> dict:
    with netCDF4.Dataset(path) as nc:
        var = nc.variables[variable]
        var.set_auto_maskandscale(False)
        raw_missing = getattr(var, "missing_value", None)
        missing_count = 0
        if raw_missing is not None:
            for start in range(0, var.shape[0], 64):
                missing_count += int(np.count_nonzero(var[start:start + 64] == raw_missing))
        dates = date_strings(nc)
        time = np.asarray(nc.variables["time"][:], dtype=np.float64)
        steps, counts = np.unique(np.diff(time), return_counts=True)
        return {
            "dimensions": {name: len(dim) for name, dim in nc.dimensions.items()},
            "sst_dimensions": var.dimensions,
            "time_start": dates[0],
            "time_end": dates[-1],
            "time_steps": dict(zip(steps.tolist(), counts.tolist())),
            "dtype": str(var.dtype),
            "scale_factor": float(getattr(var, "scale_factor", 1.0)),
            "add_offset": float(getattr(var, "add_offset", 0.0)),
            "missing_value": int(raw_missing) if raw_missing is not None else None,
            "missing_count": missing_count,
            "lat_start": float(nc.variables["lat"][0]),
            "lat_end": float(nc.variables["lat"][-1]),
            "lon_start": float(nc.variables["lon"][0]),
            "lon_end": float(nc.variables["lon"][-1]),
            "sha256": sha256(path),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/watermark_v1.yaml"))
    parser.add_argument("--output", default=str(ROOT / "reports/data_inspection.md"))
    args = parser.parse_args()
    cfg, root = load_config(args.config)
    paths = [resolve(root, cfg["inputs"][name]) for name in ("early_sst", "main_sst")]
    variable = cfg["inputs"]["sst_variable"]
    details = [inspect_file(path, variable) for path in paths]
    main_path = paths[1]
    with netCDF4.Dataset(main_path) as nc:
        train_idx = select_time_indices(nc, cfg["time"]["train_start"], cfg["time"]["train_end"])
        test_idx = select_time_indices(nc, cfg["time"]["test_start"], cfg["time"]["test_end"])
        validate_weekly(nc, train_idx, cfg["time"]["expected_step_days"])
        validate_weekly(nc, test_idx, cfg["time"]["expected_step_days"])
        dates = date_strings(nc)
    mask_path = resolve(root, cfg["inputs"]["land_sea_mask"])
    mask = load_ocean_mask(mask_path, cfg["inputs"]["mask_variable"], cfg["inputs"]["ocean_mask_value"])
    ocean = int(mask.sum())
    land = int(mask.size - ocean)
    lines = [
        "## Material Passport",
        "",
        "- Artifact ID: `oisst-v2-watermark-v1-data-inspection`",
        "- Type: `experiment-input-inspection`",
        "- Verification status: `VERIFIED` (executed against local source bytes)",
        "- Data access: local NOAA NetCDF plus official NOAA PSL mask",
        "",
        "# OISST v2 data inspection",
        "",
        "## Selection used by watermark V1",
        "",
        f"- SST variable: `{variable}`",
        f"- Grid: `{mask.shape[1]} × {mask.shape[0]}` (lon × lat)",
        f"- Train: `{dates[train_idx[0]]}` through `{dates[train_idx[-1]]}` inclusive; **{len(train_idx)} snapshots**",
        f"- Test: `{dates[test_idx[0]]}` through `{dates[test_idx[-1]]}` inclusive; **{len(test_idx)} snapshots**",
        f"- Train and Test cadence: exactly `{cfg['time']['expected_step_days']}` days",
        f"- Official NOAA mask: `{mask_path.relative_to(root)}`; ocean value `{cfg['inputs']['ocean_mask_value']}`",
        f"- Ocean grid points: **{ocean:,}**; land grid points: **{land:,}**",
        "- The source SST arrays contain values at all 64,800 cells. The declared missing sentinel is not present, so the official static mask—not finite-value testing—is required.",
        "- The four December 1989 Thursday samples in the early file are excluded. Combining them with the main file's 1989-12-31 Sunday sample would create a 3-day boundary interval. Starting on 1989-12-31 gives a strictly weekly series and M=1670.",
        "",
        "## Source files",
        "",
    ]
    for path, info in zip(paths, details):
        lines.extend([
            f"### `{path.relative_to(root)}`",
            "",
            f"- Dimensions: `{info['dimensions']}`; SST dimensions: `{info['sst_dimensions']}`",
            f"- Latitude: `{info['lat_start']}` to `{info['lat_end']}`; longitude: `{info['lon_start']}` to `{info['lon_end']}`",
            f"- Time: `{info['time_start']}` to `{info['time_end']}`; time-step counts: `{info['time_steps']}` days",
            f"- SST storage: dtype `{info['dtype']}`, `scale_factor={info['scale_factor']}`, `add_offset={info['add_offset']}`",
            f"- Declared `missing_value={info['missing_value']}`; actual sentinel count: **{info['missing_count']}**",
            f"- SHA-256: `{info['sha256']}`",
            "",
        ])
    lines.extend([
        "## Paper-scale check",
        "",
        "| Quantity | Actual | Target mentioned in request |",
        "|---|---:|---:|",
        f"| Grid | {mask.shape[1]} × {mask.shape[0]} | 360 × 180 |",
        f"| Train snapshots M | {len(train_idx):,} | ≈1,670 |",
        f"| Ocean points N | {ocean:,} | ≈44,219 |",
        "",
        "No data were altered to obtain these matches. The land–sea mask is the official NOAA PSL OISST v2 1° mask.",
        "",
        "Official sources: [NOAA PSL OISST v2 dataset page](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.html) and [NOAA PSL download directory](https://downloads.psl.noaa.gov/Projects/Datasets/noaa.oisst.v2/).",
    ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Train={len(train_idx)}, Test={len(test_idx)}, Ocean={ocean}")


if __name__ == "__main__":
    main()
