"""Data selection, validation, and NetCDF I/O helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import netCDF4
import numpy as np
import yaml


def project_root(config_path: str | Path) -> Path:
    path = Path(config_path).resolve()
    return path.parent.parent


def load_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    return cfg, project_root(path)


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def date_strings(nc: netCDF4.Dataset) -> np.ndarray:
    time = nc.variables["time"]
    values = netCDF4.num2date(
        time[:],
        units=time.units,
        calendar=getattr(time, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return np.asarray([value.strftime("%Y-%m-%d") for value in values])


def select_time_indices(nc: netCDF4.Dataset, start: str, end: str) -> np.ndarray:
    dates = date_strings(nc)
    idx = np.flatnonzero((dates >= start) & (dates <= end))
    if idx.size == 0:
        raise ValueError(f"No time samples in inclusive range {start}..{end}")
    return idx


def validate_weekly(nc: netCDF4.Dataset, indices: np.ndarray, expected_days: int = 7) -> None:
    time = np.asarray(nc.variables["time"][indices], dtype=np.float64)
    steps = np.diff(time)
    if not np.allclose(steps, expected_days, rtol=0.0, atol=1e-9):
        unique = np.unique(steps).tolist()
        raise ValueError(f"Time axis is not uniformly {expected_days}-day weekly: {unique}")


def load_ocean_mask(mask_path: str | Path, variable: str = "mask", ocean_value: int = 1) -> np.ndarray:
    with netCDF4.Dataset(mask_path) as nc:
        raw = np.asarray(nc.variables[variable][0])
    return raw == ocean_value


def ocean_flat_indices(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected 2-D mask, got {mask.shape}")
    return np.flatnonzero(mask.reshape(-1))


def temporal_blocks(n_times: int, block_weeks: int = 52, partial_min: int = 26) -> list[np.ndarray]:
    if n_times < 2:
        raise ValueError("At least two weeks are required")
    blocks = [np.arange(start, min(start + block_weeks, n_times), dtype=np.int64)
              for start in range(0, n_times, block_weeks)]
    if len(blocks) > 1 and len(blocks[-1]) < partial_min:
        blocks[-2] = np.concatenate([blocks[-2], blocks[-1]])
        blocks.pop()
    return blocks


def week_pairs(block: Iterable[int]) -> list[tuple[int, int]]:
    values = list(block)
    return [(values[i], values[i + 1]) for i in range(0, len(values) - 1, 2)]


def _copy_attrs(src: Any, dst: Any, excluded: set[str] | None = None) -> None:
    excluded = excluded or set()
    for name in src.ncattrs():
        if name not in excluded and name != "_FillValue":
            dst.setncattr(name, src.getncattr(name))


def write_time_subset(
    source_path: str | Path,
    destination_path: str | Path,
    indices: np.ndarray,
    compression_level: int = 4,
) -> None:
    """Write a packed-value-preserving time subset of a NetCDF file."""
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(source_path) as src, netCDF4.Dataset(destination, "w", format="NETCDF4_CLASSIC") as dst:
        src.set_auto_maskandscale(False)
        _copy_attrs(src, dst)
        for name, dim in src.dimensions.items():
            size = len(indices) if name == "time" else len(dim)
            dst.createDimension(name, None if (name == "time" and dim.isunlimited()) else size)
        for name, var in src.variables.items():
            fill = var.getncattr("_FillValue") if "_FillValue" in var.ncattrs() else None
            kwargs: dict[str, Any] = {}
            if var.ndim >= 2:
                kwargs.update(zlib=True, complevel=compression_level, shuffle=True)
            out = dst.createVariable(name, var.dtype, var.dimensions, fill_value=fill, **kwargs)
            _copy_attrs(var, out)
            out.set_auto_maskandscale(False)
            if "time" not in var.dimensions:
                out[:] = var[:]
                continue
            axis = var.dimensions.index("time")
            if axis != 0:
                raise ValueError(f"Time dimension must be first for {name}")
            for out_start in range(0, len(indices), 32):
                source_idx = indices[out_start:out_start + 32]
                out[out_start:out_start + len(source_idx)] = var[source_idx]


def create_float_sst_copy(
    source_path: str | Path,
    destination_path: str | Path,
    sst_name: str = "sst",
    compression_level: int = 4,
) -> None:
    """Copy a processed subset while storing decoded SST as float32."""
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = {
        "scale_factor", "add_offset", "missing_value", "valid_range",
        "unpacked_valid_range", "actual_range", "precision", "least_significant_digit",
    }
    with netCDF4.Dataset(source_path) as src, netCDF4.Dataset(destination, "w", format="NETCDF4_CLASSIC") as dst:
        _copy_attrs(src, dst)
        for name, dim in src.dimensions.items():
            dst.createDimension(name, None if dim.isunlimited() else len(dim))
        for name, var in src.variables.items():
            if name == sst_name:
                out = dst.createVariable(
                    name, "f4", var.dimensions, fill_value=np.float32(np.nan),
                    zlib=True, complevel=compression_level, shuffle=True,
                    chunksizes=(1, len(src.dimensions["lat"]), len(src.dimensions["lon"])),
                )
                _copy_attrs(var, out, excluded)
                out.setncattr("valid_min", np.float32(-5.0))
                out.setncattr("valid_max", np.float32(40.0))
                for start in range(0, len(src.dimensions["time"]), 16):
                    stop = min(start + 16, len(src.dimensions["time"]))
                    out[start:stop] = np.asarray(var[start:stop], dtype=np.float32)
            else:
                fill = var.getncattr("_FillValue") if "_FillValue" in var.ncattrs() else None
                kwargs = {"zlib": True, "complevel": compression_level, "shuffle": True} if var.ndim >= 2 else {}
                out = dst.createVariable(name, var.dtype, var.dimensions, fill_value=fill, **kwargs)
                _copy_attrs(var, out)
                out.set_auto_maskandscale(False)
                var.set_auto_maskandscale(False)
                out[:] = var[:]


def assert_same_coordinates(path_a: str | Path, path_b: str | Path) -> None:
    with netCDF4.Dataset(path_a) as a, netCDF4.Dataset(path_b) as b:
        for name in ("time", "lat", "lon"):
            if not np.array_equal(a.variables[name][:], b.variables[name][:]):
                raise AssertionError(f"Coordinate {name} differs")
