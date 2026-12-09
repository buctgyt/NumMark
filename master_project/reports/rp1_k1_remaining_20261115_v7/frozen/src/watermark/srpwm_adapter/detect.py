"""SRP-WM detector contract adapter.

The native detector remains SciWaterBench.owb.methods.Legacy.detect. This module
only converts a benchmark candidate into its required 3-D exchange container and
normalizes its returned fields.
"""
from __future__ import annotations
from pathlib import Path
import tempfile
import numpy as np
import netCDF4
from SciWaterBench.owb.methods import Legacy


def _write_grid(path: Path, values: np.ndarray, grid_shape: tuple[int, int, int], variable: str = "sst") -> None:
    t, nlat, nlon = grid_shape
    if values.ndim == 3 and tuple(values.shape) == (t, nlat, nlon):
        values = values.reshape(t, nlat * nlon)
    if values.shape != (t, nlat * nlon):
        raise ValueError("candidate flattened shape does not match grid_shape")
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", t); nc.createDimension("lat", nlat); nc.createDimension("lon", nlon)
        v = nc.createVariable(variable, "f8", ("time", "lat", "lon"), fill_value=np.nan)
        v.units = "degC"
        v[:] = values.reshape(t, nlat, nlon)


def _normalise_candidate(candidate, metadata: dict, work: Path) -> Path:
    """Convert 2-D benchmark arrays/containers to native 3-D exchange NetCDF."""
    grid_shape = tuple(int(x) for x in metadata["grid_shape"])
    variable = metadata.get("sst_variable", "sst")
    source = Path(candidate) if isinstance(candidate, (str, Path)) else None
    if source is not None and source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as z:
            values = np.asarray(z[variable] if variable in z else z["sst"])
        source = None
    elif source is not None and source.suffix == ".nc":
        with netCDF4.Dataset(source) as nc:
            values = np.asarray(nc.variables[variable][:])
        if values.ndim == 3 and tuple(values.shape) == grid_shape:
            return Path(candidate)
    elif source is None:
        values = np.asarray(candidate)
    else:
        raise ValueError("candidate must be an NPZ, NetCDF, or ndarray")
    if values.ndim == 3 and tuple(values.shape) == grid_shape:
        out = work / "candidate_3d.nc"; _write_grid(out, values.reshape(grid_shape), grid_shape, variable); return out
    if values.ndim == 2:
        out = work / "candidate_3d.nc"; _write_grid(out, values, grid_shape, variable); return out
    raise ValueError("candidate must be (time,lat,lon) or (time,lat*lon)")


def detect(candidate, key, metadata: dict, config: dict | None = None) -> dict:
    """Convert schema, call native Legacy detector, and normalize output.

    No threshold, payload, carrier, or detector statistic is changed here.
    """
    cfg = dict(config or {})
    cfg.update(metadata)
    indices = np.asarray(cfg["ocean_flat_indices"], dtype=np.int64)
    if indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError("ocean_flat_indices must be a unique 1-D native index array")
    with tempfile.TemporaryDirectory(prefix="srpwm_adapter_") as td:
        work = Path(td)
        candidate_path = _normalise_candidate(candidate, cfg, work)
        index_path = work / "ocean_indices.npy"; np.save(index_path, indices)
        native_cfg = {"indices_path": str(index_path)}
        native = Legacy("SRP-WM").detect(candidate_path, key, native_cfg)
    return {
        "detector": "SRP-WM-native-Legacy",
        "schema_adapter": "srpwm_adapter_v1.26.1",
        "native_result": native,
        "payload_recovery": native.get("payload", "native_result_only"),
        "payload_BER": native.get("payload_ber", "native_result_only"),
        "threshold_changed": False,
        "detector_meaning_changed": False,
    }
