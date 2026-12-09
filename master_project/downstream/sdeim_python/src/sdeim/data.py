"""MATLAB-order-compatible OISST preprocessing."""

from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np

from .utils import ensure_original_only


def matlab_vectorize(grid_lat_lon: np.ndarray) -> np.ndarray:
    """Match MATLAB ncread lon×lat followed by A(:), explicitly using order='F'."""
    grid = np.asarray(grid_lat_lon)
    if grid.ndim != 2:
        raise ValueError(f"Expected 2-D lat×lon grid, got {grid.shape}")
    return grid.T.reshape(-1, order="F")


def matlab_unvectorize(vector: np.ndarray, n_lat: int = 180, n_lon: int = 360) -> np.ndarray:
    """Inverse of matlab_vectorize, returned in NetCDF/Python lat×lon order."""
    values = np.asarray(vector)
    if values.size != n_lat * n_lon:
        raise ValueError("Vector has incompatible grid size")
    return values.reshape((n_lon, n_lat), order="F").T


def load_ocean_layout(mask_path: str | Path, variable: str = "mask", ocean_value: int = 1):
    path = ensure_original_only(mask_path)
    with netCDF4.Dataset(path) as nc:
        mask = np.asarray(nc.variables[variable][0])
        lat = np.asarray(nc.variables["lat"][:])
        lon = np.asarray(nc.variables["lon"][:])
    full_mask = matlab_vectorize(mask) == ocean_value
    indices = np.flatnonzero(full_mask).astype(np.int64)
    return full_mask, indices, lat, lon


def load_ocean_matrix(path: str | Path, ocean_indices: np.ndarray, variable: str = "sst") -> np.ndarray:
    source = ensure_original_only(path)
    with netCDF4.Dataset(source) as nc:
        var = nc.variables[variable]
        n_time, n_lat, n_lon = var.shape
        matrix = np.empty((len(ocean_indices), n_time), dtype=np.float64)
        # MATLAB ncread promotes packed integers to double, then applies the
        # stored (float32) scale/offset in double precision. netCDF4-python's
        # automatic path instead performs float32 arithmetic, differing by ~2e-6.
        scale = float(getattr(var, "scale_factor", 1.0))
        offset = float(getattr(var, "add_offset", 0.0))
        var.set_auto_maskandscale(False)
        for t in range(n_time):
            decoded = np.asarray(var[t], dtype=np.float64) * scale + offset
            full = matlab_vectorize(decoded)
            matrix[:, t] = full[ocean_indices]
    return matrix


def preprocess_original(train_path: str | Path, test_path: str | Path, mask_path: str | Path,
                        sst_variable: str = "sst", mask_variable: str = "mask", ocean_value: int = 1):
    full_mask, ocean_indices, lat, lon = load_ocean_layout(mask_path, mask_variable, ocean_value)
    train_raw = load_ocean_matrix(train_path, ocean_indices, sst_variable)
    test_raw = load_ocean_matrix(test_path, ocean_indices, sst_variable)
    train_mean = np.mean(train_raw, axis=1, dtype=np.float64)
    train = train_raw - train_mean[:, None]
    test = test_raw - train_mean[:, None]
    return train, test, train_mean, full_mask, ocean_indices, lat, lon


def ocean_sensor_coordinates(ocean_indices: np.ndarray, sensor_indices: np.ndarray,
                             lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    full = ocean_indices[np.asarray(sensor_indices, dtype=np.int64)]
    lat_index = full // len(lon)
    lon_index = full % len(lon)
    return np.column_stack((lat[lat_index], lon[lon_index]))
