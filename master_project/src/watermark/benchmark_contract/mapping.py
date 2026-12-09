"""Locked OISST host mapping helpers.

The functions only construct indices and immutable-host validation masks. They
do not modify a host array and do not call a watermark method.
"""
from __future__ import annotations

import numpy as np


def global_spatial_indices(mask: np.ndarray, lat0: int, lat1: int, lon0: int, lon1: int, nlon: int = 360) -> np.ndarray:
    local = np.asarray(mask[lat0:lat1 + 1, lon0:lon1 + 1], dtype=bool)
    flat = np.flatnonzero(local.ravel())
    width = lon1 - lon0 + 1
    return ((flat // width + lat0) * nlon + (flat % width + lon0)).astype(np.int64)


def global_pk(time_indices: np.ndarray, spatial_indices: np.ndarray, nspace: int = 180 * 360) -> np.ndarray:
    t = np.asarray(time_indices, dtype=np.int64).reshape(-1, 1)
    s = np.asarray(spatial_indices, dtype=np.int64).reshape(1, -1)
    return (t * nspace + s).reshape(-1)


def stmark_native_view(packed: np.ndarray, mask: np.ndarray, lat: np.ndarray, lat0: int, lat1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ST-Mark's registered ascending-lat view and its ocean mask.

    The canonical file remains descending latitude. The view is explicitly
    reversible and carries the mask from the locked host, never a finite-value
    inferred mask.
    """
    view = np.asarray(packed[:, lat0:lat1 + 1, :])[:, ::-1, :]
    native_lat = np.asarray(lat[lat0:lat1 + 1])[::-1]
    native_mask = np.asarray(mask[lat0:lat1 + 1, :], dtype=bool)[::-1, :]
    return view, native_lat, native_mask


def srp_grid_from_ocean(ocean_values: np.ndarray, original_grid: np.ndarray, local_ocean: np.ndarray) -> np.ndarray:
    """Put SRP ocean values into an unchanged copy of the original grid."""
    out = np.array(original_grid, copy=True)
    out.reshape(out.shape[0], -1)[:, np.asarray(local_ocean, dtype=np.int64)] = ocean_values
    return out

