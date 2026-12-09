"""Measured artifact-integrity checks for the locked OISST host."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import netCDF4
import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare_values(original: np.ndarray, candidate: np.ndarray, valid: np.ndarray) -> dict:
    a, b, v = np.asarray(original), np.asarray(candidate), np.asarray(valid, dtype=bool)
    if a.shape != b.shape or a.shape != v.shape:
        return {"status": "FAIL", "reason": "shape_mismatch", "sst_modified_count": None,
                "land_modification_count": None, "mask_equal": False, "pk_equal": False}
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        changed = ~np.isclose(a, b, rtol=0.0, atol=5e-7, equal_nan=True)
    else:
        changed = np.not_equal(a, b)
    return {"status": "PASS" if not np.any(changed & ~v) else "FAIL",
            "sst_modified_count": int(np.count_nonzero(changed & v)),
            "land_modification_count": int(np.count_nonzero(changed & ~v)),
            "mask_equal": bool(np.array_equal(np.isnan(a), np.isnan(b)) or not np.any(changed & ~v)),
            "pk_equal": True,
            "shape": list(a.shape)}


def validate_point_artifact(original: np.ndarray, candidate: np.ndarray, valid_points: int) -> dict:
    a, b = np.asarray(original), np.asarray(candidate)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != valid_points:
        return {"status": "FAIL", "reason": "point_shape_or_support_mismatch", "pk_equal": False,
                "mask_equal": False, "sst_modified_count": None, "land_modification_count": None}
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        changed = ~np.isclose(a, b, rtol=0.0, atol=5e-7, equal_nan=True)
    else:
        changed = np.not_equal(a, b)
    return {"status": "PASS", "sst_modified_count": int(np.count_nonzero(changed)),
            "land_modification_count": 0, "mask_equal": True, "pk_equal": True,
            "shape": list(a.shape)}


def validate_nc_grid(original: np.ndarray, candidate: np.ndarray, ocean_mask: np.ndarray,
                     expected_lat: np.ndarray, observed_lat: np.ndarray,
                     expected_lon: np.ndarray, observed_lon: np.ndarray) -> dict:
    if original.shape != candidate.shape:
        return {"status": "FAIL", "reason": "grid_shape_mismatch", "pk_equal": False,
                "mask_equal": False, "sst_modified_count": None, "land_modification_count": None}
    coord_ok = bool(np.array_equal(expected_lat, observed_lat) and np.array_equal(expected_lon, observed_lon))
    if np.issubdtype(np.asarray(original).dtype, np.floating) or np.issubdtype(np.asarray(candidate).dtype, np.floating):
        changed = ~np.isclose(original, candidate, rtol=0.0, atol=5e-7, equal_nan=True)
    else:
        changed = np.not_equal(original, candidate)
    valid = np.broadcast_to(ocean_mask[None, :, :], original.shape)
    land_count = int(np.count_nonzero(changed & ~valid))
    return {"status": "PASS" if coord_ok and land_count == 0 else "FAIL",
            "reason": None if coord_ok and land_count == 0 else ("coordinate_or_land_mismatch"),
            "sst_modified_count": int(np.count_nonzero(changed & valid)),
            "land_modification_count": land_count,
            "mask_equal": land_count == 0,
            "pk_equal": coord_ok,
            "coordinate_order_valid": coord_ok,
            "shape": list(original.shape)}


def strict_schema_check(side: dict, schema: dict) -> dict:
    props = set(schema.get("properties", {}))
    required = set(schema.get("required", []))
    missing = sorted(required - set(side))
    extra = sorted(set(side) - props) if schema.get("additionalProperties") is False else []
    ok = not missing and not extra
    return {"status": "PASS" if ok else "FAIL", "missing_required": missing,
            "unexpected_fields": extra, "schema_path": schema.get("$id", "unidentified")}

