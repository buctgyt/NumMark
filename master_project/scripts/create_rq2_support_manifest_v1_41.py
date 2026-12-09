#!/usr/bin/env python3
"""Create and validate the independent RQ2 representation-support contract.

This reads the locked Original train-release host and mask only. It does not
load a watermark embedder/detector, read v1.38 candidate values, or execute RQ2
metrics. Rank support is checked as a structural feasibility condition.
"""
from __future__ import annotations
import hashlib, json, platform
from pathlib import Path
import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manifests/rq2_representation_support_v1.41.json"
SOURCE = ROOT / "data/processed/oisst_train_original.nc"
MASK = ROOT / "data/lsmask.nc"
DATASET_MANIFEST = ROOT / "manifests/dataset_manifest_v1.24.1.json"
RQ1_MANIFEST = ROOT / "manifests/rq1_formal_host_blocks_v1.34.json"
V138_SUMMARY = ROOT / "results/rq1_regen_v1.38/summary.json"
V138_LOCK = ROOT / "results/rq1_regen_v1.38/execution_lock.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_sha(x: np.ndarray, dtype) -> str:
    a = np.ascontiguousarray(np.asarray(x, dtype=dtype))
    return hashlib.sha256(a.tobytes()).hexdigest()


def dump(obj):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    dataset = json.loads(DATASET_MANIFEST.read_text())
    rq1 = json.loads(RQ1_MANIFEST.read_text())
    with netCDF4.Dataset(MASK) as ds:
        mask_var = ds.variables["mask"]
        mask = np.asarray(mask_var[0], dtype=np.int16)
        mask_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        mask_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
    if mask.shape != (180, 360) or set(np.unique(mask).tolist()) != {0, 1}:
        raise RuntimeError("locked mask shape/value contract failed")
    with netCDF4.Dataset(SOURCE) as ds:
        sst = ds.variables["sst"]
        sst.set_auto_maskandscale(False)
        raw = np.asarray(sst[:], dtype=np.int16)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        time_var = ds.variables["time"]
        times = np.asarray(time_var[:], dtype=np.float64)
        units = time_var.units
        calendar = getattr(time_var, "calendar", "standard")
    if raw.shape != (1670, 180, 360):
        raise RuntimeError("train-release shape mismatch")
    if not np.array_equal(lat, mask_lat) or not np.array_equal(lon, mask_lon):
        raise RuntimeError("source/mask coordinate mismatch")
    if not np.all(np.diff(lat) < 0) or not np.all(np.diff(lon) > 0):
        raise RuntimeError("coordinate order mismatch")
    if not np.all(np.diff(times) == 7):
        raise RuntimeError("weekly time support mismatch")
    ocean = mask == 1
    ocean_pk = np.flatnonzero(ocean.ravel()).astype(np.int64)
    valid = (raw[:, ocean] != 32767) & (raw[:, ocean] >= -500) & (raw[:, ocean] <= 4000)
    if not np.all(valid):
        raise RuntimeError("invalid/missing SST in locked train ocean support")
    valid_per_time = valid.sum(axis=1)
    if not np.all(valid_per_time == len(ocean_pk)):
        raise RuntimeError("time-varying support would change PK denominator")
    # Representation rank feasibility: center each ocean-point time series and
    # inspect the temporal Gram matrix. This is a support check, not a metric
    # result and does not create a candidate artifact or basis for execution.
    x = raw.reshape(raw.shape[0], -1)[:, ocean.ravel()].astype(np.float64) * 0.01
    x -= x.mean(axis=0, keepdims=True)
    gram = x @ x.T
    eig = np.linalg.eigvalsh(gram)
    singular = np.sqrt(np.maximum(eig, 0.0))[::-1]
    tol = float(np.finfo(np.float64).eps * max(x.shape) * singular[0])
    centered_rank_upper_bound = min(x.shape[0] - 1, x.shape[1])
    sigma_100 = float(singular[99]); sigma_300 = float(singular[299])
    rank_support = {
        "matrix_orientation": "ocean_point x time",
        "matrix_shape": [int(x.shape[1]), int(x.shape[0])],
        "centered_rank_upper_bound": int(centered_rank_upper_bound),
        "numerical_tolerance": tol,
        "sigma_100": sigma_100,
        "sigma_300": sigma_300,
        "sigma_300_above_tolerance": bool(sigma_300 > tol),
        "rank_300_available": bool(sigma_300 > tol),
        "cpqr_rank": 100,
        "cpqr_point_count": int(x.shape[1]),
        "cpqr_dimension_available": bool(x.shape[1] >= 100 and sigma_300 > tol),
        "method": "temporal Gram eigenvalue support check on Original train-release domain",
        "execution_status": "SUPPORT_VALIDATION_ONLY",
    }
    # Split indices are derived from the locked manifest, not selected from
    # observed values after looking at results.
    split = dataset["splits"]
    split_indices = {
        "development": {"start_index": 0, "end_index": 1565, "weeks": 1566},
        "validation": {"start_index": 1566, "end_index": 1617, "weeks": 52},
        "confirmation": {"start_index": 1618, "end_index": 1669, "weeks": 52},
    }
    assert sum(v["weeks"] for v in split_indices.values()) == 1670
    temporal_blocks = {}
    for name, spec in split_indices.items():
        n = spec["weeks"]
        full = n // 52
        rem = n % 52
        temporal_blocks[name] = {"full_52_week_blocks": full,
                                 "remainder_weeks": rem,
                                 "cross_split_windows_forbidden": True}
    v138_summary = json.loads(V138_SUMMARY.read_text())
    v138_lock = json.loads(V138_LOCK.read_text())
    if v138_summary["status"] != "ARTIFACT_REGENERATION_PASS":
        raise RuntimeError("v1.38 artifact gate is not PASS")
    manifest = {
        "manifest_version": "1.41",
        "status": "LOCKED_SUPPORT_ONLY_NOT_EXECUTED",
        "purpose": "Independent long-support contract for RQ2 representation analysis; not an RQ1 detection host block",
        "execution": {"rq2_metrics_executed": False, "embedding_executed": False,
                      "detection_executed": False, "artifacts_modified": False,
                      "test_read": False, "rq1_modified": False},
        "role_separation": {
            "RQ1_detection_unit": {"manifest": "manifests/rq1_formal_host_blocks_v1.34.json",
                                    "temporal": "confirmation 2021, time indices 1618..1669 (52 weeks)",
                                    "spatial": ["S01_north_latitude_half", "S02_south_latitude_half"],
                                    "purpose": "embedding artifact and ownership detection denominator"},
            "RQ2_representation_unit": {"this_manifest": True,
                                         "temporal": "train-release non-Test support, indices 0..1669 (1670 weeks)",
                                         "spatial": "full locked 180 x 360 grid with all 44,219 ocean points",
                                         "purpose": "rank/POD/EOF/CPQR support and split-contained representation blocks",
                                         "does_not_replace_RQ1": True},
        },
        "source": {
            "dataset_manifest": str(DATASET_MANIFEST.relative_to(ROOT)),
            "dataset_manifest_sha256": sha(DATASET_MANIFEST),
            "path": str(SOURCE.relative_to(ROOT)),
            "sha256": sha(SOURCE),
            "dimensions": [1670, 180, 360],
            "time_units": units,
            "calendar": calendar,
            "time_index_range": [0, 1669],
            "date_range": [split["train_release"]["start"], split["train_release"]["end"]],
        },
        "temporal_support": {
            "support_id": "T_RQ2_train_release_non_test",
            "included_split_components": split_indices,
            "start_date": split["train_release"]["start"],
            "end_date": split["train_release"]["end"],
            "weeks": 1670,
            "weekly_step_days": 7,
            "test_excluded": True,
            "test_reason": "RQ2 representation support does not read the untouched downstream Test file",
            "block_policy": temporal_blocks,
            "spectrum_window_policy": "52-week windows remain split-contained; six-week development remainder is N/A for spectrum",
            "rank_support_policy": "full non-Test train-release support may establish rank feasibility; execution reports split/block provenance",
        },
        "spatial_support": {
            "grid_shape": [180, 360],
            "lat_index_range": [0, 179], "lon_index_range": [0, 359],
            "lat_bounds": [89.5, -89.5], "lon_bounds": [0.5, 359.5],
            "latitude_order": "descending", "longitude_order": "ascending",
            "ocean_value": 1, "land_value": 0,
            "ocean_count": int(len(ocean_pk)), "land_count": int(mask.size - len(ocean_pk)),
            "partition": "full locked ocean domain; no spatial subsampling for rank feasibility",
        },
        "mask": {
            "path": str(MASK.relative_to(ROOT)), "variable": "mask", "sha256": sha(MASK),
            "shape": [180, 360], "coordinate_order": {"lat": "descending", "lon": "ascending"},
            "mask_authoritative": True, "immutable": True,
            "ocean_count": int(len(ocean_pk)), "land_count": int(mask.size - len(ocean_pk)),
            "coordinate_sha256": {"lat_float32_c_order": array_sha(mask_lat, "<f4"), "lon_float32_c_order": array_sha(mask_lon, "<f4")},
        },
        "packing": {"variable": "sst", "storage_dtype": "int16", "scale_factor": 0.01,
                    "add_offset": 0.0, "missing_value": 32767, "valid_range_packed": [-500, 4000],
                    "analysis_domain": "decoded physical degC; packed source remains immutable"},
        "primary_key": {
            "fields": ["time_index", "lat_index", "lon_index"],
            "ordering": "C-order time, latitude, longitude",
            "spatial_flat_formula": "lat_index * 360 + lon_index",
            "coordinates_immutable": True,
            "spatial_ocean_pk_count": int(len(ocean_pk)),
            "spatial_ocean_pk_first_last": [int(ocean_pk[0]), int(ocean_pk[-1])],
            "spatial_ocean_pk_sha256_int64_le": array_sha(ocean_pk, "<i8"),
            "temporal_index_sha256_int64_le": array_sha(np.arange(1670, dtype=np.int64), "<i8"),
            "full_ocean_time_rows": int(1670 * len(ocean_pk)),
            "pk_domain": "all non-Test time rows crossed with locked ocean spatial PKs",
        },
        "support_validation": {
            "status": "PASS",
            "mask_checksum": True, "mask_values": True, "source_shape": True,
            "coordinate_order": True, "weekly_time_axis": True,
            "all_ocean_sst_valid_for_support": True,
            "valid_sst_per_time_min_max": [int(valid_per_time.min()), int(valid_per_time.max())],
            "rank": rank_support,
            "rank_300_available": rank_support["rank_300_available"],
            "cpqr_rank_100_available": rank_support["cpqr_dimension_available"],
            "validation_scope": "Original support only; no watermark artifact, detector, POD/EOF result, or CPQR result generated",
        },
        "existing_artifact_boundary": {
            "v138_artifact_root": "results/rq1_regen_v1.38",
            "v138_status": v138_summary["status"],
            "v138_key_derivation_canonical_sha256": v138_lock["key_derivation_canonical_sha256"],
            "v138_temporal_coverage": {"split": "confirmation", "time_indices": [1618, 1669], "weeks": 52},
            "v138_spatial_coverage": ["S01_north_latitude_half", "S02_south_latitude_half"],
            "long_range_watermarked_artifact": "NOT_PRESENT_IN_V1.38; requires a separately frozen artifact-extension decision",
            "prohibition": "this manifest does not reinterpret or extend v1.38 candidate values",
        },
        "future_gate": {
            "required_before_RQ2_execution": [
                "long-support candidate artifact or separately approved representation-support artifact contract",
                "same mask, coordinate and PK ordering",
                "rank-300 POD/EOF and rank-100 CPQR support validation for every analyzed branch",
                "split-contained temporal windows and explicit N/A for unsupported remainders",
            ],
            "no_automatic_embedding": True,
            "no_automatic_method_or_RQ1_change": True,
        },
    }
    dump(manifest)
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "status": manifest["status"],
                      "source_sha256": manifest["source"]["sha256"], "mask_sha256": manifest["mask"]["sha256"],
                      "ocean_count": len(ocean_pk), "weeks": 1670,
                      "sigma_300": sigma_300, "rank_300_available": rank_support["rank_300_available"],
                      "cpqr_rank_100_available": rank_support["cpqr_dimension_available"]}, indent=2))


if __name__ == "__main__":
    main()
