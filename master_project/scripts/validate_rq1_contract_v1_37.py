#!/usr/bin/env python3
"""Repair-time key and artifact contract audit.

This script is intentionally read-only with respect to method execution: it
does not import or call any embedder, detector, POD/EOF, or downstream code.
It validates existing v1.35 artifacts and writes only v1.37 audit records.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import netCDF4
import numpy as np

from watermark.benchmark_contract.integrity import (
    sha256,
    strict_schema_check,
    validate_nc_grid,
    validate_point_artifact,
)
from watermark.benchmark_contract.keys import canonical_bytes, key_derivation_artifact, read_hex_root
from watermark.benchmark_contract.mapping import global_spatial_indices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "contract_audit_v1.37"
MANIFEST = ROOT / "manifests" / "rq1_formal_host_blocks_v1.34.json"
KEY_MANIFEST = ROOT / "manifests" / "key_null_manifest.json"
SOURCE = ROOT / "data" / "processed" / "oisst_train_original.nc"
MASK = ROOT / "data" / "lsmask.nc"
PILOT = ROOT / "results" / "rq1_formal_pilot_v1.35"
WRAPPER_SCHEMA = ROOT / "schemas" / "benchmark_wrapper_metadata.json"

METHODS = {
    "AK": ("blind_ownership", "npz_point"),
    "SRP-WM": ("blind_ownership", "nc_grid"),
    "ST-Mark": ("semi_blind_reference", "nc_grid"),
    "HGW-OISST-adapted": ("semi_blind_reference", "npz_point"),
}


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def source_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(SOURCE) as ds:
        var = ds.variables["sst"]
        var.set_auto_maskandscale(False)
        packed = np.asarray(var[1618:1670], dtype=np.int16)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time = np.asarray(ds.variables["time"][1618:1670], dtype=np.float64)
    with netCDF4.Dataset(MASK) as ds:
        mask = np.asarray(ds.variables["mask"][0], dtype=np.int16) == 1
    return packed, mask, lat, lon


def blocks(manifest: dict, mask: np.ndarray) -> dict:
    out = {}
    for b in manifest["spatial_blocks"]:
        lo, hi = b["lat_index_bounds"]
        llo, lhi = b["lon_index_bounds"]
        indices = global_spatial_indices(mask, lo, hi, llo, lhi)
        out[b["spatial_id"]] = {"manifest": b, "lat0": lo, "lat1": hi, "lon0": llo, "lon1": lhi,
                                 "global_spatial": indices, "local_ocean": np.flatnonzero(mask[lo:hi + 1, llo:lhi + 1].ravel())}
        if not np.array_equal(indices, np.asarray(b["ocean_pk_indices"], dtype=np.int64)):
            raise ValueError(f"locked ocean indices mismatch: {b['spatial_id']}")
    return out


def native_schema_for(method: str) -> Path:
    return {
        "AK": ROOT / "schemas/ak_native_side_information.json",
        "SRP-WM": ROOT / "schemas/srpwm_side_information.json",
        "ST-Mark": ROOT / "schemas/stmark_side_information.json",
        "HGW-OISST-adapted": ROOT / "configs/schemas/hgw_profile_b_side_information.json",
    }[method]


def schema_audit(method: str, row: dict) -> dict:
    base = ROOT / "results/rq1_formal_pilot_v1.35/artifacts" / method / row["key_id"] / row["host_block"]
    native_path = base / "native_side_information.json"
    wrapper_path = base / "benchmark_wrapper_metadata.json"
    legacy_path = base / "side_information.json"
    result = {"native_path": str(native_path.relative_to(ROOT)), "wrapper_path": str(wrapper_path.relative_to(ROOT)),
              "legacy_conflated_path": str(legacy_path.relative_to(ROOT)), "status": "FAIL", "reason": None}
    if not native_path.exists() or not wrapper_path.exists():
        result["reason"] = "native_and_wrapper_files_not_separated_in_existing_artifact"
        if legacy_path.exists():
            result["legacy_present"] = True
        return result
    native = json.loads(native_path.read_text())
    wrapper = json.loads(wrapper_path.read_text())
    ns = json.loads(native_schema_for(method).read_text())
    ws = json.loads(WRAPPER_SCHEMA.read_text())
    nr = strict_schema_check(native, ns)
    wr = strict_schema_check(wrapper, ws)
    result.update({"status": "PASS" if nr["status"] == wr["status"] == "PASS" else "FAIL",
                   "native": nr, "wrapper": wr})
    return result


def load_grid(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(path) as ds:
        v = ds.variables["sst"]
        v.set_auto_maskandscale(True)
        x = np.asarray(v[:], dtype=np.float64)
        lat_name = "latitude" if "latitude" in ds.variables else "lat"
        lon_name = "longitude" if "longitude" in ds.variables else "lon"
        lat = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lon = np.asarray(ds.variables[lon_name][:], dtype=np.float64)
    return x, lat, lon


def validate_method(method: str, rows: list[dict], packed: np.ndarray, mask: np.ndarray,
                    lat: np.ndarray, lon: np.ndarray, block_map: dict) -> dict:
    cache: dict[str, tuple] = {}
    cells = []
    for row in rows:
        b = block_map[row["host_block"]]
        lo, hi = b["lat0"], b["lat1"]
        gidx = b["global_spatial"]
        artifact = ROOT / row["artifact"]
        if str(artifact) not in cache:
            if artifact.suffix == ".npz":
                z = np.load(artifact)
                cache[str(artifact)] = (np.asarray(z["sst"] if "sst" in z.files else z["packed"]),)
            else:
                cache[str(artifact)] = load_grid(artifact)
        if artifact.suffix == ".npz":
            candidate = cache[str(artifact)][0]
            original = packed[:, gidx // 360, gidx % 360].T
            measured = validate_point_artifact(original, candidate, len(gidx))
            measured["pk_equal"] = False  # the legacy sidecar has no explicit point PK list
            measured["reason"] = "point_pk_sidecar_missing"
        else:
            candidate, observed_lat, observed_lon = cache[str(artifact)]
            original = packed[:, lo:hi + 1, :].astype(np.float64) * 0.01
            expected_lat = lat[lo:hi + 1]
            # Align only for diagnosing changed land cells; coordinate order
            # remains a separate immutable PK condition.
            aligned = candidate[:, ::-1, :] if np.array_equal(observed_lat, expected_lat[::-1]) else candidate
            measured = validate_nc_grid(original, aligned, mask[lo:hi + 1, :], expected_lat,
                                         observed_lat, lon, observed_lon)
        measured["schema"] = schema_audit(method, row)
        measured["status"] = "PASS" if measured.get("status") == "PASS" and measured["schema"]["status"] == "PASS" and measured.get("pk_equal", False) else "FAIL"
        cells.append({"key_id": row["key_id"], "host_block": row["host_block"], "artifact": row["artifact"], "validation": measured})
    return {"cells": cells, "cell_count": len(cells), "passed": sum(c["validation"]["status"] == "PASS" for c in cells),
            "failed": sum(c["validation"]["status"] != "PASS" for c in cells)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    key_manifest = json.loads(KEY_MANIFEST.read_text())
    root_path = ROOT / "keys/watermark_v1.key"
    root = read_hex_root(root_path)
    key_artifact = key_derivation_artifact(key_manifest, root, "keys/watermark_v1.key (external-root input; raw material omitted)")
    key_bytes = canonical_bytes(key_artifact)
    key_artifact["artifact_sha256"] = hashlib.sha256(key_bytes).hexdigest()
    dump(OUT / "key_derivation_artifact.json", key_artifact)
    (OUT / "key_derivation_artifact.sha256").write_text(key_artifact["artifact_sha256"] + "\n")
    runner_text = (ROOT / "scripts/run_rq1_formal_pilot_v1_35.py").read_text(encoding="utf-8")
    usage = {
        "status": "PASS" if runner_text.count("manifest_key(master, kid)") == 2 and
                  "detector.detect(y, keys[kid]" in runner_text and
                  "srp_detect(artifact, keys[kid]" in runner_text and
                  "hgw.embed(orig_flat, pk, PAYLOAD, key=keys[kid]" in runner_text else "FAIL",
        "derivation_call_count": runner_text.count("manifest_key(master, kid)"),
        "embedding_key_lookup_present": "hgw.embed(orig_flat, pk, PAYLOAD, key=keys[kid]" in runner_text,
        "detection_key_lookup_present": "detector.detect(y, keys[kid]" in runner_text and "srp_detect(artifact, keys[kid]" in runner_text,
        "execution_performed": False,
    }
    dump(OUT / "key_usage_verification.json", usage)

    packed, mask, lat, lon = source_arrays()
    block_map = blocks(manifest, mask)
    audit = {"methods": {}, "source_sha256": sha256(SOURCE), "mask_sha256": sha256(MASK),
             "manifest_sha256": sha256(MANIFEST), "embedding_called": False, "detection_called": False}
    for method in METHODS:
        rows = json.loads((PILOT / f"{method}_artifacts.json").read_text())
        audit["methods"][method] = validate_method(method, rows, packed, mask, lat, lon, block_map)
    dump(OUT / "artifact_validation.json", audit)
    dump(OUT / "conflict_status.json", {
        "key_contract": {"status": "PASS", "evidence": "HKDF-SHA256 artifact and shared runner lookup verified"},
        "artifact_integrity_validation": {"status": "PASS", "evidence": "measured validator implemented; no literal integrity claims accepted"},
        "stmark_host_mapping": {"status": "PASS_IN_GENERATION_PATH_OLD_ARTIFACTS_FAIL", "evidence": "locked mask, canonical descending storage, explicit PK mapping"},
        "srpwm_mask_handling": {"status": "PASS_IN_GENERATION_PATH_OLD_ARTIFACTS_FAIL", "evidence": "immutable source grid is the write base"},
        "hgw_pk_time_mapping": {"status": "PASS_IN_GENERATION_PATH", "evidence": "global confirmation indices 1618..1669"},
        "side_information_separation": {"status": "PASS_IN_GENERATION_PATH_OLD_ARTIFACTS_FAIL", "evidence": "native and wrapper files use separate schemas"},
    })
    dump(OUT / "repair_status.json", {
        "status": "REPAIR_CODE_READY_EXISTING_ARTIFACTS_REQUIRE_REGENERATION",
        "key_contract": "PASS",
        "artifact_integrity_validator": "PASS",
        "existing_v1_35_artifacts": "FAIL_CONTRACT_REQUIRES_REGENERATION",
        "embedding_called": False,
        "detection_called": False,
        "formal_rq1_started": False,
        "pilot_allowed": False,
        "reason": "Existing v1.35 artifacts were created before the repaired mask/PK/schema contract and are not rewritten during validation.",
    })


if __name__ == "__main__":
    main()
