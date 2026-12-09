#!/usr/bin/env python3
"""Create the v1.36 RQ1 execution audit without calling any watermark code.

The formal campaign is deliberately not started when a frozen execution
contract is inconsistent.  This script records the complete pre-registered
unit schedule, hashes of the frozen inputs, and read-only findings from the
v1.35 pilot.  It never imports an embedder or detector and never writes into
the historical v1.35 directory.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rq1_full_v1.36"
MANIFEST = ROOT / "manifests" / "rq1_formal_host_blocks_v1.34.json"
KEYS = ROOT / "manifests" / "key_null_manifest.json"
SOURCE = ROOT / "data" / "processed" / "oisst_train_original.nc"
MASK = ROOT / "data" / "lsmask.nc"
REGISTRY = ROOT / "configs" / "method_registry.yaml"
RUNNER = ROOT / "scripts" / "run_rq1_formal_pilot_v1_35.py"
KEY_IMPL = ROOT / "SciWaterBench" / "owb" / "keys.py"

METHODS = [
    ("AK", "blind_ownership"),
    ("SRP-WM", "blind_ownership"),
    ("ST-Mark", "semi_blind_reference"),
    ("HGW-OISST-adapted", "semi_blind_reference"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_host_audit() -> dict:
    manifest = json.loads(MANIFEST.read_text())
    with netCDF4.Dataset(SOURCE) as ds:
        var = ds.variables["sst"]
        var.set_auto_maskandscale(False)
        packed = np.asarray(var[1618:1670, :, :])
        lat = np.asarray(ds.variables["lat"][:])
        lon = np.asarray(ds.variables["lon"][:])
    with netCDF4.Dataset(MASK) as ds:
        mask = np.asarray(ds.variables["mask"][0]) == 1

    blocks = {}
    for b in manifest["spatial_blocks"]:
        lo, hi = b["lat_index_bounds"]
        blocks[b["spatial_id"]] = {
            "expected_ocean_count": int(b["ocean_count"]),
            "expected_valid_sst_count": int(b["valid_sst_count"]),
            "observed_ocean_count": int(mask[lo : hi + 1].sum()),
            "observed_valid_sst_count": int((packed[:, lo : hi + 1][..., mask[lo : hi + 1]] != 32767).sum()),
            "manifest_lat_order": b["latitude_order"],
            "source_lat_order": "descending" if np.all(np.diff(lat) < 0) else "not_descending",
            "source_lon_order": "ascending" if np.all(np.diff(lon) > 0) else "not_ascending",
            "time_indices": [1618, 1669],
        }
    return {
        "source_sha256": sha256(SOURCE),
        "mask_sha256": sha256(MASK),
        "manifest_sha256_file": sha256(MANIFEST),
        "manifest_declared_hash": manifest["hash"]["manifest_sha256"],
        "source_shape_slice": list(packed.shape),
        "mask_shape": list(mask.shape),
        "mask_ocean_count": int(mask.sum()),
        "blocks": blocks,
        "packing": manifest["packing"],
        "primary_key": manifest["primary_key"],
        "confirmation_time_indices": list(range(1618, 1670)),
        "test_read": False,
    }


def pilot_audit() -> dict:
    """Audit claims and shapes only; no method entry point is imported."""
    findings: list[dict] = []
    runner_text = RUNNER.read_text(encoding="utf-8")
    if re.search(r'"sst_only_modified"\s*:\s*True', runner_text):
        findings.append({
            "id": "pilot_checks_not_measurements",
            "severity": "blocking",
            "evidence": "run_rq1_formal_pilot_v1_35.py assigns sst_only_modified, mask_unchanged, pk_unchanged and side_information_schema to literal True",
        })
    if "np.arange(52" in runner_text:
        findings.append({
            "id": "hgw_pk_time_origin",
            "severity": "blocking",
            "evidence": "runner constructs HGW PK time component with np.arange(52), while the locked confirmation PK uses global indices 1618..1669",
        })
    key_text = KEY_IMPL.read_text(encoding="utf-8")
    if "hmac.new(master,label.encode(),hashlib.sha256)" in key_text:
        findings.append({
            "id": "key_derivation_mismatch",
            "severity": "blocking",
            "evidence": "implementation uses direct HMAC-SHA256; key_null_manifest registers HKDF-SHA256 from an external lock-time root secret",
        })

    with netCDF4.Dataset(SOURCE) as ds:
        v = ds.variables["sst"]
        v.set_auto_maskandscale(True)
        src = np.asarray(v[1618:1670, :, :])
    with netCDF4.Dataset(MASK) as ds:
        ocean = np.asarray(ds.variables["mask"][0]) == 1

    pilot_dir = ROOT / "results" / "rq1_formal_pilot_v1.35"
    observed = {}
    for method, detection_class in METHODS:
        rows = json.loads((pilot_dir / f"{method}_artifacts.json").read_text())
        observed[method] = {
            "pilot_rows": len(rows),
            "pilot_statuses": {s: sum(r.get("status") == s for r in rows) for s in sorted({r.get("status") for r in rows})},
            "reported_n": sorted({r.get("level1", {}).get("n") for r in rows}),
            "expected_n_by_block": {
                "S01_north_latitude_half": int(ocean[:90].sum() * 52),
                "S02_south_latitude_half": int(ocean[90:].sum() * 52),
            },
            "detection_class": detection_class,
        }
        for block_name in ["S01_north_latitude_half", "S02_south_latitude_half"]:
            row = next((r for r in rows if r.get("host_block") == block_name), None)
            if row is None:
                continue
            artifact = ROOT / row["artifact"]
            if method in {"ST-Mark", "SRP-WM"} and artifact.suffix == ".nc":
                with netCDF4.Dataset(artifact) as ds:
                    vv = ds.variables["sst"]
                    vv.set_auto_maskandscale(True)
                    cand = np.asarray(vv[:])
                    names = list(ds.variables)
                block = row["host_block"]
                lo, hi = (0, 90) if block.startswith("S01") else (90, 180)
                # ST-Mark wrote an ascending-latitude native artifact.  Align
                # it back to the locked descending source before this audit;
                # this is still not a Level-1 campaign measurement.
                if method == "ST-Mark" and "latitude" in names:
                    cand = cand[:, ::-1, :]
                land = ~ocean[lo:hi][None, :, :]
                changed = np.abs(np.nan_to_num(cand, nan=999.0) - np.nan_to_num(src[:, lo:hi, :], nan=999.0)) > 1e-12
                observed[method].setdefault("artifact_audit", []).append({
                    "host_block": block,
                    "artifact_variables": names,
                    "artifact_shape": list(cand.shape),
                    "changed_cells_read_only": int(changed.sum()),
                    "changed_land_cells_read_only": int((changed & land).sum()),
                    "reported_n": row.get("level1", {}).get("n"),
                })

    findings.extend([
        {"id": "stmark_mask_and_denominator", "severity": "blocking", "evidence": "pilot ST-Mark rows report n=1,684,800 for each family; locked ocean denominators are 1,097,096 and 1,202,292, and the artifact coordinate order is ascending for the north family"},
        {"id": "srp_land_nan_and_schema", "severity": "blocking", "evidence": "pilot SRP-WM NetCDF materializes land as NaN and its strict side-information schema rejects the execution wrapper fields"},
        {"id": "stmark_schema_and_claim", "severity": "blocking", "evidence": "pilot ST-Mark side-information wrapper has fields outside additionalProperties=false schema; detection records use exact_recovery while the native record can have NC>=0.75 with exact_recovery=false"},
    ])
    schema_audit = {}
    for method, schema_rel in [("ST-Mark", "schemas/stmark_side_information.json"), ("SRP-WM", "schemas/srpwm_side_information.json")]:
        rows = json.loads((pilot_dir / f"{method}_artifacts.json").read_text())
        first = rows[0]
        side_dir = ROOT / "results" / "rq1_formal_pilot_v1.35" / "artifacts" / method / "embed_001" / first["host_block"]
        side_path = side_dir / "side_information.json"
        if not side_path.exists() and method == "ST-Mark":
            side_path = ROOT / "results" / "rq1_formal_pilot_v1.35" / "artifacts" / method / "embed_001" / first["host_block"] / "side_information.json"
        side = json.loads(side_path.read_text()) if side_path.exists() else {}
        schema = json.loads((ROOT / schema_rel).read_text())
        props = set(schema.get("properties", {}))
        schema_audit[method] = {
            "schema": schema_rel,
            "side_information_path": str(side_path.relative_to(ROOT)),
            "required_missing": sorted(set(schema.get("required", [])) - set(side)),
            "unexpected_fields": sorted(set(side) - props) if schema.get("additionalProperties") is False else [],
            "additional_properties_false": schema.get("additionalProperties") is False,
        }
    return {"findings": findings, "pilot_observations": observed, "schema_audit": schema_audit, "historical_pilot_is_not_formal_evidence": True}


def schedule() -> list[dict]:
    keys = [f"embed_{i:03d}" for i in range(1, 21)]
    blocks = ["S01_north_latitude_half", "S02_south_latitude_half"]
    units = []
    for method, detection_class in METHODS:
        nulls = (["original_correct_key", "watermarked_wrong_key"] if detection_class == "blind_ownership" else ["reference_null", "wrong_reference"])
        for key_id in keys:
            for block in blocks:
                base = {"method": method, "detection_class": detection_class, "key_id": key_id, "host_block": block}
                units.append({**base, "stage": "artifact_generation", "status": "NOT_RUN"})
                units.append({**base, "stage": "detection", "trial": "positive", "status": "NOT_RUN"})
                for trial in nulls:
                    units.append({**base, "stage": "detection", "trial": trial, "status": "NOT_RUN"})
                units.append({**base, "stage": "level1", "metrics": ["RMSE", "MAE", "bias", "max_delta"], "status": "NOT_RUN"})
    return units


def cell_results() -> list[dict]:
    """One explicit report row per method × key × locked host block."""
    keys = [f"embed_{i:03d}" for i in range(1, 21)]
    blocks = ["S01_north_latitude_half", "S02_south_latitude_half"]
    rows = []
    for method, detection_class in METHODS:
        trials = (["positive", "original_correct_key", "watermarked_wrong_key"]
                  if detection_class == "blind_ownership" else
                  ["positive", "reference_null", "wrong_reference"])
        for key_id in keys:
            for block in blocks:
                rows.append({
                    "method": method,
                    "detection_class": detection_class,
                    "key_id": key_id,
                    "host_block": block,
                    "artifact": {"status": "NOT_RUN", "valid": None, "na_reason": "BLOCKED_FROZEN_CONTRACT_CONFLICT"},
                    "detection": {t: {"status": "NOT_RUN", "accepted": None, "n": 0, "ci95": [None, None], "na_reason": "BLOCKED_FROZEN_CONTRACT_CONFLICT"} for t in trials},
                    "level1": {m: None for m in ["RMSE", "MAE", "bias", "max_delta"]},
                    "level1_status": "NOT_RUN",
                    "level1_na_reason": "BLOCKED_FROZEN_CONTRACT_CONFLICT",
                })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keys = json.loads(KEYS.read_text())
    frozen = {
        "protocol": "v1.32",
        "host_manifest": str(MANIFEST.relative_to(ROOT)),
        "key_null_manifest": str(KEYS.relative_to(ROOT)),
        "methods": [m for m, _ in METHODS],
        "failure_studies_excluded": ["Shehab", "WGTD"],
        "hashes": {str(p.relative_to(ROOT)): sha256(p) for p in [MANIFEST, KEYS, REGISTRY, SOURCE, MASK, KEY_IMPL, RUNNER]},
        "manifest_declared_hash": json.loads(MANIFEST.read_text())["hash"]["manifest_sha256"],
        "key_derivation_declared": keys["key_panel"]["derivation"],
        "test_read": False,
        "rq2": False,
        "rq3": False,
        "rq4": False,
        "pod": False,
        "eof": False,
        "cpqr": False,
        "lstm": False,
    }
    units = schedule()
    write_json(OUT / "frozen_input_hashes.json", frozen)
    write_json(OUT / "unit_schedule.json", {"scheduled_units": len(units), "units": units})
    cells = cell_results()
    write_json(OUT / "formal_cell_results.json", {"scheduled_cells": len(cells), "cells": cells})
    write_json(OUT / "pilot_contract_audit.json", pilot_audit())
    write_json(OUT / "execution_status.json", {
        "status": "BLOCKED_FROZEN_CONTRACT_CONFLICT",
        "formal_execution_started": False,
        "artifact_generation": "NOT_RUN",
        "detection": "NOT_RUN",
        "level1": "NOT_RUN",
        "scheduled_positive_artifacts": 160,
        "scheduled_detection_presentations": 480,
        "scheduled_level1_cells": 160,
        "valid_n": 0,
        "accepted": None,
        "ci95": None,
        "na_reason": "Frozen key, mask/PK mapping, and side-information contracts are inconsistent with available execution path; starting would require prohibited changes.",
    })


if __name__ == "__main__":
    main()
