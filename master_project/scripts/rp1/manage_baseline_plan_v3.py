#!/usr/bin/env python3
"""Preserve existing RP1 files and validate/export the new parameter plan.

This utility never embeds watermarks, opens a dataset through a data reader,
fits a model, or changes an existing result. New outputs use exclusive creation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs/rp1/rp1_baseline_parameter_registry_v3.json"
OUT = ROOT / "results/rp1_reorganization_v3"
SNAPSHOT = OUT / "low_distortion_preservation_manifest.json"
FREEZE = ROOT / "results/rp1_confirmation_v2/RP1_FREEZE_RECORD_v1.json"
ARCHIVE_TREES = {
    "results/rp1_confirmation_v2": "frozen_low_distortion_confirmation",
    "results/rp1_multitask_v2": "earlier_RP1_supplement",
    "results/rp1_multitask_v1": "historical_RP2_pilot_despite_RP1_directory_name",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump_new(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_check() -> dict:
    record = json.loads(FREEZE.read_text())
    files = {p: info for group in record["evidence"].values() for p, info in group.items()}
    failures = [p for p, info in files.items()
                if not (ROOT / p).is_file() or digest(ROOT / p) != info["sha256"]]
    return {"files_checked": len(files), "mismatches": failures}


def snapshot() -> None:
    if SNAPSHOT.exists():
        raise FileExistsError(f"Will not replace {SNAPSHOT}")
    check = frozen_check()
    if check["mismatches"]:
        raise ValueError(f"Frozen evidence changed: {check['mismatches']}")
    old = json.loads(FREEZE.read_text())
    paths = {ROOT / p for group in old["evidence"].values() for p in group}
    paths.update({FREEZE, ROOT / "docs/RP1_Freeze_Record_v1.0.md",
                  ROOT / "configs/rp1/rp1_task_registry_v1.json"})
    for tree in ARCHIVE_TREES:
        paths.update(p for p in (ROOT / tree).rglob("*") if p.is_file())
    files = {}
    for path in sorted(paths):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        before = path.stat()
        sha = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"File changed during snapshot: {path}")
        files[str(path.relative_to(ROOT))] = {"bytes": after.st_size, "sha256": sha}
    value = {
        "schema_version": "rp1_low_distortion_preservation_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "in_place_content_inventory_not_a_separate_backup",
        "display_name": "RP1 低扰动预算条件下的历史实验（含超预算方法）",
        "interpretation": "The budget describes the old comparison condition, not a claim that every method met it.",
        "trees": ARCHIVE_TREES,
        "original_freeze_verification": check,
        "frozen_conclusion": old["conclusion"],
        "files_count": len(files), "total_bytes": sum(x["bytes"] for x in files.values()),
        "files": files,
    }
    dump_new(SNAPSHOT, value)
    print(json.dumps({k: value[k] for k in ("files_count", "total_bytes", "mode")}, ensure_ascii=False))


def plan_rows(registry: dict) -> list[dict]:
    rows = []
    for method in registry["methods"]:
        seen = set()
        for scan in method["scans"]:
            keys = list(scan["axes"])
            for values in itertools.product(*(scan["axes"][k] for k in keys)):
                params = {**scan["fixed"], **dict(zip(keys, values))}
                token = json.dumps(params, sort_keys=True)
                # Duplicate historical anchors are not extra independent trials.
                if token in seen:
                    continue
                seen.add(token)
                rows.append({"method_id": method["method_id"], "scan_id": scan["scan_id"],
                             "identity": method["identity"], "status": method["status"],
                             "parameter_origin": scan["origin"], "parameters_json": token,
                             "executed": False})
    return rows


def validate(export: bool) -> None:
    manifest = json.loads(SNAPSHOT.read_text())
    failures = []
    for p, info in manifest["files"].items():
        path = ROOT / p
        if not path.is_file() or path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            failures.append(p)
    added = []
    for tree in ARCHIVE_TREES:
        added.extend(str(p.relative_to(ROOT)) for p in (ROOT / tree).rglob("*")
                     if p.is_file() and str(p.relative_to(ROOT)) not in manifest["files"])
    registry = json.loads(REGISTRY.read_text())
    methods = registry["methods"]
    ids = [m["method_id"] for m in methods]
    assert len(ids) == len(set(ids)), "Duplicate method identity"
    assert registry["execution"]["new_experiments_executed"] is False
    assert registry["scope"]["old_distortion_gate_for_new_admission"] is False
    assert registry["execution"]["future_output_root"] == "results/rp1_strength_study_v3"
    assert registry["scope"]["rp2_methods_included"] is False
    source_ids = set(registry["sources"])
    for method in methods:
        assert set(method["source_ids"]) <= source_ids
        for p in method["local_evidence"] + method["implementation_paths"]:
            assert (ROOT / p).is_file(), f"Missing evidence: {p}"
        if method["status"] != "PARAMETER_GRID_DEFINED_PILOT_PENDING":
            assert not method["scans"], f"Unready method accidentally scheduled: {method['method_id']}"
        for scan in method["scans"]:
            assert scan["axes"] or scan["fixed"]
            assert not (set(scan["axes"]) & set(scan["fixed"]))
            assert all(values and len(values) == len(set(values)) for values in scan["axes"].values())
            assert all(isinstance(v, (int, float)) and v > 0
                       for values in scan["axes"].values() for v in values)
    rows = plan_rows(registry)
    counts = {mid: sum(r["method_id"] == mid for r in rows) for mid in ids}
    assert counts == registry["expected_grid_counts"], (counts, registry["expected_grid_counts"])
    for row in rows:
        p = json.loads(row["parameters_json"])
        if row["method_id"] == "AK":
            import math
            assert 1 <= p["xi"] <= 15 and 1 <= p["gamma"] <= 1000000
            assert math.gcd(p["xi"], p["gamma"]) == 1, "AK selected-bit degeneracy"
        if row["method_id"] == "HGW-OISST-adapted":
            assert p["profile"] == "B" and p["payload_bits"] % 8 == 0
            assert "strength" not in p and "step" not in p
    source_hashes = {p: digest(ROOT / p) for m in methods
                     for p in m["implementation_paths"] + m["local_evidence"]}
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not failures and not added else "FAIL",
        "preserved_file_count": len(manifest["files"]), "changed_or_missing": failures,
        "unexpected_files_in_old_trees": added, "freeze_check": frozen_check(),
        "registry_sha256": digest(REGISTRY), "preservation_manifest_sha256": digest(SNAPSHOT),
        "method_count": len(ids), "planned_parameter_points": len(rows), "grid_counts": counts,
        "new_watermarks_generated": 0, "new_downstream_runs": 0,
        "verification_scope": "File integrity, local evidence paths, parameter schema and counts; no numerical performance validation.",
        "local_evidence_hashes": source_hashes,
    }
    if report["freeze_check"]["mismatches"]:
        report["status"] = "FAIL"
    if report["status"] != "PASS":
        raise ValueError(json.dumps(report, ensure_ascii=False))
    if export:
        with (OUT / "parameter_grid.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        dump_new(OUT / "validation.json", report)
    print(json.dumps({k: report[k] for k in ("status", "preserved_file_count", "method_count",
                                          "planned_parameter_points", "grid_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "check", "export"))
    args = parser.parse_args()
    if args.action == "snapshot":
        snapshot()
    else:
        validate(export=args.action == "export")
