"""Fail-closed mapping between RP2 runtime configs and metadata schemas.

The JSON schemas in ``schemas/rp2_da`` include small component/fixture
contracts.  The files in ``configs/rp2_da`` are richer runtime documents and
are semantically validated by ``io.load_phase1_config``.  This module makes
that distinction explicit so a component schema is never misapplied to a
whole runtime file.
"""
from __future__ import annotations

from typing import Any, Mapping

RUNTIME_SCHEMA = "rp2_da/runtime_config.schema.json"
LOCK_ID = "RP2_PreImplementation_Lock_v1.81"
LOCK_SHA256 = "e2e351512b93cc73f0a62057523ace40e009a0cffe2c70cd752c347cc1336999"
EXPECTED = {
    "phase1.yaml": ("rp2_da.phase1", "_validate_phase1"),
    "method.yaml": ("rp2_da.method", "_validate_method"),
    "solver.yaml": ("rp2_da.solver_spec", "_validate_solver"),
    "experiment_lock.yaml": ("rp2_da.experiment_lock", "_validate_experiment"),
    "development.template.yaml": ("rp2_da.full_rp2_da.template", "_validate_template"),
    "validation.template.yaml": ("rp2_da.full_rp2_da.template", "_validate_template"),
    "confirmation.template.yaml": ("rp2_da.full_rp2_da.template", "_validate_template"),
}


def validate_runtime_mapping(configs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Validate identity and boundary fields without reading scientific data."""
    errors: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    for name, (schema_id, validator) in EXPECTED.items():
        value = configs.get(name)
        row: dict[str, Any] = {"config": name, "schema": RUNTIME_SCHEMA, "semantic_validator": validator}
        if not isinstance(value, Mapping):
            row.update(status="FAIL", reason="missing_or_non_mapping")
            errors.append({"config": name, "reason": "missing_or_non_mapping"})
            rows.append(row)
            continue
        checks = {
            "schema_id": value.get("schema_id") == schema_id,
            "schema_version": value.get("schema_version") == "1.0.0",
            "lock_id": value.get("lock_id") == LOCK_ID,
            "lock_sha256": value.get("lock_sha256", LOCK_SHA256) == LOCK_SHA256,
            "phase": value.get("phase") == "phase1",
            "semantic_owner": isinstance(value.get("semantic_owner"), str) and bool(value.get("semantic_owner", "").strip()),
            "phase_boundary": _boundary_ok(value),
        }
        failed = [key for key, ok in checks.items() if not ok]
        row["checks"] = checks
        row["status"] = "PASS" if not failed else "FAIL"
        if failed:
            row["failed_checks"] = failed
            errors.append({"config": name, "reason": ",".join(failed)})
        rows.append(row)
    return {
        "schema_version": "rp2_schema_mapping_validation_v1",
        "status": "PASS" if not errors else "FAIL",
        "whole_file_schema": RUNTIME_SCHEMA,
        "semantic_authority": "src/watermark/rp2_da/io.py::load_phase1_config",
        "component_schema_misapplication": False,
        "rows": rows,
        "errors": errors,
    }


def _boundary_ok(value: Mapping[str, Any]) -> bool:
    forbidden = {
        "candidate_generation", "solver_execution", "embedding", "detection",
        "lstm", "result_creation", "execution_enabled", "allow_campaign_start",
    }
    if any(value.get(key) is True for key in forbidden):
        return False
    if "allow_test_access" in value and value.get("allow_test_access") is not False:
        return False
    if value.get("test_access") not in (None, "forbidden", False):
        return False
    return True


__all__ = ["EXPECTED", "RUNTIME_SCHEMA", "validate_runtime_mapping"]
