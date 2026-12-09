"""Metadata-only RP2 CP-10 fixture tests.

These tests use only synthetic JSON metadata. They never resolve source
references, open OISST/Test files, load keys, import a solver/model, or create
scientific outputs. The test module is intentionally not executed by CP-10's
static checkpoint procedure.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from src.watermark.rp2_da.phase_guard import Action, LOCK_ID, LOCK_SHA256, PHASE1_STAGE, PhaseGuard
from src.watermark.rp2_da.validation import ValidationStatus, run_metadata_validation


ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "fixtures" / "rp2_da"
SCHEMA_PATH = ROOT / "schemas" / "rp2_da" / "ablation_manifest.schema.json"
PROFILES = (
    "V1_HISTORICAL_REFERENCE",
    "V2_ONLY",
    "TASK_OFF",
    "SENSOR_NULL",
    "FULL_RP2_DA",
)
FUTURE_STATUSES = {
    "FEASIBLE_VERIFIED",
    "INFEASIBLE_CERTIFIED",
    "NO_FEASIBLE_CANDIDATE_FOUND",
    "SOLVER_NOT_CONVERGED",
    "SERIALIZATION_CAP_OVERFLOW",
    "REPRESENTATION_GATE_FAIL",
    "DETECTION_GATE_FAIL",
    "DATA_CONTRACT_MISMATCH",
}
INFRASTRUCTURE_STATUSES = {"PENDING_CONTRACT", "PHASE1_EXECUTION_DISABLED"}
FORBIDDEN_KEYS = {
    "raw_key",
    "raw_key_material",
    "candidate_path",
    "result_path",
    "artifact_path",
    "output_path",
    "composite_preservation_score",
}


def _load(path: Path) -> dict[str, Any]:
    """Load a fixture file only; the path is always below the fixture root."""
    if FIXTURES not in path.parents:
        raise AssertionError("fixture path escaped fixtures/rp2_da")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError("fixture must be a metadata object")
    return value


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, dict):
        if any(str(key).lower() in FORBIDDEN_KEYS for key in value):
            return True
        return any(_contains_forbidden_key(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_forbidden_key(child) for child in value)
    return False


def _schema_accepts_manifest(value: dict[str, Any]) -> bool:
    """Small declarative check mirroring the locked ablation schema invariants."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    properties = set(schema["properties"])
    required = set(schema["required"])
    if set(value) - properties or required - set(value):
        return False
    if value.get("schema_id") != "rp2_da.ablation_manifest" or value.get("schema_version") != "1.0.0":
        return False
    if value.get("lock_id") != LOCK_ID or value.get("phase") != "phase1":
        return False
    lock = value.get("lock")
    if not isinstance(lock, dict) or lock.get("lock_id") != LOCK_ID or lock.get("lock_sha256") != LOCK_SHA256:
        return False
    if value.get("precision") != "float64" or value.get("test_access") != "forbidden":
        return False
    if value.get("ranking_allowed") is not False or value.get("regeneration_allowed") is not False:
        return False
    if value.get("shared_fields") != ["support", "key", "payload", "seed", "host_block", "budget", "evaluation_protocol"]:
        return False
    profile = value.get("profile")
    if profile not in PROFILES:
        return False
    if profile == "V1_HISTORICAL_REFERENCE":
        return value.get("task_enabled") is False and value.get("sensor_null") is False
    if profile in {"V2_ONLY", "TASK_OFF"}:
        return value.get("representation_enabled") is True and value.get("task_enabled") is False and value.get("sensor_null") is False and value.get("task_active_terms") == []
    if profile == "SENSOR_NULL":
        return (
            value.get("representation_enabled") is True
            and value.get("task_enabled") is True
            and value.get("sensor_null") is True
            and value.get("sensor_null_constraint") == "S^TΔ=0"
            and value.get("sensor_null_hard") is True
            and value.get("sensor_null_soft_penalty") is False
        )
    return (
        value.get("representation_enabled") is True
        and value.get("task_enabled") is True
        and value.get("sensor_null") is False
        and {"L_Y", "L_Q", "L_J"}.issubset(set(value.get("task_active_terms", [])))
    )


class TestRP2MetadataFixtures(unittest.TestCase):
    def test_valid_profiles(self) -> None:
        observed = []
        for profile in PROFILES:
            value = _load(FIXTURES / "metadata" / f"{profile.lower()}.json")
            self.assertTrue(_schema_accepts_manifest(value))
            observed.append(value["profile"])
        self.assertEqual(tuple(observed), PROFILES)

    def test_lock_validation(self) -> None:
        lock = _load(FIXTURES / "metadata" / "valid_lock_reference.json")
        self.assertEqual(lock["lock_id"], LOCK_ID)
        self.assertEqual(lock["lock_sha256"], LOCK_SHA256)
        wrong = _load(FIXTURES / "invalid_cases" / "wrong_lock.json")
        self.assertFalse(_schema_accepts_manifest(wrong))

    def test_schema_rejection_cases(self) -> None:
        rejected = (
            "wrong_dimensions.json",
            "float32_rp2.json",
            "task_off_active_objective.json",
            "sensor_null_missing_constraint.json",
            "raw_key_material.json",
            "test_access_enabled.json",
            "candidate_path.json",
            "result_path.json",
            "solver_execution_enabled.json",
            "composite_score.json",
        )
        for name in rejected:
            self.assertFalse(_schema_accepts_manifest(_load(FIXTURES / "invalid_cases" / name)), name)

    def test_permission_boundary(self) -> None:
        for name in ("raw_key_material.json", "test_access_enabled.json", "candidate_path.json", "result_path.json", "solver_execution_enabled.json", "composite_score.json"):
            value = _load(FIXTURES / "invalid_cases" / name)
            self.assertTrue(_contains_forbidden_key(value) or value.get("test_access") != "forbidden" or value.get("solver_execution") is True)
        for path in (FIXTURES / "metadata").glob("*.json"):
            self.assertFalse(_contains_forbidden_key(_load(path)), path.name)

    def test_public_private_separation(self) -> None:
        value = _load(FIXTURES / "metadata" / "valid_public_private.json")
        public = set(value["public_fields"])
        private = set(value["private_fields"])
        forbidden = set(value["forbidden_fields"])
        self.assertTrue(public.isdisjoint(private))
        self.assertTrue(public.isdisjoint(forbidden))
        self.assertTrue(private.isdisjoint(forbidden))
        self.assertFalse(value["raw_secret_exposed"])
        self.assertFalse(value["test_values_exposed"])
        self.assertEqual(value["test_access"], "forbidden")

    def test_phase_guard_behavior(self) -> None:
        guard = PhaseGuard(PHASE1_STAGE, LOCK_ID, LOCK_SHA256)
        allowed = guard.decide(Action.METADATA_REPORT, requested_permission=True, source_role="fixture_metadata")
        denied = guard.decide(Action.TEST_ACCESS, requested_permission=True, source_role="fixture_metadata")
        self.assertTrue(allowed.allowed)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.status, "PHASE1_EXECUTION_DISABLED")

    def test_namespace_isolation(self) -> None:
        rp2_namespace = ROOT / "src" / "watermark" / "rp2_da"
        for forbidden in ("results", "artifacts", "candidate", "candidates", "output", "outputs"):
            self.assertFalse((rp2_namespace / forbidden).exists())
            self.assertFalse((FIXTURES / forbidden).exists())
            self.assertFalse((ROOT / "tests" / "rp2_da" / forbidden).exists())

    def test_metadata_validation_summary_is_blocked_without_science(self) -> None:
        summary = run_metadata_validation()
        self.assertEqual(summary.status, ValidationStatus.PASS)
        self.assertTrue(summary.metadata_only)
        self.assertTrue(summary.execution_blocked)
        self.assertFalse(summary.scientific_metrics_evaluated)
        self.assertFalse(summary.composite_score_present)

    def test_failure_state_transitions(self) -> None:
        value = _load(FIXTURES / "status_transitions" / "valid_status_transitions.json")
        self.assertTrue(set(value["statuses"]).issubset(INFRASTRUCTURE_STATUSES))
        self.assertTrue(set(value["future_statuses"]).issubset(FUTURE_STATUSES))
        self.assertFalse(value["scientific_execution_started"])
        self.assertFalse(value["denominator_eligible"])
        unknown = _load(FIXTURES / "invalid_cases" / "unknown_status.json")
        self.assertFalse(set(unknown["statuses"]).issubset(INFRASTRUCTURE_STATUSES | FUTURE_STATUSES))


if __name__ == "__main__":
    unittest.main()
