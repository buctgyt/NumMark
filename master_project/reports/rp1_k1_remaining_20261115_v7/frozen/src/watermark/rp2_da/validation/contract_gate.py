"""Metadata contract gate for the locked RP2 Phase 1 configuration."""

from __future__ import annotations

from typing import Any, Mapping

from ..io import DIMENSIONS, METHOD_ID, PROFILES, WORKFLOW_ID, LoadedConfig
from .report import GateResult, pass_gate, reject_gate


def validate_contract(config: LoadedConfig) -> GateResult:
    """Check identity, dimensions, precision and profile declarations only."""
    method: Mapping[str, Any] = config.method
    checks: list[str] = []
    if config.lock_id != "RP2_PreImplementation_Lock_v1.81":
        return reject_gate("contract", "Lock identity mismatch.", ("lock identity",))
    checks.append("lock identity")
    if method.get("method_id") != METHOD_ID:
        return reject_gate("contract", "Method identity mismatch.", tuple(checks + ["method identity"]))
    checks.append("method identity")
    if method.get("workflow_id") != WORKFLOW_ID:
        return reject_gate("contract", "Workflow identity mismatch.", tuple(checks + ["workflow identity"]))
    checks.append("workflow identity")
    if method.get("dimensions") != DIMENSIONS:
        return reject_gate("contract", "Locked dimensions mismatch.", tuple(checks + ["dimensions"]))
    checks.append("dimensions")
    if method.get("precision") != "float64":
        return reject_gate("contract", "RP2 precision must be float64.", tuple(checks + ["precision"]))
    checks.append("precision")
    if tuple(method.get("profiles", ())) != PROFILES:
        return reject_gate("contract", "Profile set or order mismatch.", tuple(checks + ["profile consistency"]))
    checks.append("profile consistency")
    return pass_gate("contract", "Lock, method, workflow, shape, precision and profiles are consistent.", tuple(checks), details={"dimensions": DIMENSIONS, "profiles": PROFILES})


__all__ = ["validate_contract"]
