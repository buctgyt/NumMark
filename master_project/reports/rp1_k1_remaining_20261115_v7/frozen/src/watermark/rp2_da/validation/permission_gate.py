"""Phase and public/private permission gate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..io import LoadedConfig
from .report import GateResult, boundary_gate, pass_gate, reject_gate


_FORBIDDEN_KEYS = frozenset({"raw_key", "raw_key_bytes", "raw_key_material", "secret_key", "candidate_path", "result_path", "artifact_path", "output_path"})


def _keys(value: Any) -> tuple[str, ...]:
    if isinstance(value, Mapping):
        result: list[str] = []
        for key, child in value.items():
            result.append(str(key).lower())
            result.extend(_keys(child))
        return tuple(result)
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for child in value:
            result.extend(_keys(child))
        return tuple(result)
    return ()


def validate_permissions(config: LoadedConfig) -> GateResult:
    """Reject enabled execution, Test access and private-data leakage metadata."""
    checks = ("Test access denied", "candidate access denied", "solver execution denied", "private boundary")
    phase = config.phase1
    enabled = tuple(key for key, value in phase.items() if key.startswith("allow_") and value is True)
    if enabled:
        return boundary_gate("permission", "Phase 1 permission flag is enabled.", checks, details={"enabled": enabled})
    if config.phase1.get("allow_test_access") is not False or config.experiment_lock.get("test_access") != "forbidden":
        return boundary_gate("permission", "Test access is not forbidden in all declarations.", checks)
    if config.method.get("private_permission") != "forbidden":
        return reject_gate("permission", "Private construction metadata is not isolated.", checks)
    observed = _keys(config.effective)
    leaked = tuple(key for key in observed if key in _FORBIDDEN_KEYS)
    if leaked:
        return reject_gate("permission", "Forbidden secret or destination metadata is present.", checks, details={"keys": leaked})
    return pass_gate("permission", "All Phase 1 actions and Test access remain denied.", checks)


__all__ = ["validate_permissions"]
