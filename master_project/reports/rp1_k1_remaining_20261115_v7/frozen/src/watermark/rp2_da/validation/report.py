"""In-memory Phase 1 validation report types.

A report describes metadata checks only. It never stores source values,
scientific metrics, candidates, serialized fields, solver residuals or model
outputs, and it has no file-writing method.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from ..errors import ContractError, PhaseBoundaryViolation


class ValidationStatus(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"
    BLOCKED = "BLOCKED"
    PHASE_BOUNDARY_VIOLATION = "PHASE_BOUNDARY_VIOLATION"


@dataclass(frozen=True, slots=True)
class GateResult:
    gate_id: str
    status: ValidationStatus
    message: str
    checks: tuple[str, ...]
    execution_blocked: bool
    scientific_evaluation_performed: bool
    details: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.scientific_evaluation_performed:
            raise PhaseBoundaryViolation("Phase 1 reports cannot claim scientific evaluation.")
        if not self.gate_id or not self.message:
            raise ContractError("A validation gate requires an identity and message.")


@dataclass(frozen=True, slots=True)
class ValidationSummary:
    lock_id: str
    lock_sha256: str
    status: ValidationStatus
    gates: tuple[GateResult, ...]
    metadata_only: bool
    execution_blocked: bool
    scientific_metrics_evaluated: bool
    composite_score_present: bool
    provenance_reference: str

    def __post_init__(self) -> None:
        if not self.metadata_only or not self.execution_blocked:
            raise PhaseBoundaryViolation("Phase 1 validation must remain metadata-only and blocked.")
        if self.scientific_metrics_evaluated or self.composite_score_present:
            raise PhaseBoundaryViolation("Scientific metrics and composite scores are forbidden in Phase 1.")
        if not self.lock_id or not self.lock_sha256 or not self.provenance_reference:
            raise ContractError("Validation summary requires lock and provenance references.")


def pass_gate(gate_id: str, message: str, checks: tuple[str, ...], *, details: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(
        gate_id=gate_id,
        status=ValidationStatus.PASS,
        message=message,
        checks=checks,
        execution_blocked=True,
        scientific_evaluation_performed=False,
        details={} if details is None else details,
    )


def reject_gate(gate_id: str, message: str, checks: tuple[str, ...], *, details: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(
        gate_id=gate_id,
        status=ValidationStatus.REJECT,
        message=message,
        checks=checks,
        execution_blocked=True,
        scientific_evaluation_performed=False,
        details={} if details is None else details,
    )


def blocked_gate(gate_id: str, message: str, checks: tuple[str, ...], *, details: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(
        gate_id=gate_id,
        status=ValidationStatus.BLOCKED,
        message=message,
        checks=checks,
        execution_blocked=True,
        scientific_evaluation_performed=False,
        details={} if details is None else details,
    )


def boundary_gate(gate_id: str, message: str, checks: tuple[str, ...], *, details: Mapping[str, Any] | None = None) -> GateResult:
    return GateResult(
        gate_id=gate_id,
        status=ValidationStatus.PHASE_BOUNDARY_VIOLATION,
        message=message,
        checks=checks,
        execution_blocked=True,
        scientific_evaluation_performed=False,
        details={} if details is None else details,
    )


__all__ = [
    "GateResult",
    "ValidationStatus",
    "ValidationSummary",
    "blocked_gate",
    "boundary_gate",
    "pass_gate",
    "reject_gate",
]


def run_metadata_validation(config: Any | None = None) -> ValidationSummary:
    """Run the ordered metadata gates and return an in-memory summary.

    If no config is supplied, only the allow-listed RP2 declarations are loaded
    by ``load_phase1_config``. Every gate remains metadata-only and marks future
    scientific execution as blocked.
    """
    from ..io import LOCK_ID, LOCK_SHA256, load_phase1_config
    from .contract_gate import validate_contract
    from .detection_gate import validate_detection_metadata
    from .downstream_prep import validate_downstream_metadata
    from .permission_gate import validate_permissions
    from .representation_gate import validate_representation_metadata
    from .serialization_gate import validate_serialization_metadata

    try:
        loaded = load_phase1_config() if config is None else config
        gates = (
            validate_contract(loaded),
            validate_permissions(loaded),
            validate_detection_metadata(loaded),
            validate_representation_metadata(loaded),
            validate_serialization_metadata(loaded),
            validate_downstream_metadata(loaded),
        )
        lock_id = loaded.lock_id
        lock_sha256 = loaded.lock_sha256
    except PhaseBoundaryViolation as exc:
        gates = (boundary_gate("pipeline", str(exc), ("phase boundary",)),)
        lock_id = LOCK_ID
        lock_sha256 = LOCK_SHA256
    except ContractError as exc:
        gates = (reject_gate("pipeline", str(exc), ("contract load",)),)
        lock_id = LOCK_ID
        lock_sha256 = LOCK_SHA256

    statuses = tuple(gate.status for gate in gates)
    if ValidationStatus.PHASE_BOUNDARY_VIOLATION in statuses:
        overall = ValidationStatus.PHASE_BOUNDARY_VIOLATION
    elif ValidationStatus.REJECT in statuses:
        overall = ValidationStatus.REJECT
    elif ValidationStatus.BLOCKED in statuses:
        overall = ValidationStatus.BLOCKED
    else:
        overall = ValidationStatus.PASS
    return ValidationSummary(
        lock_id=lock_id,
        lock_sha256=lock_sha256,
        status=overall,
        gates=gates,
        metadata_only=True,
        execution_blocked=True,
        scientific_metrics_evaluated=False,
        composite_score_present=False,
        provenance_reference="rp2_da.phase1.validation.in_memory",
    )


__all__.append("run_metadata_validation")
