"""Typed RP2 Phase 1 errors and status vocabularies.

This module defines names and domains only. It performs no file or data access,
does not import a solver or model, and does not turn an infrastructure state
into scientific evidence. ``InfrastructureStatus`` is reserved for the
metadata-only phase; ``FutureExecutionStatus`` is reserved for a later,
authorized candidate/solver/evaluation phase.
"""

from enum import Enum


class InfrastructureStatus(str, Enum):
    """States that belong to Phase 1 infrastructure work only."""

    PENDING_CONTRACT = "PENDING_CONTRACT"
    PHASE1_EXECUTION_DISABLED = "PHASE1_EXECUTION_DISABLED"


class FutureExecutionStatus(str, Enum):
    """Future scientific execution states; none is produced by Phase 1."""

    FEASIBLE_VERIFIED = "FEASIBLE_VERIFIED"
    INFEASIBLE_CERTIFIED = "INFEASIBLE_CERTIFIED"
    NO_FEASIBLE_CANDIDATE_FOUND = "NO_FEASIBLE_CANDIDATE_FOUND"
    SOLVER_NOT_CONVERGED = "SOLVER_NOT_CONVERGED"
    SERIALIZATION_CAP_OVERFLOW = "SERIALIZATION_CAP_OVERFLOW"
    REPRESENTATION_GATE_FAIL = "REPRESENTATION_GATE_FAIL"
    DETECTION_GATE_FAIL = "DETECTION_GATE_FAIL"
    DATA_CONTRACT_MISMATCH = "DATA_CONTRACT_MISMATCH"


class RP2Error(Exception):
    """Base class for typed RP2 errors."""

    code = "RP2_ERROR"


class ContractError(RP2Error):
    """A required RP2 contract declaration is absent or inconsistent."""

    code = "CONTRACT_ERROR"


class PermissionError(RP2Error):
    """An operation crosses a public/private or source-role boundary."""

    code = "PERMISSION_ERROR"


# Descriptive alias for callers that want to avoid the built-in exception name.
PermissionBoundaryError = PermissionError


class PhaseBoundaryViolation(RP2Error):
    """An operation is outside the currently authorized implementation phase."""

    code = "PHASE_BOUNDARY_VIOLATION"


class LockMismatchError(ContractError):
    """A supplied lock identity does not match the authoritative RP2 lock."""

    code = "LOCK_MISMATCH"


class DataContractMismatchError(ContractError):
    """Declared data-role metadata conflicts with the frozen contract."""

    code = "DATA_CONTRACT_MISMATCH"


__all__ = [
    "ContractError",
    "DataContractMismatchError",
    "FutureExecutionStatus",
    "InfrastructureStatus",
    "LockMismatchError",
    "PermissionBoundaryError",
    "PermissionError",
    "PhaseBoundaryViolation",
    "RP2Error",
]
