"""Metadata-only validation gates for RP2 Phase 1."""

from .contract_gate import validate_contract
from .detection_gate import validate_detection_metadata
from .downstream_prep import validate_downstream_metadata
from .permission_gate import validate_permissions
from .representation_gate import validate_representation_metadata
from .report import GateResult, ValidationStatus, ValidationSummary, run_metadata_validation
from .serialization_gate import validate_serialization_metadata

__all__ = [
    "GateResult",
    "ValidationStatus",
    "ValidationSummary",
    "validate_contract",
    "validate_detection_metadata",
    "validate_downstream_metadata",
    "validate_permissions",
    "validate_representation_metadata",
    "validate_serialization_metadata",
    "run_metadata_validation",
]
