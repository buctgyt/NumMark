"""V1 historical-reference adapter skeleton; native behavior is read-only."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class BlindDetectorPermissionBoundary(ContractMetadata):
    """Public/private detector inputs without detector execution."""

    boundary_id: str
    public_input_references: tuple[str, ...]
    private_input_references: tuple[str, ...]
    forbidden_input_names: tuple[str, ...]
    candidate_read_enabled: bool
    execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.candidate_read_enabled or self.execution_enabled:
            raise PhaseBoundaryViolation("V1 blind detector execution is disabled in Phase 1.")
        if set(self.public_input_references).intersection(self.private_input_references):
            raise ValueError("V1 public and private detector references must be disjoint.")
        if not self.boundary_id:
            raise ValueError("V1 detector boundary identity is required.")


@dataclass(frozen=True, slots=True)
class V1AdapterSkeleton(ContractMetadata):
    """Preserve native V1 schedule, dtype, serialization and artifacts."""

    adapter_id: str
    payload_metadata_reference: str
    carrier_identity_reference: str
    blind_detector_boundary_reference: str
    native_schedule_reference: str
    native_dtype: str
    native_serialization_reference: str
    comparison_mode: str
    historical_artifact_reference: str
    regenerate_artifact: bool
    embedding_enabled: bool
    mutation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.regenerate_artifact or self.embedding_enabled or self.mutation_enabled:
            raise PhaseBoundaryViolation("V1 artifacts and native behavior are read-only in Phase 1.")
        if not self.adapter_id or not self.payload_metadata_reference or not self.carrier_identity_reference or not self.blind_detector_boundary_reference:
            raise ValueError("V1 adapter metadata references are required.")


__all__ = ["BlindDetectorPermissionBoundary", "V1AdapterSkeleton"]
