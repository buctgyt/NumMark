"""V2 representation-preserving adapter skeleton; no basis computation."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class V2AdapterSkeleton(ContractMetadata):
    """Reference V2 basis, representation profile and evaluator identity."""

    adapter_id: str
    basis_identity_reference: str
    representation_metadata_reference: str
    evaluator_identity_reference: str
    spatial_basis_rank: int
    temporal_basis_rank: int
    pod_execution_enabled: bool
    projection_execution_enabled: bool
    v2_mutation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.pod_execution_enabled or self.projection_execution_enabled or self.v2_mutation_enabled:
            raise PhaseBoundaryViolation("V2 POD/projection/mutation are disabled in Phase 1.")
        if not self.adapter_id or not self.basis_identity_reference or not self.representation_metadata_reference or not self.evaluator_identity_reference:
            raise ValueError("V2 adapter metadata references are required.")


__all__ = ["V2AdapterSkeleton"]
