"""Representation projection metadata skeleton; no projection calculation."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class ProjectionSkeleton(ContractMetadata):
    """Describe spatial/temporal protected subspaces by identity and shape."""

    projection_id: str
    spatial_basis_reference: str
    temporal_basis_reference: str
    input_shape_reference: str
    spatial_output_shape_reference: str
    temporal_output_shape_reference: str
    projection_signature: str
    projection_execution_enabled: bool
    basis_computation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.projection_execution_enabled or self.basis_computation_enabled:
            raise PhaseBoundaryViolation("Projection and basis computation are disabled in Phase 1.")
        if not self.projection_id or not self.spatial_basis_reference or not self.temporal_basis_reference or not self.projection_signature:
            raise ValueError("Projection metadata references and signature are required.")


__all__ = ["ProjectionSkeleton"]
