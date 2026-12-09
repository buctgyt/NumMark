"""480-dimensional dictionary operator skeleton; no directions or fields."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class DictionarySkeleton(ContractMetadata):
    """Describe logical ordering and apply/adjoint signatures only."""

    dictionary_id: str
    logical_dimension: int
    ordering_metadata_reference: str
    inactive_policy: str
    active_rank_diagnostic_reference: str
    apply_signature: str
    adjoint_signature: str
    direction_generation_enabled: bool
    field_materialization_enabled: bool
    operator_execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.logical_dimension != 480:
            raise ValueError("RP2 dictionary logical dimension must be 480.")
        if self.direction_generation_enabled or self.field_materialization_enabled or self.operator_execution_enabled:
            raise PhaseBoundaryViolation("Dictionary directions, fields and operators are disabled in Phase 1.")
        if not self.dictionary_id or not self.ordering_metadata_reference or not self.inactive_policy or not self.apply_signature or not self.adjoint_signature:
            raise ValueError("Dictionary metadata and operator signatures are required.")


__all__ = ["DictionarySkeleton"]
