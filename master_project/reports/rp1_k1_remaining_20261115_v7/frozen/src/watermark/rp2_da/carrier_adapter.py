"""V1-compatible carrier identity metadata; no carrier generation."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class CarrierAdapterSkeleton(ContractMetadata):
    """Describe keyed carrier semantics without reading a key or field."""

    adapter_id: str
    primitive_identity: str
    key_handle_reference: str
    block_id_semantics: str
    pair_id_semantics: str
    bit_id_semantics: str
    key_read_allowed: bool
    field_generation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.key_read_allowed or self.field_generation_enabled:
            raise PhaseBoundaryViolation("Carrier key access and field generation are disabled in Phase 1.")
        if not self.adapter_id or not self.primitive_identity or not self.key_handle_reference:
            raise ValueError("Carrier identity metadata references are required.")


__all__ = ["CarrierAdapterSkeleton"]
