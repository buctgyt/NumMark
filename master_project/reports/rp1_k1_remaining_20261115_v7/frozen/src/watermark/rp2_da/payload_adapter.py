"""V1-compatible payload adapter metadata; no payload execution."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class PayloadAdapterSkeleton(ContractMetadata):
    """Describe the frozen payload frame and blind-recovery boundary."""

    adapter_id: str
    payload_spec_reference: str
    public_frame_reference: str
    detector_semantics_id: str
    blind_recovery_allowed: bool
    embedding_enabled: bool
    decode_execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.embedding_enabled or self.decode_execution_enabled:
            raise PhaseBoundaryViolation("Payload embedding/decoding is disabled in Phase 1.")
        if not self.adapter_id or not self.payload_spec_reference or not self.public_frame_reference or not self.detector_semantics_id:
            raise ValueError("Payload adapter metadata references are required.")


__all__ = ["PayloadAdapterSkeleton"]
