"""Representation evaluator metadata skeleton; no metric evaluation."""

from dataclasses import dataclass

from .contracts import ContractMetadata
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class RepresentationEvaluatorSkeleton(ContractMetadata):
    """Declare Dproj/Dsv/Dspec and dominant-order evaluator identities."""

    evaluator_id: str
    metric_ids: tuple[str, ...]
    gate_ids: tuple[str, ...]
    certificate_type: str
    dominant_order_reference: str
    serialization_comparison_reference: str
    evaluation_enabled: bool
    candidate_mutation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.metric_ids != ("Dproj", "Dsv", "Dspec"):
            raise ValueError("Representation metrics must be Dproj, Dsv and Dspec.")
        if self.evaluation_enabled or self.candidate_mutation_enabled:
            raise PhaseBoundaryViolation("Representation evaluation/mutation is disabled in Phase 1.")
        if not self.evaluator_id or not self.certificate_type or not self.dominant_order_reference:
            raise ValueError("Representation evaluator metadata references are required.")


__all__ = ["RepresentationEvaluatorSkeleton"]
