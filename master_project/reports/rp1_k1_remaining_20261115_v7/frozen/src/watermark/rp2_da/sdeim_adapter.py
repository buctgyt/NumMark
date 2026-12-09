"""S-DEIM and task-objective metadata skeletons; no model execution."""

from dataclasses import dataclass

from .contracts import ContractMetadata, PermissionMode
from .errors import PhaseBoundaryViolation


@dataclass(frozen=True, slots=True)
class JVPInterfaceDescription(ContractMetadata):
    """Describe JVP/J^T v signatures without differentiation."""

    interface_id: str
    input_shape_reference: str
    output_shape_reference: str
    jvp_semantics_reference: str
    jt_v_semantics_reference: str
    execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.execution_enabled:
            raise PhaseBoundaryViolation("JVP/J^T v execution is disabled in Phase 1.")
        if not self.interface_id or not self.jvp_semantics_reference or not self.jt_v_semantics_reference:
            raise ValueError("JVP interface metadata references are required.")


@dataclass(frozen=True, slots=True)
class TaskObjectiveSkeleton(ContractMetadata):
    """Declare L_Y, L_Q, L_J and L_E without evaluating any loss."""

    objective_id: str
    objective_terms: tuple[str, ...]
    weight_reference: str
    teacher_reference: str
    hard_constraint: bool
    loss_evaluation_enabled: bool
    jvp_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.objective_terms != ("L_Y", "L_Q", "L_J", "L_E"):
            raise ValueError("RP2 task objective terms must be L_Y, L_Q, L_J and L_E.")
        if self.hard_constraint or self.loss_evaluation_enabled or self.jvp_enabled:
            raise PhaseBoundaryViolation("Task loss and JVP execution are disabled in Phase 1.")
        if not self.objective_id or not self.weight_reference or not self.teacher_reference:
            raise ValueError("Task objective metadata references are required.")


@dataclass(frozen=True, slots=True)
class SDEIMAdapterSkeleton(ContractMetadata):
    """Describe the locked workflow, teacher and normalization boundaries."""

    adapter_id: str
    workflow_id: str
    teacher_metadata_reference: str
    normalization_metadata_reference: str
    jvp_interface_reference: str
    observation_metadata_reference: str
    model_training_enabled: bool
    model_loading_enabled: bool
    prediction_enabled: bool
    data_access_enabled: bool
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.model_training_enabled or self.model_loading_enabled or self.prediction_enabled or self.data_access_enabled:
            raise PhaseBoundaryViolation("S-DEIM model/data execution is disabled in Phase 1.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("S-DEIM Test access is forbidden in Phase 1.")
        if not self.adapter_id or not self.workflow_id or not self.teacher_metadata_reference or not self.normalization_metadata_reference or not self.jvp_interface_reference:
            raise ValueError("S-DEIM adapter metadata references are required.")


__all__ = ["JVPInterfaceDescription", "SDEIMAdapterSkeleton", "TaskObjectiveSkeleton"]
