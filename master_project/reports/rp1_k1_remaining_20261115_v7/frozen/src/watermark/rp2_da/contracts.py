"""Immutable, metadata-only RP2 Phase 1 contract types.

The types in this module describe identity, scope, permissions, shapes and
declared execution boundaries. They never contain SST arrays, basis matrices,
keys, model weights or solver objects. They never perform POD/SVD/CPQR, loss,
JVP, projection, detection or solver work.

Every concrete contract inherits ``ContractMetadata`` and therefore carries a
v1.81 ``LockReference``, an explicit precision and separate public/private
permission modes. ``LockReference`` is the root identity object itself.
"""

from dataclasses import dataclass
from enum import Enum

from .errors import (
    ContractError,
    DataContractMismatchError,
    FutureExecutionStatus,
    InfrastructureStatus,
    LockMismatchError,
    PhaseBoundaryViolation,
)
from .phase_guard import (
    ALLOWED_ACTIONS,
    FORBIDDEN_ACTIONS,
    LOCK_ID,
    LOCK_SHA256,
    PHASE1_STAGE,
    Action,
)


class Precision(str, Enum):
    """Declared representation precision; no conversion is performed."""

    FLOAT32 = "float32"
    FLOAT64 = "float64"
    OPAQUE = "opaque"
    NOT_APPLICABLE = "not_applicable"


class PermissionMode(str, Enum):
    """Access mode for a public or private metadata boundary."""

    ALLOWED = "allowed"
    METADATA_ONLY = "metadata_only"
    FORBIDDEN = "forbidden"


class ProfileID(str, Enum):
    """The five locked comparison/construction profiles."""

    V1_HISTORICAL_REFERENCE = "V1_HISTORICAL_REFERENCE"
    V2_ONLY = "V2_ONLY"
    TASK_OFF = "TASK_OFF"
    SENSOR_NULL = "SENSOR_NULL"
    FULL_RP2_DA = "FULL_RP2_DA"


SUPPORTED_PROFILES = (
    ProfileID.V1_HISTORICAL_REFERENCE,
    ProfileID.V2_ONLY,
    ProfileID.TASK_OFF,
    ProfileID.SENSOR_NULL,
    ProfileID.FULL_RP2_DA,
)


@dataclass(frozen=True, slots=True)
class LockReference:
    """The authoritative v1.81 lock identity carried by every contract."""

    lock_id: str
    lock_sha256: str
    authority: str
    phase: str

    def __post_init__(self) -> None:
        if self.lock_id != LOCK_ID or self.lock_sha256 != LOCK_SHA256:
            raise LockMismatchError("Contract lock identity does not match v1.81.")
        if self.phase != PHASE1_STAGE:
            raise ContractError("Phase 1 contracts require phase='phase1'.")
        if not isinstance(self.authority, str) or not self.authority.strip():
            raise ContractError("Lock authority is required.")


@dataclass(frozen=True, slots=True)
class ContractMetadata:
    """Common immutable metadata carried by every non-root contract."""

    lock: LockReference
    precision: Precision
    public_permission: PermissionMode
    private_permission: PermissionMode

    def __post_init__(self) -> None:
        if not isinstance(self.lock, LockReference):
            raise LockMismatchError("A LockReference is required.")
        if not isinstance(self.precision, Precision):
            raise ContractError("Precision must be an explicit Precision value.")
        if not isinstance(self.public_permission, PermissionMode):
            raise ContractError("Public permission must be explicit.")
        if not isinstance(self.private_permission, PermissionMode):
            raise ContractError("Private permission must be explicit.")


@dataclass(frozen=True, slots=True)
class WorkflowSpec(ContractMetadata):
    workflow_id: str
    method_id: str
    scientific_scope: str
    primary_endpoint: str
    source_roles: tuple[str, ...]
    normalization_id: str
    test_access: PermissionMode


@dataclass(frozen=True, slots=True)
class SourceRoleSpec(ContractMetadata):
    role: str
    path_reference: str
    content_hash_reference: str
    decode_policy: str
    source_permission: PermissionMode
    test_access: PermissionMode
    open_forbidden: bool


@dataclass(frozen=True, slots=True)
class SupportSpec(ContractMetadata):
    workflow_id: str
    method_id: str
    grid_shape: tuple[int, int]
    latitude_order: str
    longitude_order: str
    flattening: str
    ocean_cells: int
    land_cells: int
    snapshot_count: int
    pair_count: int
    logical_dimension: int
    ocean_index_hash: str
    land_mask_hash: str
    source_split: str
    source_roles: tuple[str, ...]
    host_block_ids: tuple[str, ...]
    pair_schedule_id: str
    pair_orientation: str
    gap_rows: tuple[int, ...]
    j_shape: tuple[int, int]
    fit_scope: str
    embed_scope: str
    evaluation_scope: str
    decode_policy: str


@dataclass(frozen=True, slots=True)
class PayloadSpec(ContractMetadata):
    payload_id: str
    dataset_id_hex: str
    width_bits: int
    crc_name: str
    repetition: int
    coded_bits: int
    bit_order: str
    detector_semantics: str
    public_frame_id: str
    private_key_required: bool


@dataclass(frozen=True, slots=True)
class OpaqueKeyHandleSpec(ContractMetadata):
    handle_id: str
    key_role: str
    derivation_label: str
    digest_scope: str
    handle_kind: str
    raw_material_exposed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.raw_material_exposed:
            raise ContractError("Raw key material is forbidden in metadata contracts.")


@dataclass(frozen=True, slots=True)
class V1AdapterSpec(ContractMetadata):
    native_schedule_id: str
    native_dtype: str
    native_serialization_id: str
    payload_profile_id: str
    detector_profile_id: str
    comparison_mode: str
    historical_artifact_reference: str
    regeneration_allowed: bool
    mutation_allowed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.regeneration_allowed or self.mutation_allowed:
            raise PhaseBoundaryViolation("V1 historical behavior is read-only in Phase 1.")


@dataclass(frozen=True, slots=True)
class V2AdapterSpec(ContractMetadata):
    basis_id: str
    projection_id: str
    representation_evaluator_id: str
    scalar_profile_id: str
    basis_rank: int
    observation_rank: int
    execution_enabled: bool
    mutation_allowed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.execution_enabled or self.mutation_allowed:
            raise PhaseBoundaryViolation("V2 execution and mutation are disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class DictionarySpec(ContractMetadata):
    dictionary_id: str
    dimension: int
    ordering_id: str
    direction_family_ids: tuple[str, ...]
    inactive_policy: str
    zero_projection_tolerance_reference: str
    active_rank_diagnostic_id: str
    operator_shape: tuple[int, int, int]
    coefficient_precision: Precision
    accumulation_order: str
    operator_execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.operator_execution_enabled:
            raise PhaseBoundaryViolation("Dictionary operators are disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class RepresentationSpec(ContractMetadata):
    spatial_basis_id: str
    temporal_basis_id: str
    protected_subspace_ids: tuple[str, ...]
    hard_constraint_ids: tuple[str, ...]
    gate_ids: tuple[str, ...]
    dominant_order_cutoff_reference: str
    dominant_order_margin_reference: str
    cpqr_rank_reference: str
    evaluator_ids: tuple[str, ...]
    certificate_type: str
    evaluation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.evaluation_enabled:
            raise PhaseBoundaryViolation("Representation evaluation is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class TeacherSpec(ContractMetadata):
    teacher_ids: tuple[str, ...]
    seed_ids: tuple[int, ...]
    fit_scope: str
    architecture_id: str
    normalization_id: str
    model_identity_references: tuple[str, ...]
    fixed_before_construction: bool
    retraining_allowed: bool
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.retraining_allowed:
            raise PhaseBoundaryViolation("Teacher retraining is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class TaskObjectiveSpec(ContractMetadata):
    objective_ids: tuple[str, ...]
    active_terms: tuple[str, ...]
    weights: tuple[tuple[str, str], ...]
    denominator_ids: tuple[str, ...]
    teacher_reference_ids: tuple[str, ...]
    fixed_teacher_required: bool
    task_hard_constraint: bool
    energy_regularization_id: str
    evaluation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.task_hard_constraint:
            raise ContractError("Task objective cannot be a hard feasibility constraint.")
        if self.evaluation_enabled:
            raise PhaseBoundaryViolation("Task evaluation is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class DownstreamLinearSpec(ContractMetadata):
    observation_operator_id: str
    reconstruction_operator_id: str
    pseudoinverse_operator_id: str
    latent_operator_id: str
    observation_shape: tuple[int, int]
    reconstruction_shape: tuple[int, int]
    pseudoinverse_shape: tuple[int, int]
    latent_shape: tuple[int, int]
    normalization_id: str
    execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.execution_enabled:
            raise PhaseBoundaryViolation("Downstream operators are disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class TeacherJacobianSpec(ContractMetadata):
    teacher_reference_ids: tuple[str, ...]
    jvp_semantics_id: str
    jt_v_semantics_id: str
    fixed_teacher_required: bool
    jvp_execution_enabled: bool
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.jvp_execution_enabled:
            raise PhaseBoundaryViolation("JVP/J^T v execution is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class SolverSpec(ContractMetadata):
    backend_name: str
    backend_version: str
    build_identity: str
    deterministic_settings: tuple[tuple[str, str], ...]
    resource_limit_references: tuple[str, ...]
    residual_tolerance_reference: str
    certificate_type: str
    execution_enabled: bool
    fallback_allowed: bool
    import_forbidden: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.execution_enabled or self.fallback_allowed or not self.import_forbidden:
            raise PhaseBoundaryViolation("Solver execution/import/fallback is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class SolverProblemSpec(ContractMetadata):
    problem_id: str
    method_id: str
    variable_dimension: int
    block_ids: tuple[str, ...]
    hard_constraint_ids: tuple[str, ...]
    soft_objective_ids: tuple[str, ...]
    dictionary_id: str
    task_objective_id: str
    numerical_assembly_enabled: bool
    execution_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.numerical_assembly_enabled or self.execution_enabled:
            raise PhaseBoundaryViolation("Solver problem assembly/execution is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class BackendAdapterSpec(ContractMetadata):
    backend_name: str
    backend_version: str
    build_identity: str
    capability_record_id: str
    import_allowed: bool
    execution_allowed: bool
    fallback_allowed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.import_allowed or self.execution_allowed or self.fallback_allowed:
            raise PhaseBoundaryViolation("Backend import/execution/fallback is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class ResidualSpec(ContractMetadata):
    residual_id: str
    residual_names: tuple[str, ...]
    norm_names: tuple[str, ...]
    certificate_fields: tuple[str, ...]
    null_semantics: str
    post_serialization_gate_id: str
    evaluation_enabled: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.evaluation_enabled:
            raise PhaseBoundaryViolation("Residual evaluation is disabled in Phase 1.")


@dataclass(frozen=True, slots=True)
class AblationProfileSpec(ContractMetadata):
    profile: ProfileID
    purpose: str
    parent_profile: ProfileID | None
    representation_enabled: bool
    task_enabled: bool
    sensor_null: bool
    shared_fields: tuple[str, ...]
    exception_fields: tuple[str, ...]
    ranking_allowed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not isinstance(self.profile, ProfileID):
            raise ContractError("A locked RP2 profile is required.")
        if self.ranking_allowed:
            raise ContractError("Profile ranking is not part of the RP2 contract.")


@dataclass(frozen=True, slots=True)
class EvaluationSpec(ContractMetadata):
    workflow_id: str
    endpoint_id: str
    primary_metric_id: str
    metric_ids: tuple[str, ...]
    denominator_ids: tuple[str, ...]
    failure_status_ids: tuple[str, ...]
    test_access: PermissionMode
    composite_score_allowed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.composite_score_allowed:
            raise ContractError("Composite preservation scores are forbidden.")


@dataclass(frozen=True, slots=True)
class FailureRecord(ContractMetadata):
    status: InfrastructureStatus | FutureExecutionStatus
    reason: str
    stage: str
    attempt_id: str
    residual_reference: str
    certificate_reference: str
    denominator_eligible: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not isinstance(self.status, (InfrastructureStatus, FutureExecutionStatus)):
            raise ContractError("FailureRecord status must use a declared status enum.")
        if isinstance(self.status, InfrastructureStatus) and self.denominator_eligible:
            raise DataContractMismatchError(
                "Infrastructure states cannot enter scientific denominators."
            )


@dataclass(frozen=True, slots=True)
class PhasePermit(ContractMetadata):
    stage: str
    allowed_actions: tuple[Action, ...]
    forbidden_actions: tuple[Action, ...]
    test_access: PermissionMode
    candidate_generation: bool
    solver_execution: bool
    numerical_computation: bool
    result_creation: bool
    v1_v2_mutation: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.stage != PHASE1_STAGE:
            raise ContractError("PhasePermit must describe phase1.")
        if any(action not in ALLOWED_ACTIONS for action in self.allowed_actions):
            raise PhaseBoundaryViolation("Phase 1 permits metadata actions only.")
        if any(action not in FORBIDDEN_ACTIONS for action in self.forbidden_actions):
            raise ContractError("Phase 1 forbidden actions must use the closed action set.")
        if set(self.allowed_actions).intersection(self.forbidden_actions):
            raise ContractError("An action cannot be both allowed and forbidden.")
        if (
            self.candidate_generation
            or self.solver_execution
            or self.numerical_computation
            or self.result_creation
            or self.v1_v2_mutation
            or self.test_access is not PermissionMode.FORBIDDEN
        ):
            raise PhaseBoundaryViolation("Phase 1 execution and Test access are disabled.")


__all__ = [
    "AblationProfileSpec",
    "BackendAdapterSpec",
    "ContractMetadata",
    "DataContractMismatchError",
    "DictionarySpec",
    "DownstreamLinearSpec",
    "EvaluationSpec",
    "FailureRecord",
    "FutureExecutionStatus",
    "InfrastructureStatus",
    "LockReference",
    "OpaqueKeyHandleSpec",
    "PayloadSpec",
    "PermissionMode",
    "PhasePermit",
    "Precision",
    "ProfileID",
    "RepresentationSpec",
    "ResidualSpec",
    "SolverProblemSpec",
    "SolverSpec",
    "SourceRoleSpec",
    "SUPPORTED_PROFILES",
    "SupportSpec",
    "TaskObjectiveSpec",
    "TeacherJacobianSpec",
    "TeacherSpec",
    "V1AdapterSpec",
    "V2AdapterSpec",
    "WorkflowSpec",
]
