"""Canonical TASK_OFF runner entry for CP-P2-RUNNER-01/02.

This entry currently initializes metadata only.  It loads the locked runtime
identity, calls the Phase 2 guard, describes the deterministic CUDA and device
binding interfaces, and creates an in-memory ``FEASIBILITY_ATTEMPT`` record.
It deliberately does not import PyTorch, NumPy, SciPy, Clarabel or any solver;
it does not open OISST/mask/key/teacher sources and does not build a candidate.

CP-P2-RUNNER-01 initializes metadata only.  CP-P2-RUNNER-02 may call the
explicit preparation entry after that initialization; it prepares only full
Original Train support, basis, normalization and fixed teachers.  Dictionary,
solver, candidate, embedding, detection and evaluation remain unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping

from src.watermark.rp2_da.phase2_guard import (
    CANONICAL_CELL_ID,
    CANONICAL_KEY_ID,
    CANONICAL_PAIR_COUNT,
    CANONICAL_PREPARATION_ROLE,
    CANONICAL_PROFILE,
    CANONICAL_SEED,
    CANONICAL_SNAPSHOT_COUNT,
    CANONICAL_WORKFLOW_ID,
    CudaDeterministicPolicy,
    RUNTIME_RECORD_ID,
    RUNTIME_RECORD_SHA256,
    Phase2Decision,
    Phase2Guard,
    RuntimeEnvironmentIdentity,
)
from src.watermark.rp2_da.errors import ContractError, PhaseBoundaryViolation


RUNNER_ID = "RP2_P2_CANONICAL_TASKOFF_RUNNER_v1.0"
RUNNER_CHECKPOINT = "CP-P2-RUNNER-01"
FEASIBILITY_ATTEMPT = "FEASIBILITY_ATTEMPT"
SCIENTIFIC_CLAIM_NONE = "none"
DEFAULT_OUTPUT_PATH = (
    "results/rp2_da/development/feasibility/"
    "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF/attempt.json"
)


class RunnerState(str, Enum):
    """Top-level state emitted by this runner checkpoint."""

    FEASIBILITY_ATTEMPT = FEASIBILITY_ATTEMPT


class PlanStatus(str, Enum):
    """Status of an interface that is intentionally not applied in CP-01."""

    DECLARED = "DECLARED"
    PENDING_APPLICATION = "PENDING_APPLICATION"
    PENDING_BINDING = "PENDING_BINDING"


@dataclass(frozen=True, slots=True)
class DeviceBindingConfig:
    """Explicit future device binding declaration.

    The declaration is metadata only.  It contains no CUDA context, tensor or
    device handle.  CP-P2-RUNNER-01 requires the caller to declare a device
    before a later numerical checkpoint can bind it.
    """

    device_index: int | None = None
    device_uuid: str | None = None
    device_name: str | None = None

    def validate_against(self, runtime: RuntimeEnvironmentIdentity) -> None:
        if self.device_index is None:
            raise PhaseBoundaryViolation("An explicit CUDA device index is required before execution.")
        if type(self.device_index) is not int or self.device_index < 0:
            raise ContractError("CUDA device index must be a nonnegative integer.")
        if self.device_index >= runtime.cuda_device_count:
            raise ContractError("CUDA device index is outside the recorded runtime inventory.")
        expected_name = runtime.device_names[self.device_index]
        if self.device_name is not None and self.device_name != expected_name:
            raise ContractError("Declared CUDA device name does not match runtime identity.")
        if self.device_uuid is not None and not self.device_uuid.strip():
            raise ContractError("A declared CUDA device UUID must be nonempty.")


@dataclass(frozen=True, slots=True)
class DeviceBindingPlan:
    """Future binding request; no CUDA device is touched."""

    status: PlanStatus
    device_index: int | None
    device_uuid: str | None
    device_name: str | None
    context_created: bool


@dataclass(frozen=True, slots=True)
class DeterministicPolicyPlan:
    """Required settings to apply in a later execution checkpoint."""

    status: PlanStatus
    settings: Mapping[str, bool | str]
    applied: bool
    read_back_verified: bool


@dataclass(frozen=True, slots=True)
class ProvenanceInitialization:
    """In-memory public/private provenance index with no source values."""

    attempt_id: str
    runner_id: str
    checkpoint: str
    cell_id: str
    workflow_id: str
    profile: str
    key_handle_id: str
    cell_seed: int
    support_snapshot_count: int
    support_pair_count: int
    source_role: str
    scientific_claim: str
    runtime_record_id: str
    runtime_record_sha256: str
    public_fields: tuple[str, ...]
    private_fields: tuple[str, ...]
    test_access: str
    raw_key_exposed: bool
    source_values_accessed: bool

    def __post_init__(self) -> None:
        if not self.attempt_id.strip():
            raise ContractError("An explicit attempt ID is required; no random ID is generated.")
        if self.key_handle_id != CANONICAL_KEY_ID:
            raise ContractError("The canonical opaque key handle is required.")
        if self.source_role != CANONICAL_PREPARATION_ROLE:
            raise ContractError("Only the canonical full-Train preparation role is allowed.")
        if self.scientific_claim != SCIENTIFIC_CLAIM_NONE:
            raise PhaseBoundaryViolation("CP-P2-RUNNER-01 cannot create a scientific claim.")
        if self.runtime_record_id != RUNTIME_RECORD_ID or self.runtime_record_sha256 != RUNTIME_RECORD_SHA256:
            raise ContractError("Runtime provenance must reference closure record v1.1.")
        if self.test_access != "forbidden" or self.raw_key_exposed or self.source_values_accessed:
            raise PhaseBoundaryViolation("Test access, raw keys and source values are forbidden.")
        if set(self.public_fields).intersection(self.private_fields):
            raise ContractError("Public and private provenance fields must be disjoint.")


@dataclass(frozen=True, slots=True)
class FeasibilityAttempt:
    """Top-level in-memory attempt envelope initialized by CP-01."""

    state: RunnerState
    attempt_id: str
    runner_id: str
    cell_id: str
    guard_state: str
    guard_decision: Phase2Decision
    runtime_identity: RuntimeEnvironmentIdentity
    deterministic_policy: DeterministicPolicyPlan
    device_binding: DeviceBindingPlan
    provenance: ProvenanceInitialization
    numerical_execution_started: bool
    candidate_generated: bool
    solver_executed: bool

    def __post_init__(self) -> None:
        if self.state is not RunnerState.FEASIBILITY_ATTEMPT:
            raise ContractError("CP-P2-RUNNER-01 has only FEASIBILITY_ATTEMPT state.")
        if self.numerical_execution_started or self.candidate_generated or self.solver_executed:
            raise PhaseBoundaryViolation("Numerical execution is disabled in CP-P2-RUNNER-01.")


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """Metadata configuration accepted by the initialization entry."""

    attempt_id: str
    output_path: str = DEFAULT_OUTPUT_PATH
    device: DeviceBindingConfig = DeviceBindingConfig()

    def __post_init__(self) -> None:
        if type(self.attempt_id) is not str or not self.attempt_id.strip():
            raise ContractError("An explicit nonempty attempt ID is required.")
        if type(self.output_path) is not str or not self.output_path.strip():
            raise ContractError("An explicit output path is required.")


def load_runtime_identity(
    identity: RuntimeEnvironmentIdentity | None = None,
) -> RuntimeEnvironmentIdentity:
    """Load the v1.1 runtime identity from the frozen metadata declaration.

    This function does not import a runtime package, enumerate hardware, or
    read a file.  Runtime discovery and verification are future execution
    responsibilities; this checkpoint consumes the already accepted identity.
    """

    runtime = identity or RuntimeEnvironmentIdentity()
    runtime.validate()
    return runtime


def prepare_deterministic_policy(policy: CudaDeterministicPolicy) -> DeterministicPolicyPlan:
    """Describe the deterministic policy without applying it.

    A later checkpoint must apply ``policy.required_settings()`` before CUDA
    initialization and read the settings back.  This function intentionally
    leaves both ``applied`` and ``read_back_verified`` false.
    """

    policy.validate()
    return DeterministicPolicyPlan(
        status=PlanStatus.PENDING_APPLICATION,
        settings=MappingProxyType(dict(policy.required_settings())),
        applied=False,
        read_back_verified=False,
    )


def prepare_gpu_binding(
    runtime: RuntimeEnvironmentIdentity,
    device: DeviceBindingConfig,
) -> DeviceBindingPlan:
    """Validate a future device declaration without creating a CUDA context."""

    if device.device_index is None:
        return DeviceBindingPlan(
            status=PlanStatus.PENDING_BINDING,
            device_index=None,
            device_uuid=device.device_uuid,
            device_name=device.device_name,
            context_created=False,
        )
    device.validate_against(runtime)
    return DeviceBindingPlan(
        status=PlanStatus.PENDING_BINDING,
        device_index=device.device_index,
        device_uuid=device.device_uuid,
        device_name=runtime.device_names[device.device_index],
        context_created=False,
    )


def initialize_provenance(config: RunnerConfig) -> ProvenanceInitialization:
    """Create the attempt's identity-only provenance index."""

    return ProvenanceInitialization(
        attempt_id=config.attempt_id,
        runner_id=RUNNER_ID,
        checkpoint=RUNNER_CHECKPOINT,
        cell_id=CANONICAL_CELL_ID,
        workflow_id=CANONICAL_WORKFLOW_ID,
        profile=CANONICAL_PROFILE,
        key_handle_id=CANONICAL_KEY_ID,
        cell_seed=CANONICAL_SEED,
        support_snapshot_count=CANONICAL_SNAPSHOT_COUNT,
        support_pair_count=CANONICAL_PAIR_COUNT,
        source_role=CANONICAL_PREPARATION_ROLE,
        scientific_claim=SCIENTIFIC_CLAIM_NONE,
        runtime_record_id=RUNTIME_RECORD_ID,
        runtime_record_sha256=RUNTIME_RECORD_SHA256,
        public_fields=(
            "runner_id",
            "checkpoint",
            "cell_id",
            "workflow_id",
            "profile",
            "key_handle_id",
            "support_snapshot_count",
            "support_pair_count",
            "scientific_claim",
        ),
        private_fields=(
            "attempt_id",
            "source_role",
            "cell_seed",
            "runtime_identity_reference",
            "deterministic_policy_reference",
            "device_binding_reference",
        ),
        test_access="forbidden",
        raw_key_exposed=False,
        source_values_accessed=False,
    )


def initialize_canonical_taskoff(
    config: RunnerConfig,
    *,
    runtime: RuntimeEnvironmentIdentity | None = None,
    policy: CudaDeterministicPolicy | None = None,
) -> FeasibilityAttempt:
    """Initialize the canonical attempt without entering numerical execution."""

    runtime_identity = load_runtime_identity(runtime)
    deterministic_policy = policy or CudaDeterministicPolicy()
    guard = Phase2Guard(runtime=runtime_identity, deterministic_policy=deterministic_policy)
    decision = guard.authorize(
        output_path=config.output_path,
        source_role=CANONICAL_PREPARATION_ROLE,
    )
    deterministic_plan = prepare_deterministic_policy(deterministic_policy)
    device_plan = prepare_gpu_binding(runtime_identity, config.device)
    provenance = initialize_provenance(config)
    return FeasibilityAttempt(
        state=RunnerState.FEASIBILITY_ATTEMPT,
        attempt_id=config.attempt_id,
        runner_id=RUNNER_ID,
        cell_id=CANONICAL_CELL_ID,
        guard_state=guard.state,
        guard_decision=decision,
        runtime_identity=runtime_identity,
        deterministic_policy=deterministic_plan,
        device_binding=device_plan,
        provenance=provenance,
        numerical_execution_started=False,
        candidate_generated=False,
        solver_executed=False,
    )


def main(
    config: RunnerConfig,
    *,
    runtime: RuntimeEnvironmentIdentity | None = None,
    policy: CudaDeterministicPolicy | None = None,
) -> FeasibilityAttempt:
    """The sole CP-01 entry function; initialization only."""

    return initialize_canonical_taskoff(config, runtime=runtime, policy=policy)


def run_preparation(
    config: RunnerConfig,
    *,
    runtime: RuntimeEnvironmentIdentity | None = None,
    policy: CudaDeterministicPolicy | None = None,
):
    """CP-P2-RUNNER-02 entry: canonical numerical preparation only.

    This explicit entry stops after preparation provenance.  It does not
    import a solver and cannot dispatch dictionary or candidate operations.
    """

    if config.device.device_index is None:
        raise PhaseBoundaryViolation("CP-P2-RUNNER-02 requires an explicit CUDA device index.")
    # Importing this module is inert.  The numerical dependencies are loaded
    # only after the resource ceiling and the record identities are checked.
    from src.watermark.rp2_da import preparation

    expected_output = preparation.output_for(config.attempt_id)
    expected_manifest = str((expected_output / "preparation_manifest.json").relative_to(preparation.ROOT))
    if config.output_path != expected_manifest:
        raise ContractError(
            "CP-P2-RUNNER-02 output must be the isolated preparation artifact path "
            f"{expected_manifest!r}."
        )
    locked_policy = policy or CudaDeterministicPolicy()
    locked_policy.validate()
    authority = preparation.verify_records()
    resources = preparation.establish_resources()
    try:
        actual_runtime, versions, torch = preparation.observe_runtime(locked_policy)
        if runtime is not None and runtime != actual_runtime:
            raise ContractError("Supplied runtime identity differs from the observed closure.")
        # This is the only transition that authorizes this cell.  It performs
        # metadata checks and does not open a source or create an array.
        execution_guard = Phase2Guard(
            runtime=actual_runtime, deterministic_policy=locked_policy
        )
        execution_guard.authorize(
            output_path=config.output_path,
            source_role=CANONICAL_PREPARATION_ROLE,
        )
        attempt = initialize_canonical_taskoff(
            config, runtime=actual_runtime, policy=locked_policy
        )
        device = preparation.apply_policy_and_bind(
            torch,
            actual_runtime,
            locked_policy,
            config.device.device_index,
            requested_name=config.device.device_name,
            requested_uuid=config.device.device_uuid,
        )
        runtime_record = {
            "runtime_identity": {
                "python_version": actual_runtime.python_version,
                "environment_root": actual_runtime.environment_root,
                "numpy_version": actual_runtime.numpy_version,
                "scipy_version": actual_runtime.scipy_version,
                "clarabel_version": actual_runtime.clarabel_version,
                "torch_runtime_version": actual_runtime.torch_runtime_version,
                "torch_cuda_version": actual_runtime.torch_cuda_version,
                "cuda_available": actual_runtime.cuda_available,
                "cuda_device_count": actual_runtime.cuda_device_count,
                "device_names": list(actual_runtime.device_names),
            },
            "package_versions": versions,
            "authority_records": authority,
            "resource_record": resources,
            "deterministic_policy": device["settings"],
            "device_binding": device,
            "source_access_policy": {
                "allowed": ["Original Train full preparation", "mask metadata"],
                "forbidden": ["Validation", "Confirmation", "Test"],
            },
        }
        result = preparation.prepare(
            output=expected_output,
            attempt_id=config.attempt_id,
            guard=execution_guard,
            runtime_record=runtime_record,
            torch=torch,
            device_index=config.device.device_index,
        )
        return attempt, result
    finally:
        # The alarm belongs to this process and must not survive completion.
        import signal
        signal.alarm(0)


__all__ = [
    "DEFAULT_OUTPUT_PATH",
    "DeviceBindingConfig",
    "DeviceBindingPlan",
    "DeterministicPolicyPlan",
    "FEASIBILITY_ATTEMPT",
    "FeasibilityAttempt",
    "PlanStatus",
    "ProvenanceInitialization",
    "RUNNER_CHECKPOINT",
    "RUNNER_ID",
    "RunnerConfig",
    "RunnerState",
    "initialize_canonical_taskoff",
    "initialize_provenance",
    "load_runtime_identity",
    "main",
    "prepare_deterministic_policy",
    "prepare_gpu_binding",
    "run_preparation",
]
