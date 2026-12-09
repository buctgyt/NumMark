"""Explicit Phase 2 guard for the canonical RP2 ``TASK_OFF`` cell.

This module is a metadata and permission boundary.  It does not import
PyTorch, Clarabel, NumPy or SciPy, and it never opens a source, creates an
array, applies a deterministic setting, executes a solver, or constructs a
candidate.  A caller supplies the identities it intends to use; the guard
checks those declarations before returning a permission decision.

The Phase 1 guard remains unchanged.  Phase 2 is reachable only through the
explicit transition from ``PHASE2_PREFLIGHT_CLOSED`` to
``PHASE2_CANONICAL_TASKOFF_AUTHORIZED``.  Authorization is cell-specific and
does not authorize Validation, Confirmation, Test, final evaluation, ranking,
campaign expansion, or composite scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .errors import ContractError, LockMismatchError, PermissionError, PhaseBoundaryViolation
from .phase_guard import LOCK_ID as SCIENTIFIC_LOCK_ID
from .phase_guard import LOCK_SHA256 as SCIENTIFIC_LOCK_SHA256


PHASE2_PREFLIGHT_CLOSED = "PHASE2_PREFLIGHT_CLOSED"
PHASE2_CANONICAL_TASKOFF_AUTHORIZED = "PHASE2_CANONICAL_TASKOFF_AUTHORIZED"

EXECUTION_LOCK_ID = "RP2_Phase2_Implementation_Lock_v1.1"
EXECUTION_LOCK_SHA256 = "8ce6d09f6b3cf01d10db5321d800c7cded2d59e63bfbd468598c6ddf71ebbe25"
RUNTIME_RECORD_ID = "RP2_Runtime_Environment_Closure_Record_v1.1"
RUNTIME_RECORD_SHA256 = "cc9e71c991013f035c105cbdbe5f75d824e9ee809d0afd5e0d12d3c7b57f163c"

CANONICAL_CELL_ID = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
CANONICAL_WORKFLOW_ID = "OISST_LSTM_SDEIM_LOCKED"
CANONICAL_PROFILE = "TASK_OFF"
CANONICAL_KEY_ID = "embed_001"
CANONICAL_SEED = 70
CANONICAL_SNAPSHOT_COUNT = 1670
CANONICAL_PAIR_COUNT = 832
CANONICAL_DICTIONARY_DIMENSION = 480
CANONICAL_PREPARATION_ROLE = "original_train_full_preparation"

DETERMINISTIC_REQUIREMENTS = {
    "torch.use_deterministic_algorithms": True,
    "torch.deterministic_warn_only": False,
    "torch.backends.cudnn.deterministic": True,
    "torch.backends.cudnn.benchmark": False,
    "torch.backends.cuda.matmul.allow_tf32": False,
    "torch.backends.cudnn.allow_tf32": False,
    "CUBLAS_WORKSPACE_CONFIG": (":4096:8", ":16:8"),
}


class Phase2Action(str, Enum):
    """Closed Phase 2 action vocabulary.

    The enum describes permission requests only.  It does not perform any of
    the named operations.
    """

    PREFLIGHT_CHECK = "preflight_check"
    ORIGINAL_TRAIN_PREPARATION = "original_train_preparation"
    BASIS_PREPARATION = "basis_preparation"
    TEACHER_PREPARATION = "teacher_preparation"
    NORMALIZATION_PREPARATION = "normalization_preparation"
    DICTIONARY_REALIZATION = "dictionary_realization"
    TASK_OFF_PROBLEM_ASSEMBLY = "task_off_problem_assembly"
    SOLVER_EXECUTION = "solver_execution"
    CANDIDATE_ASSEMBLY = "candidate_assembly"
    FEASIBILITY_DIAGNOSTICS = "feasibility_diagnostics"

    VALIDATION_WORKFLOW = "validation_workflow"
    CONFIRMATION_WORKFLOW = "confirmation_workflow"
    TEST_ACCESS = "test_access"
    FINAL_EVALUATION = "final_evaluation"
    CAMPAIGN = "campaign"
    RANKING = "ranking"
    COMPOSITE_SCORE = "composite_score"
    FULL_RP2_DA_EXECUTION = "full_rp2_da_execution"


ALLOWED_AUTHORIZED_ACTIONS = frozenset(
    {
        Phase2Action.ORIGINAL_TRAIN_PREPARATION,
        Phase2Action.BASIS_PREPARATION,
        Phase2Action.TEACHER_PREPARATION,
        Phase2Action.NORMALIZATION_PREPARATION,
        Phase2Action.DICTIONARY_REALIZATION,
        Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY,
        Phase2Action.SOLVER_EXECUTION,
        Phase2Action.CANDIDATE_ASSEMBLY,
        Phase2Action.FEASIBILITY_DIAGNOSTICS,
    }
)

FORBIDDEN_ACTIONS = frozenset(
    {
        Phase2Action.VALIDATION_WORKFLOW,
        Phase2Action.CONFIRMATION_WORKFLOW,
        Phase2Action.TEST_ACCESS,
        Phase2Action.FINAL_EVALUATION,
        Phase2Action.CAMPAIGN,
        Phase2Action.RANKING,
        Phase2Action.COMPOSITE_SCORE,
        Phase2Action.FULL_RP2_DA_EXECUTION,
    }
)

OUTPUT_REQUIRED_ACTIONS = ALLOWED_AUTHORIZED_ACTIONS


@dataclass(frozen=True, slots=True)
class LockIdentity:
    """The three immutable records required by the transition."""

    scientific_lock_id: str = SCIENTIFIC_LOCK_ID
    scientific_lock_sha256: str = SCIENTIFIC_LOCK_SHA256
    execution_lock_id: str = EXECUTION_LOCK_ID
    execution_lock_sha256: str = EXECUTION_LOCK_SHA256
    runtime_record_id: str = RUNTIME_RECORD_ID
    runtime_record_sha256: str = RUNTIME_RECORD_SHA256

    def validate(self) -> None:
        expected = (
            ("scientific lock", self.scientific_lock_id, SCIENTIFIC_LOCK_ID),
            ("scientific lock SHA256", self.scientific_lock_sha256, SCIENTIFIC_LOCK_SHA256),
            ("execution lock", self.execution_lock_id, EXECUTION_LOCK_ID),
            ("execution lock SHA256", self.execution_lock_sha256, EXECUTION_LOCK_SHA256),
            ("runtime record", self.runtime_record_id, RUNTIME_RECORD_ID),
            ("runtime record SHA256", self.runtime_record_sha256, RUNTIME_RECORD_SHA256),
        )
        for label, observed, required in expected:
            if observed != required:
                raise LockMismatchError(f"Phase 2 {label} does not match its pinned identity.")


@dataclass(frozen=True, slots=True)
class CanonicalCell:
    """Fixed identity of the first canonical-support feasibility cell."""

    cell_id: str = CANONICAL_CELL_ID
    workflow_id: str = CANONICAL_WORKFLOW_ID
    profile: str = CANONICAL_PROFILE
    key_id: str = CANONICAL_KEY_ID
    seed: int = CANONICAL_SEED
    snapshot_count: int = CANONICAL_SNAPSHOT_COUNT
    pair_count: int = CANONICAL_PAIR_COUNT
    dictionary_dimension: int = CANONICAL_DICTIONARY_DIMENSION

    def validate(self) -> None:
        expected = (
            ("cell_id", self.cell_id, CANONICAL_CELL_ID),
            ("workflow_id", self.workflow_id, CANONICAL_WORKFLOW_ID),
            ("profile", self.profile, CANONICAL_PROFILE),
            ("key_id", self.key_id, CANONICAL_KEY_ID),
            ("seed", self.seed, CANONICAL_SEED),
            ("snapshot_count", self.snapshot_count, CANONICAL_SNAPSHOT_COUNT),
            ("pair_count", self.pair_count, CANONICAL_PAIR_COUNT),
            ("dictionary_dimension", self.dictionary_dimension, CANONICAL_DICTIONARY_DIMENSION),
        )
        for label, observed, required in expected:
            if observed != required:
                raise ContractError(f"Canonical cell {label} does not match the v1.1 lock.")


@dataclass(frozen=True, slots=True)
class RuntimeEnvironmentIdentity:
    """Read-only runtime metadata supplied by the caller.

    The guard checks declarations; it deliberately does not discover devices
    or import a runtime package.  Runtime discovery belongs to the preflight
    process that records this object.
    """

    python_version: str = "3.13.2"
    environment_root: str = "/home/gaoyutao/OISSTv2/.venv"
    numpy_version: str = "2.5.3"
    scipy_version: str = "1.18.1"
    clarabel_version: str = "0.11.1"
    torch_runtime_version: str = "2.5.1+cu124"
    torch_cuda_version: str = "12.4"
    cuda_available: bool = True
    cuda_device_count: int = 3
    device_names: tuple[str, ...] = (
        "Tesla V100-DGXS-32GB",
        "Tesla V100-DGXS-32GB",
        "Tesla V100-PCIE-32GB",
    )

    def validate(self) -> None:
        expected = (
            ("python_version", self.python_version, "3.13.2"),
            ("environment_root", self.environment_root, "/home/gaoyutao/OISSTv2/.venv"),
            ("numpy_version", self.numpy_version, "2.5.3"),
            ("scipy_version", self.scipy_version, "1.18.1"),
            ("clarabel_version", self.clarabel_version, "0.11.1"),
            ("torch_runtime_version", self.torch_runtime_version, "2.5.1+cu124"),
            ("torch_cuda_version", self.torch_cuda_version, "12.4"),
            ("cuda_available", self.cuda_available, True),
            ("cuda_device_count", self.cuda_device_count, 3),
            ("device_names", self.device_names, (
                "Tesla V100-DGXS-32GB",
                "Tesla V100-DGXS-32GB",
                "Tesla V100-PCIE-32GB",
            )),
        )
        for label, observed, required in expected:
            if observed != required:
                raise ContractError(f"Runtime identity field {label} is not accepted.")
        if len(self.device_names) != self.cuda_device_count:
            raise ContractError("CUDA device count and device-name metadata disagree.")


@dataclass(frozen=True, slots=True)
class CudaDeterministicPolicy:
    """Required CUDA PyTorch deterministic declarations.

    These fields describe settings that a future execution entry point must
    apply before model/JVP work.  This class never calls PyTorch.
    """

    torch_deterministic_algorithms: bool = True
    torch_deterministic_warn_only: bool = False
    cudnn_deterministic: bool = True
    cudnn_benchmark: bool = False
    matmul_allow_tf32: bool = False
    cudnn_allow_tf32: bool = False
    cublas_workspace_config: str = ":4096:8"

    def required_settings(self) -> dict[str, bool | str]:
        """Return settings a future entry point must apply, without applying them."""
        return {
            "torch.use_deterministic_algorithms": self.torch_deterministic_algorithms,
            "torch.deterministic_warn_only": self.torch_deterministic_warn_only,
            "torch.backends.cudnn.deterministic": self.cudnn_deterministic,
            "torch.backends.cudnn.benchmark": self.cudnn_benchmark,
            "torch.backends.cuda.matmul.allow_tf32": self.matmul_allow_tf32,
            "torch.backends.cudnn.allow_tf32": self.cudnn_allow_tf32,
            "CUBLAS_WORKSPACE_CONFIG": self.cublas_workspace_config,
        }

    def validate(self) -> None:
        boolean_fields = (
            ("torch_deterministic_algorithms", self.torch_deterministic_algorithms),
            ("torch_deterministic_warn_only", self.torch_deterministic_warn_only),
            ("cudnn_deterministic", self.cudnn_deterministic),
            ("cudnn_benchmark", self.cudnn_benchmark),
            ("matmul_allow_tf32", self.matmul_allow_tf32),
            ("cudnn_allow_tf32", self.cudnn_allow_tf32),
        )
        if any(type(value) is not bool for _, value in boolean_fields):
            raise ContractError("CUDA deterministic settings must use explicit booleans.")
        if type(self.cublas_workspace_config) is not str:
            raise ContractError("CUBLAS_WORKSPACE_CONFIG must be an explicit string.")
        if not self.torch_deterministic_algorithms:
            raise PhaseBoundaryViolation(
                "Phase 2 requires torch.use_deterministic_algorithms(True)."
            )
        if self.torch_deterministic_warn_only:
            raise PhaseBoundaryViolation("Deterministic algorithms must fail closed, not warn only.")
        if not self.cudnn_deterministic:
            raise PhaseBoundaryViolation("cuDNN deterministic mode is required.")
        if self.cudnn_benchmark:
            raise PhaseBoundaryViolation("cuDNN benchmark mode is forbidden for this cell.")
        if self.matmul_allow_tf32 or self.cudnn_allow_tf32:
            raise PhaseBoundaryViolation("TF32 must be disabled for the locked precision path.")
        if self.cublas_workspace_config not in (":4096:8", ":16:8"):
            raise PhaseBoundaryViolation("A recorded deterministic CUBLAS workspace setting is required.")


@dataclass(frozen=True, slots=True)
class OutputPathAllowlist:
    """Relative output roots reserved for development feasibility records."""

    roots: tuple[str, ...] = (
        "results/rp2_da/development/feasibility",
        "artifacts/rp2_da/development/feasibility",
    )

    def allows(self, relative_path: str) -> bool:
        if type(relative_path) is not str or not relative_path.strip():
            return False
        normalized = relative_path.replace("\\", "/")
        if normalized.startswith("/") or "\x00" in normalized:
            return False
        parts = tuple(part for part in normalized.split("/") if part)
        if not parts or ".." in parts or "." in parts:
            return False
        lowered = tuple(part.casefold() for part in parts)
        forbidden = {"test", "validation", "confirmation", "campaign", "ranking", "composite"}
        if forbidden.intersection(lowered):
            return False
        return any(
            normalized == root or normalized.startswith(root.rstrip("/") + "/")
            for root in self.roots
        )

    def require(self, relative_path: str) -> None:
        if not self.allows(relative_path):
            raise PermissionError(
                "Output path is outside the RP2 development-feasibility allowlist."
            )


@dataclass(frozen=True, slots=True)
class Phase2Decision:
    """A permission decision; it contains no candidate or scientific result."""

    state: str
    action: Phase2Action
    cell_id: str
    allowed: bool
    reason: str


class Phase2Guard:
    """Fail-closed transition guard for the canonical TASK_OFF cell."""

    def __init__(
        self,
        *,
        lock: LockIdentity | None = None,
        cell: CanonicalCell | None = None,
        runtime: RuntimeEnvironmentIdentity | None = None,
        deterministic_policy: CudaDeterministicPolicy | None = None,
        output_allowlist: OutputPathAllowlist | None = None,
    ) -> None:
        self.lock = lock or LockIdentity()
        self.cell = cell or CanonicalCell()
        self.runtime = runtime or RuntimeEnvironmentIdentity()
        # No deterministic declaration is inferred.  The future execution
        # caller must provide it explicitly, even though the accepted policy
        # has a convenient constructor with the locked values.
        self.deterministic_policy = deterministic_policy
        self.output_allowlist = output_allowlist or OutputPathAllowlist()
        self._state = PHASE2_PREFLIGHT_CLOSED
        self._validate_static_contracts()

    @property
    def state(self) -> str:
        return self._state

    def _validate_static_contracts(self) -> None:
        self.lock.validate()
        self.cell.validate()
        self.runtime.validate()
        if not self.output_allowlist.roots:
            raise ContractError("At least one isolated output root is required.")
        for root in self.output_allowlist.roots:
            if not self.output_allowlist.allows(root + "/.metadata"):
                raise ContractError("Output roots must be relative and isolated.")

    def authorize(
        self,
        *,
        output_path: str,
        source_role: str = CANONICAL_PREPARATION_ROLE,
    ) -> Phase2Decision:
        """Perform the explicit preflight-to-authorized transition.

        The method validates metadata only.  It does not apply the CUDA policy
        or touch the output path; the future execution entry point must do so
        after this decision has been recorded.
        """
        if self._state != PHASE2_PREFLIGHT_CLOSED:
            raise PhaseBoundaryViolation("The Phase 2 guard is already transitioned.")
        self._validate_static_contracts()
        if self.deterministic_policy is None:
            raise PhaseBoundaryViolation(
                "An explicit CUDA deterministic policy declaration is required before authorization."
            )
        if source_role != CANONICAL_PREPARATION_ROLE:
            raise PermissionError(
                "Only the registered full Original Train preparation role is permitted."
            )
        self.deterministic_policy.validate()
        self.output_allowlist.require(output_path)
        self._state = PHASE2_CANONICAL_TASKOFF_AUTHORIZED
        return Phase2Decision(
            state=self._state,
            action=Phase2Action.PREFLIGHT_CHECK,
            cell_id=self.cell.cell_id,
            allowed=True,
            reason="Canonical TASK_OFF Phase 2 execution is authorized for the declared cell only.",
        )

    def decide(
        self,
        action: Phase2Action | str,
        *,
        output_path: str | None = None,
        source_role: str = CANONICAL_PREPARATION_ROLE,
    ) -> Phase2Decision:
        """Return a fail-closed action decision without performing the action."""
        if not isinstance(action, Phase2Action):
            try:
                action = Phase2Action(action)
            except (TypeError, ValueError):
                raise ContractError("Unknown Phase 2 action.") from None
        if self._state != PHASE2_CANONICAL_TASKOFF_AUTHORIZED:
            return Phase2Decision(
                state=self._state,
                action=action,
                cell_id=self.cell.cell_id,
                allowed=False,
                reason="Phase 2 authorization is required before numerical actions.",
            )
        if source_role != CANONICAL_PREPARATION_ROLE:
            return Phase2Decision(
                state=self._state,
                action=action,
                cell_id=self.cell.cell_id,
                allowed=False,
                reason="Validation, Confirmation and Test source roles are not execution roles.",
            )
        if action in FORBIDDEN_ACTIONS:
            return Phase2Decision(
                state=self._state,
                action=action,
                cell_id=self.cell.cell_id,
                allowed=False,
                reason="This action is outside the canonical TASK_OFF feasibility boundary.",
            )
        if action not in ALLOWED_AUTHORIZED_ACTIONS:
            return Phase2Decision(
                state=self._state,
                action=action,
                cell_id=self.cell.cell_id,
                allowed=False,
                reason="This action is not registered for Phase 2 canonical feasibility.",
            )
        if action in OUTPUT_REQUIRED_ACTIONS and output_path is None:
            return Phase2Decision(
                state=self._state,
                action=action,
                cell_id=self.cell.cell_id,
                allowed=False,
                reason="An isolated development-feasibility output path is required.",
            )
        if output_path is not None:
            self.output_allowlist.require(output_path)
        return Phase2Decision(
            state=self._state,
            action=action,
            cell_id=self.cell.cell_id,
            allowed=True,
            reason="The declared action is permitted for the fixed canonical TASK_OFF cell.",
        )

    def require(
        self,
        action: Phase2Action | str,
        *,
        output_path: str | None = None,
        source_role: str = CANONICAL_PREPARATION_ROLE,
    ) -> Phase2Decision:
        """Return an allowed decision or raise a typed boundary error."""
        decision = self.decide(action, output_path=output_path, source_role=source_role)
        if not decision.allowed:
            raise PermissionError(decision.reason)
        return decision


__all__ = [
    "ALLOWED_AUTHORIZED_ACTIONS",
    "CANONICAL_CELL_ID",
    "CANONICAL_DICTIONARY_DIMENSION",
    "CANONICAL_KEY_ID",
    "CANONICAL_PAIR_COUNT",
    "CANONICAL_PREPARATION_ROLE",
    "CANONICAL_PROFILE",
    "CANONICAL_SEED",
    "CANONICAL_SNAPSHOT_COUNT",
    "CANONICAL_WORKFLOW_ID",
    "CanonicalCell",
    "CudaDeterministicPolicy",
    "DETERMINISTIC_REQUIREMENTS",
    "EXECUTION_LOCK_ID",
    "EXECUTION_LOCK_SHA256",
    "FORBIDDEN_ACTIONS",
    "LockIdentity",
    "OUTPUT_REQUIRED_ACTIONS",
    "OutputPathAllowlist",
    "PHASE2_CANONICAL_TASKOFF_AUTHORIZED",
    "PHASE2_PREFLIGHT_CLOSED",
    "Phase2Action",
    "Phase2Decision",
    "Phase2Guard",
    "RUNTIME_RECORD_ID",
    "RUNTIME_RECORD_SHA256",
    "RuntimeEnvironmentIdentity",
]
