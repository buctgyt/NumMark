"""Metadata-only Phase 1 policy under RP2 pre-implementation lock v1.81.

Callers must supply a stage, the pinned lock reference, an action, a source-role
label and an explicit boolean permission. A permission cannot enable an action
outside Phase 1. No environment variable, profile or debug setting overrides it.

The guard never accepts or resolves source paths. Metadata about Test may be
described in memory; accessing Test, including stat, hashing or decoding, is
always forbidden. All scientific data access is forbidden regardless of role.
Config loading means RP2 configuration only, never loading referenced data.

This is a policy boundary for cooperating callers, not an operating-system
sandbox. It performs no I/O or scientific computation. It does not load a lock
file: the supplied reference is checked against the pinned identity below.
CP-01 uses built-in exceptions; typed errors and shared contracts are later work.
"""

from dataclasses import dataclass
from enum import Enum


PHASE1_STAGE = "phase1"
LOCK_ID = "RP2_PreImplementation_Lock_v1.81"
LOCK_SHA256 = "e2e351512b93cc73f0a62057523ace40e009a0cffe2c70cd752c347cc1336999"


class Action(str, Enum):
    """Closed action vocabulary; only explicit metadata actions are permitted."""

    CONFIG_LOADING = "config_loading"
    SCHEMA_VALIDATION = "schema_validation"
    CONTRACT_CHECK = "contract_check"
    PROVENANCE_ASSEMBLY = "provenance_assembly"
    SUPPORT_METADATA_CHECK = "support_metadata_check"
    ADAPTER_METADATA_CHECK = "adapter_metadata_check"
    METADATA_REPORT = "metadata_report"

    CANDIDATE_GENERATION = "candidate_generation"
    SOLVER_EXECUTION = "solver_execution"
    NUMERICAL_COMPUTATION = "numerical_computation"
    DATA_ACCESS = "data_access"
    TEST_ACCESS = "test_access"
    EMBEDDING = "embedding"
    DETECTION = "detection"
    LSTM = "lstm"
    TEACHER_ACCESS = "teacher_access"
    RESULT_CREATION = "result_creation"
    ARTIFACT_CREATION = "artifact_creation"
    OUTPUT_CREATION = "output_creation"
    V1_V2_MUTATION = "v1_v2_mutation"
    SDEIM_MUTATION = "sdeim_mutation"


ALLOWED_ACTIONS = frozenset(
    (
        Action.CONFIG_LOADING,
        Action.SCHEMA_VALIDATION,
        Action.CONTRACT_CHECK,
        Action.PROVENANCE_ASSEMBLY,
        Action.SUPPORT_METADATA_CHECK,
        Action.ADAPTER_METADATA_CHECK,
        Action.METADATA_REPORT,
    )
)
# Newly declared actions remain forbidden until explicitly permitted by policy.
FORBIDDEN_ACTIONS = frozenset(Action).difference(ALLOWED_ACTIONS)


@dataclass(frozen=True, slots=True)
class PhaseDecision:
    """Immutable infrastructure decision, never a scientific success record.

    A decision records the declared source role; it does not certify its identity
    or validate a source-role schema. Those contracts belong to later steps.
    """

    stage: str
    lock_id: str
    lock_sha256: str
    action: Action
    source_role: str
    requested_permission: bool
    allowed: bool
    status: str
    reason: str


@dataclass(frozen=True, slots=True)
class PhaseGuard:
    """Required, immutable Phase 1 context with no permissive defaults."""

    stage: str
    lock_id: str
    lock_sha256: str

    def __post_init__(self) -> None:
        if type(self.stage) is not str or self.stage != PHASE1_STAGE:
            raise ValueError("An explicit phase1 stage is required.")
        if type(self.lock_id) is not str or self.lock_id != LOCK_ID:
            raise ValueError("The v1.81 lock ID is required.")
        if type(self.lock_sha256) is not str or self.lock_sha256 != LOCK_SHA256:
            raise ValueError("The pinned v1.81 lock SHA256 is required.")

    def decide(
        self,
        action: Action | str,
        *,
        requested_permission: bool,
        source_role: str,
    ) -> PhaseDecision:
        """Decide from declarations only; malformed input fails closed.

        ``source_role`` is an explicit, nonempty metadata label, never inferred
        from a path. No role grants source access. Callers may describe Test as
        metadata without opening it; all data/test access actions are denied.
        Permission must be a boolean, not a truthy string or integer.
        """
        if not isinstance(action, Action) and type(action) is not str:
            raise TypeError("Action must be an Action member or its exact string.")
        try:
            action = Action(action)
        except ValueError:
            raise ValueError("Unknown Phase 1 action.") from None
        if type(requested_permission) is not bool:
            raise TypeError("An explicit boolean permission is required.")
        if type(source_role) is not str or not source_role.strip():
            raise ValueError("An explicit, nonempty source-role label is required.")

        if action not in ALLOWED_ACTIONS:
            allowed = False
            status = "PHASE1_EXECUTION_DISABLED"
            reason = "This action is outside the Phase 1 metadata boundary."
        elif not requested_permission:
            allowed = False
            status = "PHASE1_EXECUTION_DISABLED"
            reason = "The metadata action was not explicitly enabled."
        else:
            allowed = True
            status = "PHASE1_METADATA_ONLY"
            reason = "Only the declared metadata operation is permitted."

        return PhaseDecision(
            stage=self.stage,
            lock_id=self.lock_id,
            lock_sha256=self.lock_sha256,
            action=action,
            source_role=source_role,
            requested_permission=requested_permission,
            allowed=allowed,
            status=status,
            reason=reason,
        )

    def require(
        self,
        action: Action | str,
        *,
        requested_permission: bool,
        source_role: str,
    ) -> PhaseDecision:
        """Return an allowed decision or raise built-in PermissionError.

        The denied decision is attached as the exception's first argument, so
        callers retain its stage and lock reference without writing a report.
        """
        decision = self.decide(
            action,
            requested_permission=requested_permission,
            source_role=source_role,
        )
        if not decision.allowed:
            raise PermissionError(decision)
        return decision
