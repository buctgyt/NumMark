"""RP2 provenance records with an explicit public/private boundary.

These frozen records carry identity references only. They do not open source
files, calculate data or Test hashes, read keys, load models, import a solver,
or create candidates/results. A source hash in this module is always an
already-declared reference supplied by an authorized metadata owner.
"""

from dataclasses import dataclass
from enum import Enum

from .contracts import (
    ContractMetadata,
    LockReference,
    PermissionMode,
    Precision,
    ProfileID,
)
from .errors import ContractError, PhaseBoundaryViolation
from .phase_guard import LOCK_ID, LOCK_SHA256, PHASE1_STAGE


class ProvenanceScope(str, Enum):
    """Visibility domain for a provenance record."""

    PUBLIC = "public"
    PRIVATE = "private"
    SHARED_METADATA = "shared_metadata"


class AdapterKind(str, Enum):
    """Existing component identity represented by an adapter record."""

    V1 = "V1"
    V2 = "V2"
    SDEIM = "S-DEIM"


class SeedRole(str, Enum):
    """Frozen role labels; the record contains no random state."""

    PRIMARY = "primary"
    TEACHER = "teacher"
    GAUGE = "gauge"
    HISTORICAL = "historical"


@dataclass(frozen=True, slots=True)
class LockProvenance(ContractMetadata):
    """Lock identity and version, without reading the lock file at runtime."""

    lock_id: str
    lock_version: str
    lock_reference: LockReference
    authority: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.lock_id != LOCK_ID or self.lock_reference != self.lock:
            raise ContractError("Lock provenance does not match the supplied LockReference.")
        if self.lock_reference.lock_sha256 != LOCK_SHA256 or self.lock_reference.phase != PHASE1_STAGE:
            raise ContractError("Lock provenance must reference the v1.81 Phase 1 lock.")
        if not self.lock_version or not self.authority:
            raise ContractError("Lock version and authority are required provenance fields.")


@dataclass(frozen=True, slots=True)
class MethodProvenance(ContractMetadata):
    """Method/workflow/profile identity without a candidate identity."""

    method_id: str
    workflow_id: str
    profile_id: ProfileID
    provenance_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not isinstance(self.profile_id, ProfileID):
            raise ContractError("Method provenance requires a locked profile ID.")
        if not self.method_id or not self.workflow_id or not self.provenance_id:
            raise ContractError("Method provenance identity fields are required.")


@dataclass(frozen=True, slots=True)
class SourceProvenance(ContractMetadata):
    """Source-role identity; hashes and paths remain opaque references."""

    source_role: str
    source_hash_reference: str
    permission_state: PermissionMode
    path_reference: str
    test_access: PermissionMode
    hash_computed_here: bool
    source_values_accessed: bool
    provenance_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not self.source_role or not self.source_hash_reference or not self.path_reference:
            raise ContractError("Source provenance requires opaque role/hash/path references.")
        if self.hash_computed_here or self.source_values_accessed:
            raise PhaseBoundaryViolation("Phase 1 provenance cannot read or hash source values.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in Phase 1 provenance.")


@dataclass(frozen=True, slots=True)
class AdapterProvenance(ContractMetadata):
    """Identity of a V1, V2 or S-DEIM adapter, without invoking it."""

    adapter_kind: AdapterKind
    adapter_identity: str
    native_identity_reference: str
    execution_enabled: bool
    provenance_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not isinstance(self.adapter_kind, AdapterKind):
            raise ContractError("Adapter provenance requires V1, V2 or S-DEIM identity.")
        if self.execution_enabled:
            raise PhaseBoundaryViolation("Adapter execution is disabled in Phase 1.")
        if not self.adapter_identity or not self.native_identity_reference or not self.provenance_id:
            raise ContractError("Adapter provenance identity fields are required.")


@dataclass(frozen=True, slots=True)
class TeacherProvenance(ContractMetadata):
    """Fixed-teacher identity and scope; no model is loaded or retrained."""

    teacher_identity: str
    scope: str
    seed_role: SeedRole
    seed_reference: str
    normalization_reference: str
    fixed_before_construction: bool
    retraining_allowed: bool
    test_access: PermissionMode
    provenance_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.seed_role is not SeedRole.TEACHER:
            raise ContractError("Teacher provenance must use the teacher seed role.")
        if not self.fixed_before_construction or self.retraining_allowed:
            raise PhaseBoundaryViolation("Teacher state must be fixed and non-retrainable.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden for teacher provenance.")
        if not self.teacher_identity or not self.scope or not self.seed_reference or not self.normalization_reference or not self.provenance_id:
            raise ContractError("Teacher provenance identity fields are required.")


@dataclass(frozen=True, slots=True)
class SolverProvenance(ContractMetadata):
    """Backend identity only; Phase 1 records disabled execution."""

    backend_name: str
    backend_version: str
    build_identity: str
    execution_enabled: bool
    fallback_allowed: bool
    import_forbidden: bool
    execution_disabled_reason: str
    provenance_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.execution_enabled or self.fallback_allowed or not self.import_forbidden:
            raise PhaseBoundaryViolation("Solver execution, fallback and import are disabled in Phase 1.")
        if not self.backend_name or not self.backend_version or not self.build_identity or not self.execution_disabled_reason or not self.provenance_id:
            raise ContractError("Solver provenance identity fields are required.")


@dataclass(frozen=True, slots=True)
class PublicPrivateProvenance(ContractMetadata):
    """Field-level separation for public and private provenance views."""

    boundary_id: str
    public_fields: tuple[str, ...]
    private_fields: tuple[str, ...]
    shared_fields: tuple[str, ...]
    forbidden_fields: tuple[str, ...]
    raw_secret_exposed: bool
    test_values_exposed: bool
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if set(self.public_fields).intersection(self.private_fields):
            raise ContractError("Public and private provenance fields must be disjoint.")
        forbidden_tokens = {"raw_key", "raw_key_material", "test_values", "sst_values"}
        if forbidden_tokens.intersection(self.public_fields + self.private_fields):
            raise ContractError("Raw secrets and source values cannot be provenance fields.")
        if self.raw_secret_exposed or self.test_values_exposed:
            raise PhaseBoundaryViolation("Secrets and Test values cannot enter provenance.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in Phase 1 provenance.")
        if not self.boundary_id:
            raise ContractError("Provenance boundary identity is required.")


@dataclass(frozen=True, slots=True)
class ProvenanceBundle(ContractMetadata):
    """Metadata-only index joining the separated provenance records."""

    bundle_id: str
    lock_record_id: str
    method_record_id: str
    source_record_ids: tuple[str, ...]
    adapter_record_ids: tuple[str, ...]
    teacher_record_ids: tuple[str, ...]
    solver_record_id: str
    boundary_record_id: str
    public_record_ids: tuple[str, ...]
    private_record_ids: tuple[str, ...]
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden for provenance bundles.")
        if not self.bundle_id or not self.lock_record_id or not self.method_record_id or not self.boundary_record_id:
            raise ContractError("Provenance bundle identity fields are required.")
        if set(self.public_record_ids).intersection(self.private_record_ids):
            raise ContractError("Public and private provenance record IDs must be disjoint.")


__all__ = [
    "AdapterKind",
    "LockProvenance",
    "MethodProvenance",
    "ProvenanceBundle",
    "ProvenanceScope",
    "PublicPrivateProvenance",
    "SeedRole",
    "SolverProvenance",
    "SourceProvenance",
    "TeacherProvenance",
]
