"""Frozen RP2 support metadata without source or pair-data access.

This module records grid, ocean support, temporal roles, host blocks and the
explicit 832-pair schedule as declarations. Pair IDs and block IDs are opaque
metadata references supplied by a later authorized owner; this module never
generates pairs, opens OISST/NetCDF, computes J, or calls the historical V1
temporal helpers.
"""

from dataclasses import dataclass
from enum import Enum

from .contracts import ContractMetadata, PermissionMode
from .errors import ContractError, PhaseBoundaryViolation


class LatitudeOrder(str, Enum):
    DESCENDING = "descending"


class LongitudeOrder(str, Enum):
    ASCENDING = "ascending"


class FlatteningRule(str, Enum):
    C_ORDER_PK = "C-order PK"


class MatrixOrientation(str, Enum):
    OCEAN_POINT_BY_TIME = "ocean_point_by_time"


class PairOrientation(str, Enum):
    ANTITHETIC = "antithetic"


class RemainderPolicy(str, Enum):
    SIX_WEEK_ZERO_ROWS = "six_week_remainder_zero_rows"


class SupportSplitRole(str, Enum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    CONFIRMATION = "confirmation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class GridMetadata(ContractMetadata):
    grid_id: str
    grid_shape: tuple[int, int]
    latitude_order: LatitudeOrder
    longitude_order: LongitudeOrder
    flattening: FlatteningRule
    coordinate_reference: str
    cell_index_reference: str
    data_access_performed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.grid_shape != (180, 360):
            raise ContractError("RP2 support requires the 180x360 grid declaration.")
        if self.latitude_order is not LatitudeOrder.DESCENDING:
            raise ContractError("RP2 support requires descending latitude order.")
        if self.longitude_order is not LongitudeOrder.ASCENDING:
            raise ContractError("RP2 support requires ascending longitude order.")
        if self.flattening is not FlatteningRule.C_ORDER_PK:
            raise ContractError("RP2 support requires C-order PK flattening.")
        if self.data_access_performed:
            raise PhaseBoundaryViolation("Grid metadata cannot read source data in Phase 1.")


@dataclass(frozen=True, slots=True)
class OceanSupportMetadata(ContractMetadata):
    ocean_cell_count: int
    land_cell_count: int
    matrix_orientation: MatrixOrientation
    ocean_index_reference: str
    land_mask_reference: str
    data_access_performed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.ocean_cell_count != 44219 or self.land_cell_count != 20581:
            raise ContractError("RP2 support requires the locked ocean/land cell counts.")
        if self.matrix_orientation is not MatrixOrientation.OCEAN_POINT_BY_TIME:
            raise ContractError("RP2 support requires ocean-point-by-time orientation.")
        if self.data_access_performed:
            raise PhaseBoundaryViolation("Ocean support metadata cannot read OISST or masks.")
        if not self.ocean_index_reference or not self.land_mask_reference:
            raise ContractError("Ocean and land support references are required.")


@dataclass(frozen=True, slots=True)
class HostBlockMetadata(ContractMetadata):
    block_id: str
    week_count: int
    split_role: SupportSplitRole
    host_reference: str
    row_range_reference: str
    data_access_performed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.week_count != 52:
            raise ContractError("RP2 host blocks must declare 52 weeks.")
        if not isinstance(self.split_role, SupportSplitRole):
            raise ContractError("Host block split role is required.")
        if self.data_access_performed:
            raise PhaseBoundaryViolation("Host block metadata cannot read source data.")
        if not self.block_id or not self.host_reference or not self.row_range_reference:
            raise ContractError("Host block identity references are required.")


@dataclass(frozen=True, slots=True)
class TemporalSupportMetadata(ContractMetadata):
    snapshot_count: int
    host_block_ids: tuple[str, ...]
    host_block_week_count: int
    split_roles: tuple[SupportSplitRole, ...]
    six_week_gap_reference: str
    development_scope: str
    validation_scope: str
    confirmation_scope: str
    test_scope: str
    test_access: PermissionMode
    data_access_performed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.snapshot_count != 1670:
            raise ContractError("RP2 temporal support requires M=1670.")
        if self.host_block_week_count != 52:
            raise ContractError("RP2 temporal support requires 52-week host blocks.")
        if not set(SupportSplitRole).issubset(set(self.split_roles)):
            raise ContractError("Development, validation, confirmation and Test roles are required.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in Phase 1 temporal metadata.")
        if self.data_access_performed:
            raise PhaseBoundaryViolation("Temporal metadata cannot read OISST or Test data.")
        if not self.six_week_gap_reference:
            raise ContractError("Six-week remainder reference is required.")


@dataclass(frozen=True, slots=True)
class PairScheduleMetadata(ContractMetadata):
    schedule_id: str
    pair_count: int
    pair_ids: tuple[str, ...]
    block_ids: tuple[str, ...]
    pair_orientation: PairOrientation
    remainder_policy: RemainderPolicy
    remainder_week_count: int
    remainder_reference: str
    legacy_temporal_helper_allowed: bool
    pair_data_materialized: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.pair_count != 832:
            raise ContractError("RP2 pair schedule requires P=832.")
        if len(self.pair_ids) != self.pair_count or len(self.block_ids) != self.pair_count:
            raise ContractError("Pair and block ID references must match P=832.")
        if self.pair_orientation is not PairOrientation.ANTITHETIC:
            raise ContractError("RP2 pair schedule must be antithetic.")
        if self.remainder_policy is not RemainderPolicy.SIX_WEEK_ZERO_ROWS:
            raise ContractError("RP2 schedule must preserve the six-week zero-row remainder.")
        if self.remainder_week_count != 6 or not self.remainder_reference:
            raise ContractError("Six-week remainder handling is required.")
        if self.legacy_temporal_helper_allowed or self.pair_data_materialized:
            raise PhaseBoundaryViolation("Phase 1 cannot call V1 helpers or generate pair data.")


@dataclass(frozen=True, slots=True)
class SourceRoleMetadata(ContractMetadata):
    role: SupportSplitRole
    role_id: str
    source_hash_reference: str
    permission_state: PermissionMode
    test_access: PermissionMode
    source_open_allowed: bool
    source_values_accessed: bool

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if not isinstance(self.role, SupportSplitRole):
            raise ContractError("A frozen support source role is required.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in Phase 1.")
        if self.source_open_allowed or self.source_values_accessed:
            raise PhaseBoundaryViolation("Support metadata cannot open or read source values.")
        if not self.role_id or not self.source_hash_reference:
            raise ContractError("Source role and hash references are required.")


@dataclass(frozen=True, slots=True)
class SourceRoleSeparation(ContractMetadata):
    roles: tuple[SourceRoleMetadata, ...]
    test_access: PermissionMode
    separation_id: str

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        observed = {record.role for record in self.roles}
        if len(self.roles) != 4 or observed != set(SupportSplitRole):
            raise ContractError("Support roles must be exactly development, validation, confirmation and Test.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in Phase 1 role separation.")
        if not self.separation_id:
            raise ContractError("Source role separation identity is required.")


@dataclass(frozen=True, slots=True)
class SupportManifest(ContractMetadata):
    support_id: str
    method_id: str
    workflow_id: str
    grid: GridMetadata
    ocean: OceanSupportMetadata
    temporal: TemporalSupportMetadata
    pair_schedule: PairScheduleMetadata
    source_roles: SourceRoleSeparation
    v1_temporal_helper_allowed: bool
    data_access_performed: bool
    j_computed: bool
    test_access: PermissionMode

    def __post_init__(self) -> None:
        ContractMetadata.__post_init__(self)
        if self.method_id != 'RP2-DA-OISST-CANONICAL-v1.81' or self.workflow_id != 'OISST_LSTM_SDEIM_LOCKED':
            raise ContractError("Support manifest identity must match the locked RP2 workflow.")
        if not isinstance(self.grid, GridMetadata) or not isinstance(self.ocean, OceanSupportMetadata):
            raise ContractError("Grid and ocean support metadata are required.")
        if not isinstance(self.temporal, TemporalSupportMetadata) or not isinstance(self.pair_schedule, PairScheduleMetadata):
            raise ContractError("Temporal and pair schedule metadata are required.")
        if not isinstance(self.source_roles, SourceRoleSeparation):
            raise ContractError("Source role separation metadata is required.")
        if self.v1_temporal_helper_allowed or self.data_access_performed or self.j_computed:
            raise PhaseBoundaryViolation("Phase 1 support metadata cannot call helpers or compute J.")
        if self.test_access is not PermissionMode.FORBIDDEN:
            raise PhaseBoundaryViolation("Test access is forbidden in the support manifest.")
        if not self.support_id:
            raise ContractError("Support manifest identity is required.")


__all__ = [
    "FlatteningRule",
    "GridMetadata",
    "HostBlockMetadata",
    "LatitudeOrder",
    "LongitudeOrder",
    "MatrixOrientation",
    "OceanSupportMetadata",
    "PairOrientation",
    "PairScheduleMetadata",
    "RemainderPolicy",
    "SourceRoleMetadata",
    "SourceRoleSeparation",
    "SupportManifest",
    "SupportSplitRole",
    "TemporalSupportMetadata",
]
