from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


METHODS = ("AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted")
BRANCHES = ("Original",) + METHODS
PRIMARY_KEY = "embed_001"
MODEL_SEEDS = (0, 1, 2, 3, 4)
OCEAN_POINTS = 44_219
TRAIN_WEEKS = 1_670
TEST_WEEKS = 57
MODES = 300
SENSORS = 100
NULL_DIMENSION = 200
BURN_IN = 50


@dataclass(frozen=True)
class BranchContract:
    name: str
    artifact_rel: str | None
    detection_class: str | None
    native_side_information_dir_rel: str | None
    independent_fit_required: bool = True
    reuse_other_branch: bool = False


def branch_contracts(index: dict) -> tuple[BranchContract, ...]:
    cells = {
        (cell.get("method"), cell.get("key_id")): cell
        for cell in index.get("cells", [])
        if cell.get("key_id") == PRIMARY_KEY
    }
    result: list[BranchContract] = [
        BranchContract(
            name="Original",
            artifact_rel=None,
            detection_class=None,
            native_side_information_dir_rel=None,
        )
    ]
    for method in METHODS:
        cell = cells.get((method, PRIMARY_KEY))
        if cell is None:
            raise ValueError(f"Missing primary artifact index cell: {method}/{PRIMARY_KEY}")
        artifact_rel = cell["artifact"]
        # ST-Mark's registered native artifact is shared, while its side
        # information is keyed in the embed_001 directory.
        if method == "ST-Mark":
            side_dir = str(Path(artifact_rel).parent.parent / PRIMARY_KEY)
        else:
            side_dir = str(Path(artifact_rel).parent)
        result.append(
            BranchContract(
                name=method,
                artifact_rel=artifact_rel,
                detection_class=cell.get("validation", {}).get("detection_class")
                or ("semi_blind_reference" if method in {"ST-Mark", "HGW-OISST-adapted"} else "blind_ownership"),
                native_side_information_dir_rel=side_dir,
            )
        )
    return tuple(result)


def expected_branch_plan() -> list[dict]:
    """The fit boundary used by the future runner, with no cross-branch reuse."""
    rows = []
    for branch in BRANCHES:
        rows.append(
            {
                "branch": branch,
                "pod_entry": "sdeim.pod:exact_pod",
                "sensor_entry": "sdeim.sensors:cpqr_sensors",
                "kernel_entries": ["sdeim.kernel:build_kernel", "sdeim.kernel:optimal_coordinates"],
                "normalization_entry": "sdeim.lstm:fit_normalization",
                "independent_fit_required": True,
                "reuse_other_branch": False,
                "artifact_basis_reused": False,
                "status": "CONTRACT_VALIDATED",
            }
        )
    return rows
