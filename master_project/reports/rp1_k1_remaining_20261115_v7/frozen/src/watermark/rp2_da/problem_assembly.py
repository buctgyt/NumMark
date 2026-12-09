"""CP-P2-RUNNER-03: metadata-only TASK_OFF problem assembly.

This module consumes the provenance JSON written by CP-P2-RUNNER-02 and emits
an isolated logical dictionary declaration plus a backend-neutral solver-input
representation.  It never loads scientific arrays, materializes directions or
fields, imports Clarabel, evaluates a constraint, or constructs a candidate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .errors import ContractError, PhaseBoundaryViolation
from .phase2_guard import (
    CANONICAL_CELL_ID,
    CANONICAL_DICTIONARY_DIMENSION,
    CANONICAL_PAIR_COUNT,
    CANONICAL_PREPARATION_ROLE,
    CANONICAL_PROFILE,
    CANONICAL_SNAPSHOT_COUNT,
    CANONICAL_WORKFLOW_ID,
    LockIdentity,
    Phase2Action,
    Phase2Guard,
    RuntimeEnvironmentIdentity,
    CudaDeterministicPolicy,
)


ROOT = Path("/home/gaoyutao/OISSTv2")
PREPARATION = (
    ROOT / "artifacts/rp2_da/development/feasibility" / CANONICAL_CELL_ID
    / "preparation/canonical_taskoff_s70"
)
OUTPUT = (
    ROOT / "artifacts/rp2_da/development/feasibility" / CANONICAL_CELL_ID
    / "problem_assembly/taskoff_s70"
)
ASSEMBLY_CHECKPOINT = "CP-P2-RUNNER-03"
PROBLEM_ID = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF_PROBLEM"
METHOD_ID = "RP2-DA-OISST-CANONICAL-v1.81"
DICTIONARY_ID = "RP2_DA_LOGICAL_DICTIONARY_480_V1"
ORDERING_ID = "G_1..G_240_then_SST_G_1..SST_G_240"
PREPARATION_FILES = (
    "preparation_manifest.json",
    "runtime_provenance.json",
    "support_provenance.json",
    "basis_provenance.json",
    "normalization_provenance.json",
    "teacher_provenance.json",
)
REQUIRED_DEPENDENCIES = (
    "train_anomalies.npy",
    "U300.npy",
    "Sigma300.npy",
    "V300.npy",
    "Q_s.npy",
    "Q_tau.npy",
    "J.npy",
    "B.npy",
    "B_pseudoinverse.npy",
    "Z.npy",
    "sensor_indices.npy",
    "input_mean.npy",
    "input_std.npy",
    "target_mean.npy",
    "target_std.npy",
    "teacher_90.pt",
    "teacher_91.pt",
    "teacher_92.pt",
    "teacher_93.pt",
    "teacher_94.pt",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_id(value: str) -> None:
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ContractError("Assembly identifiers must be explicit and path-safe.")


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise PhaseBoundaryViolation("Symlinked preparation metadata is forbidden.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Preparation metadata cannot be read: {path.name}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"Preparation metadata must be an object: {path.name}")
    return value


def _common_boundary(value: dict[str, Any], name: str) -> None:
    if value.get("state") != "FEASIBILITY_ATTEMPT":
        raise ContractError(f"{name} is not a FEASIBILITY_ATTEMPT record.")
    if value.get("cell", {}).get("cell_id") != CANONICAL_CELL_ID:
        raise ContractError(f"{name} has the wrong canonical cell.")
    if value.get("cell", {}).get("workflow_id") != CANONICAL_WORKFLOW_ID:
        raise ContractError(f"{name} has the wrong workflow identity.")
    if value.get("source_role") != CANONICAL_PREPARATION_ROLE:
        raise ContractError(f"{name} has the wrong source role.")
    if value.get("test_access") is not False:
        raise PhaseBoundaryViolation(f"{name} records forbidden Test access.")
    for key in ("candidate_generated", "solver_imported", "solver_executed", "embedding", "detection", "evaluation"):
        if value.get(key) is not False:
            raise PhaseBoundaryViolation(f"{name} records a forbidden operation: {key}.")


def load_preparation_provenance(preparation: Path = PREPARATION) -> dict[str, Any]:
    """Load only preparation metadata and verify all declared dependencies exist."""
    if preparation != PREPARATION:
        raise ContractError("CP-P2-RUNNER-03 is bound to the canonical preparation path.")
    if preparation.is_symlink() or not preparation.is_dir():
        raise ContractError("Canonical preparation directory is unavailable.")
    records = {name: _read_json(preparation / name) for name in PREPARATION_FILES}
    manifest = records["preparation_manifest.json"]
    _common_boundary(manifest, "preparation_manifest")
    if manifest.get("preparation_status") != "COMPLETE":
        raise ContractError("Preparation is not complete.")
    cell = manifest.get("cell", {})
    if (cell.get("snapshot_count"), cell.get("pair_count"), cell.get("dictionary_dimension")) != (
        CANONICAL_SNAPSHOT_COUNT, CANONICAL_PAIR_COUNT, CANONICAL_DICTIONARY_DIMENSION
    ):
        raise ContractError("Preparation cell dimensions do not match the canonical cell.")
    for name in PREPARATION_FILES[1:]:
        _common_boundary(records[name], name)
    support = records["support_provenance.json"]
    basis = records["basis_provenance.json"]
    normalization = records["normalization_provenance.json"]
    teachers = records["teacher_provenance.json"]
    if support.get("shape") != [44219, 1670] or support.get("dtype") != "float64":
        raise ContractError("Support dependency does not declare canonical float64 shape.")
    if (basis.get("N"), basis.get("M"), basis.get("P"), basis.get("k"), basis.get("r")) != (
        44219, 1670, 832, 300, 100
    ):
        raise ContractError("Basis dependency dimensions are incomplete.")
    if normalization.get("dtype") != "float64" or normalization.get("task_weights") != [0, 0, 0]:
        raise ContractError("TASK_OFF normalization/objective metadata is inconsistent.")
    if teachers.get("status") != "COMPLETE" or teachers.get("scheduled_seeds") != [90, 91, 92, 93, 94]:
        raise ContractError("Fixed teacher preparation is incomplete.")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ContractError("Preparation manifest has no dependency file index.")
    missing = [name for name in REQUIRED_DEPENDENCIES if name not in files or not (preparation / name).is_file()]
    if missing:
        raise ContractError("Preparation dependency is missing: " + ", ".join(missing))
    dependency_refs = {
        name: {
            "path": str((preparation / name).relative_to(ROOT)),
            "sha256": files[name].get("sha256"),
            "shape": files[name].get("shape"),
            "dtype": files[name].get("dtype"),
        }
        for name in REQUIRED_DEPENDENCIES
    }
    runtime = records["runtime_provenance.json"]
    authority = runtime.get("authority_records")
    lock = LockIdentity()
    if not isinstance(authority, dict) or authority.get(lock.scientific_lock_id) != lock.scientific_lock_sha256:
        raise ContractError("Preparation does not reference the locked scientific identity.")
    if authority.get(lock.execution_lock_id) != lock.execution_lock_sha256:
        raise ContractError("Preparation does not reference the locked Phase 2 execution identity.")
    if authority.get(lock.runtime_record_id) != lock.runtime_record_sha256:
        raise ContractError("Preparation does not reference the locked runtime identity.")
    return {
        "manifest": manifest,
        "runtime": runtime,
        "support": support,
        "basis": basis,
        "normalization": normalization,
        "teachers": teachers,
        "dependency_refs": dependency_refs,
        "metadata_sha256": {name: sha256(preparation / name) for name in PREPARATION_FILES},
    }


def instantiate_dictionary() -> dict[str, Any]:
    """Instantiate the fixed logical column index, never a direction or field."""
    columns = [f"G_{index}" for index in range(1, 241)]
    columns.extend(f"SST_G_{index}" for index in range(1, 241))
    if len(columns) != CANONICAL_DICTIONARY_DIMENSION or len(set(columns)) != len(columns):
        raise ContractError("The 480-dimensional logical dictionary ordering is invalid.")
    return {
        "dictionary_id": DICTIONARY_ID,
        "dimension": CANONICAL_DICTIONARY_DIMENSION,
        "ordering_id": ORDERING_ID,
        "columns": columns,
        "inactive_policy": "retain_logical_column_zero_projection",
        "inactive_columns_retained": True,
        "runtime_pruning": False,
        "active_rank_diagnostic": "480*eps_float64*max(sigma1,1)",
        "zero_projection_tolerance": "1e-12",
        "coefficient_precision": "float64",
        "operator_semantics": "apply R^480 -> R^(44219x1670), adjoint Frobenius dual",
        "direction_generation": False,
        "field_materialization": False,
        "operator_execution": False,
    }


def solver_metadata() -> dict[str, Any]:
    """Return locked backend metadata without importing the backend."""
    return {
        "backend_name": "Clarabel",
        "backend_version": "0.11.1",
        "precision": "float64",
        "max_iter": 1000,
        "tol_gap_abs": "1e-8",
        "tol_gap_rel": "1e-8",
        "tol_feas": "1e-8",
        "tol_infeas_abs": "1e-8",
        "tol_infeas_rel": "1e-8",
        "tol_ktratio": "1e-6",
        "max_threads": 1,
        "direct_kkt_solver": True,
        "direct_solve_method": "qdldl",
        "iterative_refinement_enable": False,
        "verbose": False,
        "fallback_allowed": False,
        "imported": False,
        "executed": False,
    }


def assemble_taskoff(
    *,
    preparation: Path = PREPARATION,
    output: Path = OUTPUT,
    guard: Phase2Guard | None = None,
) -> dict[str, Any]:
    """Build the TASK_OFF problem representation and stop before solve/candidate."""
    expected_relative = str((output / "problem_manifest.json").relative_to(ROOT))
    phase_guard = guard or Phase2Guard(
        runtime=RuntimeEnvironmentIdentity(),
        deterministic_policy=CudaDeterministicPolicy(),
    )
    phase_guard.authorize(output_path=expected_relative, source_role=CANONICAL_PREPARATION_ROLE)
    phase_guard.require(Phase2Action.DICTIONARY_REALIZATION, output_path=expected_relative,
                        source_role=CANONICAL_PREPARATION_ROLE)
    phase_guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=expected_relative,
                        source_role=CANONICAL_PREPARATION_ROLE)
    _safe_id(PROBLEM_ID)
    provenance = load_preparation_provenance(preparation)
    dictionary = instantiate_dictionary()
    solver = solver_metadata()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)

    objective = {
        "profile": CANONICAL_PROFILE,
        "task_terms": {
            "L_Y": {"lambda": 0, "active": False, "evaluated": False},
            "L_Q": {"lambda": 0, "active": False, "evaluated": False},
            "L_J": {"lambda": 0, "active": False, "evaluated": False},
        },
        "energy_regularization": {"term": "L_E", "lambda": "1e-2", "active": True,
                                   "evaluated": False},
        "hard_feasibility": False,
        "composite_score": False,
        "denominator_eligible": False,
    }
    constraints = [
        {"id": "detection", "type": "hard", "payload_recoverability": True,
         "evaluator": "locked_blind_payload_detector_v1", "evaluated": False},
        {"id": "representation", "type": "hard",
         "gates": ["Dproj", "Dsv", "Dspec", "dominant_order", "cpqr_kernel"], "evaluated": False},
        {"id": "physical_perturbation", "type": "hard",
         "rms_celsius": "0.001941739", "max_abs_celsius": "0.01",
         "readback_precision": "float64", "evaluated": False},
    ]
    variable = {
        "name": "logical_watermark_coefficients",
        "dimension": CANONICAL_DICTIONARY_DIMENSION,
        "ordering_id": ORDERING_ID,
        "precision": "float64",
        "values_materialized": False,
        "candidate_materialized": False,
    }
    solver_input = {
        "problem_id": PROBLEM_ID,
        "method_id": METHOD_ID,
        "workflow_id": CANONICAL_WORKFLOW_ID,
        "cell": provenance["manifest"]["cell"],
        "precision": "float64",
        "variable": variable,
        "dictionary": {key: value for key, value in dictionary.items() if key != "columns"},
        "basis_references": {
            "U300": "U300.npy", "Sigma300": "Sigma300.npy", "V300": "V300.npy",
            "Q_s": "Q_s.npy", "Q_tau": "Q_tau.npy", "B": "B.npy", "Z": "Z.npy",
        },
        "temporal_reference": "J.npy",
        "objective": objective,
        "hard_constraints": constraints,
        "solver": solver,
        "execution": {"solver": False, "candidate": False, "embedding": False,
                       "detection": False, "evaluation": False},
    }
    problem_manifest = {
        "state": "FEASIBILITY_ATTEMPT",
        "checkpoint": ASSEMBLY_CHECKPOINT,
        "problem_id": PROBLEM_ID,
        "method_id": METHOD_ID,
        "workflow_id": CANONICAL_WORKFLOW_ID,
        "cell": provenance["manifest"]["cell"],
        "source_role": CANONICAL_PREPARATION_ROLE,
        "precision": "float64",
        "dimensions": {"N": 44219, "M": 1670, "P": 832, "k": 300, "r": 100,
                       "dictionary": CANONICAL_DICTIONARY_DIMENSION},
        "preparation_metadata_sha256": provenance["metadata_sha256"],
        "dependencies": provenance["dependency_refs"],
        "dictionary": dictionary,
        "objective": objective,
        "hard_constraints": constraints,
        "solver": solver,
        "validation": {
            "dimensions": True, "precision": True, "dependencies_present": True,
            "lock_identity": True, "test_access": False,
        },
        "solver_imported": False,
        "solver_executed": False,
        "candidate_generated": False,
        "embedding": False,
        "detection": False,
        "evaluation": False,
        "scientific_claim": "none",
        "next_step": "STOP_BEFORE_SOLVER",
    }

    def write(name: str, value: dict[str, Any]) -> str:
        path = output / name
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)
        return sha256(path)

    dictionary_hash = write("dictionary_manifest.json", dictionary)
    solver_input_hash = write("solver_input.json", solver_input)
    problem_manifest["assembly_files"] = {
        "dictionary_manifest.json": {"sha256": dictionary_hash},
        "solver_input.json": {"sha256": solver_input_hash},
    }
    manifest_hash = write("problem_manifest.json", problem_manifest)
    return {
        "status": "COMPLETE",
        "checkpoint": ASSEMBLY_CHECKPOINT,
        "problem_id": PROBLEM_ID,
        "output": str(output.relative_to(ROOT)),
        "files": {
            "dictionary_manifest.json": dictionary_hash,
            "solver_input.json": solver_input_hash,
            "problem_manifest.json": manifest_hash,
        },
        "solver_executed": False,
        "candidate_generated": False,
    }


__all__ = [
    "ASSEMBLY_CHECKPOINT",
    "DICTIONARY_ID",
    "OUTPUT",
    "PREPARATION",
    "PROBLEM_ID",
    "assemble_taskoff",
    "instantiate_dictionary",
    "load_preparation_provenance",
    "solver_metadata",
]
