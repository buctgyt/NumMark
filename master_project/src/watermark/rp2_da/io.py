"""Lock-first, metadata-only RP2 Phase 1 configuration loading.

The loader reads only the seven declarative files under ``configs/rp2_da``.
Those files use JSON-compatible YAML syntax so Phase 1 needs no YAML package.
Source paths, Test references, key handles and solver identities remain opaque
metadata; the loader never resolves, stats, opens or hashes any of them.

Configuration precedence is recorded as:

    v1.81 lock > phase1.yaml > method/solver/experiment_lock > templates

A lower-precedence declaration that conflicts with a locked value is rejected,
not silently repaired. Loading returns frozen in-memory metadata and performs no
candidate construction, numerical operation, embedding, detection, model work,
solver import or output creation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .errors import ContractError, LockMismatchError, PhaseBoundaryViolation
from .phase_guard import Action, LOCK_ID, LOCK_SHA256, PHASE1_STAGE, PhaseGuard


CONFIG_NAMES = (
    "method.yaml",
    "solver.yaml",
    "experiment_lock.yaml",
    "phase1.yaml",
    "development.template.yaml",
    "validation.template.yaml",
    "confirmation.template.yaml",
)
TEMPLATE_NAMES = CONFIG_NAMES[4:]
PROFILES = (
    "V1_HISTORICAL_REFERENCE",
    "V2_ONLY",
    "TASK_OFF",
    "SENSOR_NULL",
    "FULL_RP2_DA",
)
METHOD_ID = "RP2-DA-OISST-CANONICAL-v1.81"
WORKFLOW_ID = "OISST_LSTM_SDEIM_LOCKED"
DIMENSIONS = {"N": 44219, "M": 1670, "k": 300, "r": 100, "P": 832, "d": 480}

# These keys are never valid in a Phase 1 metadata document. Source references
# such as ``path_reference`` are allowed as opaque strings; destination paths,
# raw secrets and executable commands are not.
FORBIDDEN_KEYS = frozenset(
    {
        "raw_key",
        "raw_key_bytes",
        "raw_key_material",
        "secret",
        "secret_key",
        "candidate_path",
        "candidate_destination",
        "result_path",
        "result_destination",
        "artifact_path",
        "artifact_destination",
        "output_path",
        "output_destination",
        "command",
        "entrypoint",
        "run_command",
        "composite_score",
    }
)


@dataclass(frozen=True, slots=True)
class LoadedConfig:
    """Frozen metadata returned by ``load_phase1_config``."""

    lock_id: str
    lock_sha256: str
    precedence: tuple[str, ...]
    method: Mapping[str, Any]
    solver: Mapping[str, Any]
    experiment_lock: Mapping[str, Any]
    phase1: Mapping[str, Any]
    templates: Mapping[str, Mapping[str, Any]]
    effective: Mapping[str, Any]


def _freeze(value: Any) -> Any:
    """Recursively freeze config metadata without constructing scientific arrays."""
    if isinstance(value, dict):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Merge declarations for the precedence record; inputs remain local copies."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_declared_config(root: Path, name: str) -> dict[str, Any]:
    """Read one allow-listed config file, never a referenced source path."""
    if name not in CONFIG_NAMES:
        raise ContractError(f"Config file is outside the CP-08 allow-list: {name}")
    path = root / name
    if path.parent != root or path.name != name:
        raise ContractError("Config path must remain directly under configs/rp2_da.")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"Required RP2 config cannot be read: {name}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(
            f"{name} must use the JSON-compatible YAML subset; no YAML execution is permitted."
        ) from exc
    if not isinstance(value, dict):
        raise ContractError(f"{name} must contain a metadata object.")
    return value


def _walk(value: Any, location: str = "root") -> list[tuple[str, Any]]:
    """Yield metadata key/value pairs for fail-closed boundary checks."""
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"Non-string metadata key at {location}.")
            found.append((key, item))
            found.extend(_walk(item, f"{location}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_walk(item, f"{location}[{index}]"))
    return found


def _validate_common(name: str, config: Mapping[str, Any]) -> None:
    required = ("schema_id", "schema_version", "lock_id", "lock_sha256", "semantic_owner")
    for key in required:
        if key not in config:
            raise ContractError(f"{name} is missing required metadata field {key!r}.")
    if config["lock_id"] != LOCK_ID or config["lock_sha256"] != LOCK_SHA256:
        raise LockMismatchError(f"{name} does not reference RP2 v1.81.")
    if config.get("phase") != PHASE1_STAGE:
        raise ContractError(f"{name} must declare phase='phase1'.")
    if not isinstance(config["semantic_owner"], str) or not config["semantic_owner"].strip():
        raise ContractError(f"{name} requires a semantic owner.")
    for key, _ in _walk(config):
        if key.lower() in FORBIDDEN_KEYS:
            raise ContractError(f"Forbidden Phase 1 metadata key: {key}")
    for key, value in _walk(config):
        if key.lower() in {"test_access", "allow_test_access"} and value not in {"forbidden", False}:
            raise PhaseBoundaryViolation(f"{name} attempts to enable Test access.")


def _validate_method(config: Mapping[str, Any]) -> None:
    if config.get("method_id") != METHOD_ID or config.get("workflow_id") != WORKFLOW_ID:
        raise ContractError("method.yaml identity does not match v1.81.")
    if config.get("precision") != "float64":
        raise ContractError("RP2 method metadata must declare float64 precision.")
    if config.get("dimensions") != DIMENSIONS:
        raise ContractError("method.yaml dimensions do not match the locked dimensions.")
    if tuple(config.get("profiles", ())) != PROFILES:
        raise ContractError("method.yaml must declare the five locked profiles in order.")
    for key in ("candidate_generation", "solver_execution", "embedding", "detection", "lstm", "result_creation"):
        if config.get(key) is not False:
            raise PhaseBoundaryViolation(f"method.yaml must disable {key}.")
    payload = config.get("payload")
    if not isinstance(payload, dict):
        raise ContractError("method.yaml requires payload metadata.")
    if payload.get("width_bits") != 64 or payload.get("coded_bits") != 240 or payload.get("repetition") != 3:
        raise ContractError("Payload dimensions do not match the locked V1-compatible frame.")
    if payload.get("crc_name") != "CRC-16/CCITT-FALSE" or payload.get("private_key_required") is not True:
        raise ContractError("Payload detection/key semantics are incomplete.")
    representation = config.get("representation")
    if not isinstance(representation, dict):
        raise ContractError("method.yaml requires representation metadata.")
    if tuple(representation.get("hard_constraints", ())) != ("detection", "representation", "physical_perturbation"):
        raise ContractError("Detection, representation and physical constraints must remain hard.")
    task = config.get("task_objective")
    if not isinstance(task, dict):
        raise ContractError("method.yaml requires task metadata.")
    if tuple(task.get("terms", ())) != ("L_Y", "L_Q", "L_J", "L_E"):
        raise ContractError("Task metadata must declare L_Y, L_Q, L_J and L_E.")
    if task.get("task_as_hard_constraint") is not False:
        raise ContractError("Task objective cannot be a hard constraint.")
    if tuple(task.get("teacher_ids", ())) != ("teacher_90", "teacher_91", "teacher_92", "teacher_93", "teacher_94"):
        raise ContractError("Teacher scope must declare the five fixed teacher identities.")
    if config.get("composite_score_allowed") is not False or config.get("ranking_allowed") is not False:
        raise ContractError("Composite scores and ranking are forbidden.")


def _validate_solver(config: Mapping[str, Any]) -> None:
    if config.get("backend_name") != "Clarabel" or config.get("backend_version") != "0.11.1":
        raise ContractError("solver.yaml must declare Clarabel 0.11.1 metadata.")
    if config.get("precision") != "float64":
        raise ContractError("solver.yaml must declare float64 metadata precision.")
    if config.get("execution_enabled") is not False or config.get("phase1_import_forbidden") is not True:
        raise PhaseBoundaryViolation("Solver import and execution must remain disabled in Phase 1.")
    if config.get("fallback_allowed") is not False:
        raise ContractError("Automatic solver fallback is forbidden.")
    limits = config.get("limits")
    if not isinstance(limits, dict) or limits.get("rss_gib") != 64 or limits.get("wall_time_hours") != 6:
        raise ContractError("Solver resource limits must match the lock metadata.")


def _validate_experiment(config: Mapping[str, Any]) -> None:
    if config.get("method_id") != METHOD_ID or config.get("workflow_id") != WORKFLOW_ID:
        raise ContractError("experiment_lock.yaml identity does not match v1.81.")
    if tuple(config.get("profiles", ())) != PROFILES:
        raise ContractError("Experiment lock must declare all five profiles.")
    schedule = config.get("pair_schedule")
    if not isinstance(schedule, dict) or schedule.get("pair_count") != 832 or schedule.get("j_shape") != [1670, 832]:
        raise ContractError("Experiment lock must declare the frozen 832-pair schedule.")
    if schedule.get("legacy_v1_helper_allowed") is not False or schedule.get("pair_data_materialized") is not False:
        raise PhaseBoundaryViolation("Phase 1 cannot materialize or regenerate the pair schedule.")
    seeds = config.get("seeds")
    if not isinstance(seeds, dict) or seeds.get("primary") != "70-89" or seeds.get("teacher") != "90-94" or seeds.get("gauge") != "95-99":
        raise ContractError("Experiment seed roles do not match v1.81.")
    denominator = config.get("denominator_rules")
    if not isinstance(denominator, dict) or denominator.get("composite_score_allowed") is not False:
        raise ContractError("Denominator metadata must forbid composite scores.")
    if config.get("allow_campaign_start") is not False:
        raise PhaseBoundaryViolation("experiment_lock.yaml cannot start a campaign.")


def _validate_phase1(config: Mapping[str, Any]) -> None:
    expected_false = (
        "allow_candidate_generation", "allow_solver_execution", "allow_embedding", "allow_detection",
        "allow_lstm", "allow_test_access", "allow_result_creation", "allow_artifact_creation",
        "allow_v1_v2_mutation", "allow_sdeim_mutation", "allow_data_read",
        "allow_numerical_computation", "allow_output_creation",
    )
    if config.get("execution_mode") != "metadata_only":
        raise ContractError("phase1.yaml must select metadata_only mode.")
    for key in expected_false:
        if config.get(key) is not False:
            raise PhaseBoundaryViolation(f"phase1.yaml must disable {key}.")
    if config.get("unknown_action_policy") != "deny" or config.get("lock_mismatch_policy") != "reject":
        raise ContractError("Phase 1 must fail closed for unknown actions and lock mismatches.")


def _validate_template(name: str, config: Mapping[str, Any]) -> None:
    if config.get("disabled_until_phase_transition") is not True:
        raise PhaseBoundaryViolation(f"{name} is not an inert template.")
    for key in ("allow_candidate_generation", "allow_solver_execution", "allow_embedding", "allow_detection", "allow_lstm", "allow_test_access", "allow_result_creation", "allow_campaign_start"):
        if config.get(key) is not False:
            raise PhaseBoundaryViolation(f"{name} enables a prohibited action.")
    for key in ("no_secret_material", "no_commands", "no_candidate_destination", "no_result_destination"):
        if config.get(key) is not True:
            raise ContractError(f"{name} is missing inert-template marker {key}.")


def load_phase1_config(config_root: str | Path = "configs/rp2_da", *, source_role: str = "metadata") -> LoadedConfig:
    """Load and validate the complete CP-08 declaration set.

    Only allow-listed RP2 config files are read. ``source_role`` is a label for
    the metadata operation; it grants no permission to read scientific sources.
    """
    root = Path(config_root)
    if root.name != "rp2_da" or root.parent.name != "configs":
        raise ContractError("Config root must be the RP2 configs/rp2_da directory.")
    if not isinstance(source_role, str) or not source_role.strip():
        raise ContractError("An explicit metadata source role is required.")
    guard = PhaseGuard(PHASE1_STAGE, LOCK_ID, LOCK_SHA256)
    guard.require(Action.CONFIG_LOADING, requested_permission=True, source_role=source_role)

    loaded = {name: _read_declared_config(root, name) for name in CONFIG_NAMES}
    for name, config in loaded.items():
        _validate_common(name, config)
    _validate_method(loaded["method.yaml"])
    _validate_solver(loaded["solver.yaml"])
    _validate_experiment(loaded["experiment_lock.yaml"])
    _validate_phase1(loaded["phase1.yaml"])
    for name in TEMPLATE_NAMES:
        _validate_template(name, loaded[name])

    # Build an explicit precedence record. All lock-owned fields were checked
    # above; the final immutable lock map is authoritative by construction.
    merged: dict[str, Any] = {"templates": {name: loaded[name] for name in TEMPLATE_NAMES}}
    merged = _merge(merged, {"method": loaded["method.yaml"], "solver": loaded["solver.yaml"], "experiment_lock": loaded["experiment_lock.yaml"]})
    merged = _merge(merged, {"phase1": loaded["phase1.yaml"]})
    merged = _merge(merged, {"lock": {"lock_id": LOCK_ID, "lock_sha256": LOCK_SHA256, "phase": PHASE1_STAGE}})

    frozen_templates = MappingProxyType({name: _freeze(loaded[name]) for name in TEMPLATE_NAMES})
    return LoadedConfig(
        lock_id=LOCK_ID,
        lock_sha256=LOCK_SHA256,
        precedence=("v1.81 lock", "phase1.yaml", "method/solver/experiment_lock", "templates"),
        method=_freeze(loaded["method.yaml"]),
        solver=_freeze(loaded["solver.yaml"]),
        experiment_lock=_freeze(loaded["experiment_lock.yaml"]),
        phase1=_freeze(loaded["phase1.yaml"]),
        templates=frozen_templates,
        effective=_freeze(merged),
    )


__all__ = ["CONFIG_NAMES", "LoadedConfig", "load_phase1_config"]
