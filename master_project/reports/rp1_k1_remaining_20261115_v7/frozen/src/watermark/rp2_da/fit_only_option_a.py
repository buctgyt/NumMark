"""Fit-only temporal support for RP2 Option A.

This module contains the deterministic *temporal* part of the independent
RP2 confirmation contract.  It is intentionally separate from the historical
full-Train RP2 dictionary and does not import a solver or generate a
watermarked field.

Option A has one fixed rule:

* fit uses 24 complete 52-week blocks (``[0, 1248)``), giving 624 pairs;
* the five fit weeks ``[1248, 1253)`` remain unchanged (zero rows, no pair);
* evaluation uses seven complete 52-week blocks (``[1253, 1617)``), giving
  182 pairs;
* a 52-week template is the element-wise mean of the 24 fit-period blocks of
  the fit-only temporal POD rows.  Evaluation rows are the same template
  repeated seven times.  Evaluation values are never read.

The template repetition makes the evaluation pair matrix potentially
rank-deficient (there are only 26 unique paired week positions).  Option A
therefore derives one 26-row *seasonal pair factor* from the 52-week template
and lifts it to fit/evaluation blocks with normalized block weights.  Its
registered rank rule is the smallest ``q`` whose cumulative squared singular
value energy reaches 95% of the fit-only seasonal pair projection.  No
evaluation value is used to choose ``q`` and no basis is padded; if the rule
cannot be satisfied within the 26 available pair positions, preparation
fails closed.

The functions accept a fit-only ``V`` array and explicit provenance.  Passing
the historical 1,670-row ``V300.npy`` or provenance with another scope is
rejected.  No NetCDF source is opened here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


FIT_START = 0
FIT_STOP = 1253
EVAL_START = 1253
EVAL_STOP = 1617
BLOCK_WEEKS = 52
FIT_COMPLETE_BLOCKS = 24
EVAL_COMPLETE_BLOCKS = 7
FIT_COMPLETE_STOP = FIT_START + FIT_COMPLETE_BLOCKS * BLOCK_WEEKS
FIT_REMAINDER = (FIT_COMPLETE_STOP, FIT_STOP)
PAIR_PER_BLOCK = BLOCK_WEEKS // 2
FIT_PAIR_COUNT = FIT_COMPLETE_BLOCKS * PAIR_PER_BLOCK
EVAL_PAIR_COUNT = EVAL_COMPLETE_BLOCKS * PAIR_PER_BLOCK
TOTAL_PAIR_COUNT = FIT_PAIR_COUNT + EVAL_PAIR_COUNT
SEASONAL_WEEKS = BLOCK_WEEKS
DEFAULT_TEMPORAL_RANK = 300
RANK_RULE = "smallest q with cumulative squared singular-value energy >= 0.95 on fit-only J_cycle.T @ V_template; q <= 26; float64 SVD"
SCHEMA_VERSION = "rp2_fit_only_option_a_temporal_support_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _reject_forbidden_path(path: Path) -> None:
    lowered = str(path).lower()
    if path.is_symlink():
        raise ValueError(f"Symlinked fit-only dependency is forbidden: {path}")
    if any(token in lowered for token in ("/test", "validation", "phase7_common_family_v1")):
        raise ValueError(f"Test/validation/Phase7 dependency is forbidden: {path}")


@dataclass(frozen=True, slots=True)
class OptionASchedule:
    """Pair schedule with explicit fit/evaluation ownership."""

    fit_pair_weeks: np.ndarray
    eval_pair_weeks: np.ndarray
    fit_block_ids: np.ndarray
    eval_block_ids: np.ndarray
    fit_local_ids: np.ndarray
    eval_local_ids: np.ndarray
    fit_remainder_weeks: np.ndarray

    @property
    def total_pair_count(self) -> int:
        return int(self.fit_pair_weeks.shape[0] + self.eval_pair_weeks.shape[0])

    def full_pair_weeks(self) -> np.ndarray:
        return np.vstack((self.fit_pair_weeks, self.eval_pair_weeks))

    def full_block_ids(self) -> np.ndarray:
        return np.concatenate((self.fit_block_ids, self.eval_block_ids))

    def full_local_ids(self) -> np.ndarray:
        return np.concatenate((self.fit_local_ids, self.eval_local_ids))


def _block_pairs(start: int) -> np.ndarray:
    weeks = np.arange(start, start + BLOCK_WEEKS, dtype=np.int64)
    return weeks.reshape(PAIR_PER_BLOCK, 2)


def build_option_a_schedule() -> OptionASchedule:
    """Build the non-crossing fit/evaluation schedule without source access."""

    fit_pairs = np.vstack([_block_pairs(i * BLOCK_WEEKS) for i in range(FIT_COMPLETE_BLOCKS)])
    eval_pairs = np.vstack([
        _block_pairs(EVAL_START + i * BLOCK_WEEKS) for i in range(EVAL_COMPLETE_BLOCKS)
    ])
    fit_blocks = np.repeat(np.arange(FIT_COMPLETE_BLOCKS, dtype=np.int64), PAIR_PER_BLOCK)
    # Keep block IDs globally unique so a keyed carrier cannot collide across
    # the fit/evaluation boundary.
    eval_blocks = np.repeat(
        np.arange(FIT_COMPLETE_BLOCKS, FIT_COMPLETE_BLOCKS + EVAL_COMPLETE_BLOCKS, dtype=np.int64),
        PAIR_PER_BLOCK,
    )
    fit_local = np.tile(np.arange(PAIR_PER_BLOCK, dtype=np.int64), FIT_COMPLETE_BLOCKS)
    eval_local = np.tile(np.arange(PAIR_PER_BLOCK, dtype=np.int64), EVAL_COMPLETE_BLOCKS)
    remainder = np.arange(*FIT_REMAINDER, dtype=np.int64)
    schedule = OptionASchedule(
        fit_pair_weeks=fit_pairs,
        eval_pair_weeks=eval_pairs,
        fit_block_ids=fit_blocks,
        eval_block_ids=eval_blocks,
        fit_local_ids=fit_local,
        eval_local_ids=eval_local,
        fit_remainder_weeks=remainder,
    )
    if fit_pairs.shape != (FIT_PAIR_COUNT, 2) or eval_pairs.shape != (EVAL_PAIR_COUNT, 2):
        raise ValueError("Option A pair counts do not match the locked split")
    if np.any(fit_pairs >= FIT_STOP) or np.any(eval_pairs < EVAL_START) or np.any(eval_pairs >= EVAL_STOP):
        raise ValueError("Option A schedule crosses the fit/evaluation boundary")
    if np.intersect1d(fit_pairs.reshape(-1), eval_pairs.reshape(-1)).size:
        raise ValueError("Option A fit/evaluation pairs overlap")
    if np.intersect1d(remainder, fit_pairs.reshape(-1)).size:
        raise ValueError("The five-week fit remainder must remain unpaired")
    return schedule


def pair_operator(n_weeks: int, pair_weeks: np.ndarray) -> np.ndarray:
    """Return the normalized antithetic pair operator for a local interval."""

    pairs = np.asarray(pair_weeks, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pair_weeks must have shape (P, 2)")
    if np.any(pairs < 0) or np.any(pairs >= n_weeks):
        raise ValueError("Pair weeks must be local to the supplied interval")
    if np.any(pairs[:, 0] >= pairs[:, 1]):
        raise ValueError("Pair weeks must be ordered")
    if np.unique(pairs).size != pairs.size:
        raise ValueError("A pair week may occur only once")
    out = np.zeros((n_weeks, pairs.shape[0]), dtype=np.float64)
    scale = 1.0 / np.sqrt(2.0)
    out[pairs[:, 0], np.arange(pairs.shape[0])] = scale
    out[pairs[:, 1], np.arange(pairs.shape[0])] = -scale
    return out


def seasonal_template_from_fit_v(
    fit_v: np.ndarray,
    *,
    fit_scope: tuple[int, int] = (FIT_START, FIT_STOP),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Derive the 52-week template using only complete fit-period V rows.

    The five fit remainder rows are intentionally excluded.  No evaluation
    values, dates, or candidate fields participate in this calculation.
    """

    value = np.asarray(fit_v)
    if value.dtype != np.dtype("float64"):
        raise TypeError("fit V must be float64")
    if value.ndim != 2 or value.shape[0] != FIT_STOP - FIT_START:
        raise ValueError(f"fit V must have shape ({FIT_STOP - FIT_START}, rank)")
    if not np.isfinite(value).all():
        raise ValueError("fit V contains non-finite values")
    if tuple(fit_scope) != (FIT_START, FIT_STOP):
        raise ValueError("fit V provenance must declare the locked fit scope [0,1253)")
    core = value[: FIT_COMPLETE_BLOCKS * BLOCK_WEEKS]
    blocks = core.reshape(FIT_COMPLETE_BLOCKS, BLOCK_WEEKS, value.shape[1])
    template = np.mean(blocks, axis=0, dtype=np.float64)
    if template.shape != (SEASONAL_WEEKS, value.shape[1]):
        raise AssertionError("Unexpected Option A seasonal template shape")
    metadata = {
        "rule": "mean over 24 complete fit-period 52-week V blocks",
        "seasonal_source": "fit_only_temporal_POD_rows_V",
        "fit_v_scope": [FIT_START, FIT_STOP],
        "fit_v_rows_used": [FIT_START, FIT_COMPLETE_STOP],
        "fit_remainder_rows_excluded": list(range(*FIT_REMAINDER)),
        "complete_block_count": FIT_COMPLETE_BLOCKS,
        "template_shape": list(template.shape),
        "template_sha256": _array_sha256(template),
        "eval_extension": "repeat the fixed 52-week template seven times; no evaluation values read",
    }
    return template, metadata


def _numerical_rank(matrix: np.ndarray) -> tuple[int, float, float]:
    singular = np.linalg.svd(matrix, compute_uv=False, full_matrices=False)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tolerance = np.finfo(np.float64).eps * max(matrix.shape) * max(sigma_max, 1.0)
    rank = int(np.count_nonzero(singular > tolerance))
    return rank, tolerance, sigma_max


def rank_safe_q_tau(
    pair_operator_matrix: np.ndarray,
    temporal_rows: np.ndarray,
    *,
    requested_rank: int = DEFAULT_TEMPORAL_RANK,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a rank-safe Q_tau from ``J.T @ V`` without padding.

    The returned columns equal the smallest rank reaching the registered 95%
    cumulative fit-only energy rule. In particular, the function cannot
    return more columns than the number of pair rows, so ``rank <= P_eval`` is
    structurally guaranteed.
    """

    j = np.asarray(pair_operator_matrix)
    rows = np.asarray(temporal_rows)
    if j.dtype != np.dtype("float64") or rows.dtype != np.dtype("float64"):
        raise TypeError("pair operator and temporal rows must be float64")
    if j.ndim != 2 or rows.ndim != 2 or j.shape[0] != rows.shape[0]:
        raise ValueError("J and temporal rows must have the same local week count")
    if requested_rank < 1:
        raise ValueError("requested_rank must be positive")
    jt_v = j.T @ rows
    singular = np.linalg.svd(jt_v, compute_uv=False, full_matrices=False)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tolerance = np.finfo(np.float64).eps * max(jt_v.shape) * max(sigma_max, 1.0)
    supported = singular[singular > tolerance]
    numerical_rank = int(supported.size)
    total_energy = float(np.sum(supported ** 2))
    if numerical_rank < 1 or total_energy <= 0.0:
        raise ValueError("Temporal operator has no numerically supported fit-only energy")
    cumulative_energy = np.cumsum(supported ** 2) / total_energy
    selected_rank = int(np.searchsorted(cumulative_energy, 0.95, side="left") + 1)
    if selected_rank > j.shape[1] or selected_rank > numerical_rank:
        raise ValueError("The registered 95% fit-only energy requires too many pair coordinates")
    if requested_rank < selected_rank:
        raise ValueError(f"requested_rank={requested_rank} is below q95={selected_rank}")
    # SVD gives a deterministic column order by singular value and avoids
    # filling the null space when P_eval is smaller than the historical rank.
    u, _, _ = np.linalg.svd(jt_v, full_matrices=False)
    q_tau = np.asarray(u[:, :selected_rank], dtype=np.float64)
    diagnostics = {
        "input_shape": list(jt_v.shape),
        "requested_rank": int(requested_rank),
        "pair_count": int(j.shape[1]),
        "numerical_rank": numerical_rank,
        "selected_rank": selected_rank,
        "rank_reduced": bool(selected_rank < requested_rank),
        "rank_rule": RANK_RULE,
        "singular_values": [float(x) for x in supported],
        "cumulative_energy": [float(x) for x in cumulative_energy],
        "energy_threshold": 0.95,
        "captured_energy": float(cumulative_energy[selected_rank - 1]),
        "tolerance": tolerance,
        "sigma_max": sigma_max,
        "q_tau_shape": list(q_tau.shape),
        "orthogonality_residual": float(np.linalg.norm(q_tau.T @ q_tau - np.eye(selected_rank), ord="fro")),
    }
    return q_tau, diagnostics


def seasonal_pair_factor(
    template: np.ndarray,
    *,
    requested_rank: int = DEFAULT_TEMPORAL_RANK,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Derive the shared 26-row factor from the fixed 52-week template.

    ``F`` is the left singular basis of ``J_cycle.T @ template``.  The same
    factor is then lifted to fit/evaluation pair rows by
    ``kron(ones(n_blocks)/sqrt(n_blocks), F)``.  This is the Option A
    construction-time rule: fit and eval use one temporal coordinate system,
    while the evaluation coordinate count is guaranteed to be at most 26.
    """

    value = np.asarray(template)
    if value.dtype != np.dtype("float64") or value.ndim != 2 or value.shape[0] != BLOCK_WEEKS:
        raise ValueError("seasonal template must be float64 with shape (52, rank)")
    cycle_pairs = _block_pairs(0)
    cycle_j = pair_operator(BLOCK_WEEKS, cycle_pairs)
    cycle_projection = cycle_j.T @ value
    singular = np.linalg.svd(cycle_projection, compute_uv=False, full_matrices=False)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tolerance = np.finfo(np.float64).eps * max(cycle_projection.shape) * max(sigma_max, 1.0)
    supported = singular[singular > tolerance]
    numerical_rank = int(supported.size)
    total_energy = float(np.sum(supported ** 2))
    if numerical_rank < 1 or total_energy <= 0.0:
        raise ValueError("Seasonal pair factor has no numerically supported fit-only energy")
    cumulative_energy = np.cumsum(supported ** 2) / total_energy
    selected_rank = int(np.searchsorted(cumulative_energy, 0.95, side="left") + 1)
    if selected_rank > PAIR_PER_BLOCK or selected_rank > numerical_rank:
        raise ValueError("The registered 95% fit-only seasonal energy requires more than 26 pair coordinates")
    if requested_rank < selected_rank:
        raise ValueError(
            f"requested_rank={requested_rank} is below the registered q95={selected_rank}; refusing evaluation-driven reduction"
        )
    u, _, _ = np.linalg.svd(cycle_projection, full_matrices=False)
    factor = np.asarray(u[:, :selected_rank], dtype=np.float64)
    diagnostics = {
        "cycle_projection_shape": list(cycle_projection.shape),
        "requested_rank": int(requested_rank),
        "pair_count_per_block": PAIR_PER_BLOCK,
        "numerical_rank": numerical_rank,
        "selected_rank": selected_rank,
        "rank_reduced": bool(selected_rank < requested_rank),
        "rank_rule": RANK_RULE,
        "singular_values": [float(x) for x in supported],
        "cumulative_energy": [float(x) for x in cumulative_energy],
        "energy_threshold": 0.95,
        "captured_energy": float(cumulative_energy[selected_rank - 1]),
        "tolerance": tolerance,
        "sigma_max": sigma_max,
        "factor_shape": list(factor.shape),
        "orthogonality_residual": float(np.linalg.norm(factor.T @ factor - np.eye(selected_rank), ord="fro")),
    }
    return factor, diagnostics


def derive_option_a_temporal_support(
    fit_v: np.ndarray,
    *,
    requested_rank: int = DEFAULT_TEMPORAL_RANK,
) -> dict[str, Any]:
    """Derive schedule, template and fit/eval Q_tau objects in memory."""

    schedule = build_option_a_schedule()
    template, template_meta = seasonal_template_from_fit_v(fit_v)
    eval_v = np.tile(template, (EVAL_COMPLETE_BLOCKS, 1))
    fit_j = pair_operator(FIT_STOP - FIT_START, schedule.fit_pair_weeks)
    eval_local_pairs = schedule.eval_pair_weeks - EVAL_START
    eval_j = pair_operator(EVAL_STOP - EVAL_START, eval_local_pairs)
    factor, factor_diag = seasonal_pair_factor(template, requested_rank=requested_rank)
    # Normalized block lifting gives fit/eval the same seasonal coordinates.
    q_fit = np.kron(np.ones((FIT_COMPLETE_BLOCKS, 1), dtype=np.float64) / np.sqrt(FIT_COMPLETE_BLOCKS), factor)
    q_eval = np.kron(np.ones((EVAL_COMPLETE_BLOCKS, 1), dtype=np.float64) / np.sqrt(EVAL_COMPLETE_BLOCKS), factor)
    fit_diag = {
        **factor_diag,
        "lifted_shape": list(q_fit.shape),
        "block_count": FIT_COMPLETE_BLOCKS,
        "remainder_rows_unrepresented": list(range(*FIT_REMAINDER)),
    }
    eval_diag = {
        **factor_diag,
        "lifted_shape": list(q_eval.shape),
        "block_count": EVAL_COMPLETE_BLOCKS,
        "rank_le_pair_count": bool(q_eval.shape[1] <= EVAL_PAIR_COUNT),
    }
    full_j = np.zeros((EVAL_STOP, TOTAL_PAIR_COUNT), dtype=np.float64)
    full_j[:FIT_STOP, :FIT_PAIR_COUNT] = fit_j
    full_j[EVAL_START:EVAL_STOP, FIT_PAIR_COUNT:] = eval_j
    return {
        "schedule": schedule,
        "template": template,
        "eval_v": eval_v,
        "fit_operator": fit_j,
        "eval_operator": eval_j,
        "full_operator": full_j,
        "q_tau_fit": q_fit,
        "q_tau_eval": q_eval,
        "seasonal_pair_factor": factor,
        "seasonal_pair_factor_diagnostics": factor_diag,
        "template_metadata": template_meta,
        "fit_q_tau_diagnostics": fit_diag,
        "eval_q_tau_diagnostics": eval_diag,
        "contract": {
            "fit_indices": [FIT_START, FIT_STOP],
            "eval_indices": [EVAL_START, EVAL_STOP],
            "fit_complete_blocks": FIT_COMPLETE_BLOCKS,
            "fit_pair_count": FIT_PAIR_COUNT,
            "fit_remainder": list(range(*FIT_REMAINDER)),
            "eval_complete_blocks": EVAL_COMPLETE_BLOCKS,
            "eval_pair_count": EVAL_PAIR_COUNT,
            "total_pair_count": TOTAL_PAIR_COUNT,
            "temporal_template": "fit-only 24-block 52-week mean repeated seven times",
            "seasonal_source": "fit_only_temporal_POD_rows_V",
            "temporal_factor": "SVD of J_cycle.T @ template, then normalized block lift",
            "rank_rule": RANK_RULE,
            "solver_imported": False,
            "candidate_generated": False,
            "test_access": False,
        },
    }


def validate_fit_v_provenance(path: Path, provenance: dict[str, Any]) -> None:
    """Reject a full-Train V array or incomplete fit-only provenance."""

    _reject_forbidden_path(path)
    if path.name == "V300.npy" and "canonical_taskoff_s70" in str(path):
        raise ValueError("Historical full-Train V300.npy cannot be used as fit-only V")
    if provenance.get("fit_indices") != [FIT_START, FIT_STOP]:
        raise ValueError("fit V provenance must declare fit_indices [0,1253]")
    if provenance.get("test_access") is not False:
        raise ValueError("fit V provenance must declare test_access=false")
    if provenance.get("basis_scope") not in ([FIT_START, FIT_STOP], (FIT_START, FIT_STOP)):
        raise ValueError("fit V provenance basis_scope must be [0,1253]")
    if provenance.get("fit_only") is not True:
        raise ValueError("fit V provenance must explicitly declare fit_only=true")


def write_support(
    output: Path,
    support: dict[str, Any],
    *,
    fit_v_path: Path,
    fit_v_provenance: dict[str, Any],
) -> dict[str, Any]:
    """Write only temporal-support arrays and metadata, never a candidate."""

    output.mkdir(parents=True, exist_ok=True)
    schedule: OptionASchedule = support["schedule"]
    arrays = {
        "fit_pair_weeks.npy": schedule.fit_pair_weeks,
        "eval_pair_weeks.npy": schedule.eval_pair_weeks,
        "full_pair_weeks.npy": schedule.full_pair_weeks(),
        "fit_block_ids.npy": schedule.fit_block_ids,
        "eval_block_ids.npy": schedule.eval_block_ids,
        "fit_local_ids.npy": schedule.fit_local_ids,
        "eval_local_ids.npy": schedule.eval_local_ids,
        "fit_remainder_weeks.npy": schedule.fit_remainder_weeks,
        "seasonal_template_52xR.npy": support["template"],
        "eval_v_extension.npy": support["eval_v"],
        "J_fit.npy": support["fit_operator"],
        "J_eval.npy": support["eval_operator"],
        "J_option_a_full.npy": support["full_operator"],
        "Q_tau_fit.npy": support["q_tau_fit"],
        "Q_tau_eval.npy": support["q_tau_eval"],
    }
    files: dict[str, Any] = {}
    for name, array in arrays.items():
        path = output / name
        np.save(path, np.asarray(array, dtype=np.float64) if np.asarray(array).dtype.kind == "f" else array)
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        files[name] = {
            "sha256": sha256(path),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "OPTION_A_TEMPORAL_SUPPORT_READY",
        "fit_v": {
            "path": str(fit_v_path),
            "sha256": sha256(fit_v_path),
            "shape": list(np.load(fit_v_path, mmap_mode="r", allow_pickle=False).shape),
            "provenance": fit_v_provenance,
        },
        "contract": support["contract"],
        "template": support["template_metadata"],
        "fit_q_tau": support["fit_q_tau_diagnostics"],
        "eval_q_tau": support["eval_q_tau_diagnostics"],
        "files": files,
        "solver_imported": False,
        "solver_executed": False,
        "candidate_generated": False,
        "test_access": False,
        "next_action": "Review rank reduction and register Option A support in a new RP2 lock before solver/candidate generation.",
    }
    (output / "option_a_temporal_support_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "BLOCK_WEEKS",
    "EVAL_PAIR_COUNT",
    "EVAL_START",
    "EVAL_STOP",
    "FIT_PAIR_COUNT",
    "FIT_START",
    "FIT_STOP",
    "FIT_REMAINDER",
    "OptionASchedule",
    "SCHEMA_VERSION",
    "build_option_a_schedule",
    "derive_option_a_temporal_support",
    "pair_operator",
    "rank_safe_q_tau",
    "seasonal_template_from_fit_v",
    "validate_fit_v_provenance",
    "write_support",
]
