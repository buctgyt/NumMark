"""Small, solver-facing implementation of the locked RP2-A problem.

The module deliberately knows nothing about OISST arrays.  Its inputs are the
fit-only Gram matrices and affine maps prepared by the candidate-construction
stage.  In particular, no old ``832 x 300`` object is accepted implicitly.

Quadratic teacher bounds are encoded exactly with a rotated second-order cone:

    ||L z||_2^2 <= t  <=>  ||[2 L z, t-1]||_2 <= t+1.

Clarabel has an ordinary SOC (rather than a separate rotated-SOC class), so
this representation keeps the problem in its native conic form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import sparse


_MODES = {"FULL_RP2_A", "TASK_OFF_A", "V2_ONLY_A", "SENSOR_NULL_A"}
_SOLVED = "Solved"


def _fixed_sum_rows(value: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    """Deterministic float64 reduction used by the registered V1 score."""
    out = np.zeros(value.shape[1], dtype=np.float64)
    for start in range(0, value.shape[0], chunk_rows):
        out += np.sum(value[start:start + chunk_rows], axis=0, dtype=np.float64)
    return out


def _fixed_sum_vector(value: np.ndarray, chunk_rows: int = 8192) -> float:
    out = np.float64(0.0)
    for start in range(0, value.shape[0], chunk_rows):
        out += np.sum(value[start:start + chunk_rows], dtype=np.float64)
    return float(out)


def _matrix(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite float64 with shape {shape}")
    return a


def _psd_factor(gram: np.ndarray, name: str) -> tuple[np.ndarray, dict[str, float]]:
    """Factor a PSD Gram, recording only machine-roundoff negative repair.

    No positive eigenvalue is truncated.  An actually indefinite matrix is
    rejected even when its absolute scale is small (there is no unit floor).
    """
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or not g.shape[0] or g.shape[0] != g.shape[1] or not np.isfinite(g).all():
        raise ValueError(f"{name} must be a finite square Gram matrix")
    if not np.array_equal(g, g.T):
        raise ValueError(f"{name} must be exactly symmetric")
    vals, vecs = np.linalg.eigh(g)
    scale = float(np.max(np.abs(vals)))
    tolerance = 64 * np.finfo(np.float64).eps * len(vals)
    if float(vals[0]) < -tolerance * scale:
        raise ValueError(f"{name} is indefinite (minimum eigenvalue {vals[0]:.3g})")
    minimum = float(vals[0])
    repaired_count = int(np.count_nonzero(vals < 0))
    vals = np.maximum(vals, 0.0)
    # rows of L are the eigen-directions; zero rows are harmless and preserve
    # the original dimension, which makes read-back diagnostics unambiguous.
    factor = (np.sqrt(vals)[:, None] * vecs.T).astype(np.float64, copy=False)
    residual = float(np.linalg.norm(factor.T @ factor - g, "fro"))
    if scale and residual / scale > tolerance * max(1, len(vals)):
        raise ValueError(f"{name} factorization residual exceeds roundoff tolerance")
    return factor, {"min_eigenvalue": minimum, "scale": scale,
                    "negative_roundoff_eigenvalues": repaired_count,
                    "negative_roundoff_bound": tolerance * scale,
                    "factor_max_abs_residual": float(np.max(np.abs(factor.T @ factor - g)))}


@dataclass(frozen=True)
class SOCConstraint:
    """Affine SOC: ``||norm_matrix @ x + norm_offset|| <= rhs @ x + rhs_offset``."""

    norm_matrix: np.ndarray
    norm_offset: np.ndarray
    rhs: np.ndarray
    rhs_offset: float
    name: str = "soc"


@dataclass(frozen=True)
class LinearConstraint:
    """One affine inequality or equality in the indicated direction."""

    coefficients: np.ndarray
    rhs: float
    sense: str = "le"  # le: coefficients @ x <= rhs; eq: equality
    name: str = "linear"


@dataclass(frozen=True)
class DetectionConstraint:
    """Exact V1 score gate in normalized SOC form.

    ``score`` is the registered, payload-signed affine V1 numerator.  The
    hard gate is ``alpha * ||norm|| <= score`` and a separate floor ensures
    the non-degenerate score is positive.  This is never put in the objective.
    """

    norm_matrix: np.ndarray
    norm_offset: np.ndarray
    score: np.ndarray
    score_offset: float
    alpha: float
    floor: float = 0.0
    name: str = "detection"

    @classmethod
    def from_signed_affine(cls, a_map: np.ndarray, r_map: np.ndarray,
                           payload_sign: int, *, name: str = "detection") -> DetectionConstraint:
        """Construct the locked V1 score from ``v=c⊙H=A z+r``.

        Carrier/PN signs have already been applied by the caller; the payload
        sign is applied here exactly once.  The gate is m*sum(v)/(sqrt(n)*||v||)
        >= 0.05 and ||v|| > 1e-12*sqrt(n), with a convex numerator floor.
        """
        a = np.asarray(a_map, dtype=np.float64)
        if a.ndim != 2 or not a.shape[0] or not a.shape[1]:
            raise ValueError("signed detection map must be a nonempty matrix")
        _matrix(a, a.shape, "signed detection map")
        r = _matrix(np.asarray(r_map), (a.shape[0],), "signed detection offset")
        if payload_sign not in (-1, 1):
            raise ValueError("payload_sign must be -1 or +1")
        alpha = 0.05 * np.sqrt(a.shape[0])
        floor = alpha * 1e-12 * np.sqrt(a.shape[0])
        signed_sum = _fixed_sum_rows(a)
        signed_offset = _fixed_sum_vector(r)
        return cls(a, r, payload_sign * signed_sum,
                   float(payload_sign * signed_offset), float(alpha), float(floor), name)

    def as_soc(self) -> SOCConstraint:
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError(f"{self.name}: alpha must be positive")
        if not np.isfinite(self.floor) or self.floor < 0:
            raise ValueError(f"{self.name}: floor must be finite and nonnegative")
        a = np.asarray(self.norm_matrix, dtype=np.float64)
        c = np.asarray(self.score, dtype=np.float64)
        if a.ndim != 2 or c.ndim != 1 or a.shape[1] != c.shape[0]:
            raise ValueError(f"{self.name}: detection dimensions do not match")
        # alpha ||A x + a|| <= c.T x + d.
        return SOCConstraint(a * self.alpha, np.asarray(self.norm_offset) * self.alpha,
                             c, float(self.score_offset), self.name)

    def floor_constraint(self) -> LinearConstraint:
        return LinearConstraint(-np.asarray(self.score, dtype=np.float64),
                                float(self.score_offset - self.floor), "le",
                                f"{self.name}:floor")


@dataclass
class SolveResult:
    status: str
    accepted: bool
    z: np.ndarray | None = None
    t: float | None = None
    objective: float | None = None
    clarabel_status: str | None = None
    violations: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)


def _append_soc(rows: list[sparse.csc_matrix], bs: list[np.ndarray], cones: list[tuple[str, int]],
                constraint: SOCConstraint, nvar: int) -> None:
    A = _matrix(constraint.norm_matrix, (constraint.norm_matrix.shape[0], nvar),
                f"{constraint.name}.norm_matrix")
    off = _matrix(np.asarray(constraint.norm_offset), (A.shape[0],), f"{constraint.name}.norm_offset")
    rhs = _matrix(np.asarray(constraint.rhs), (nvar,), f"{constraint.name}.rhs")
    if not np.isfinite(constraint.rhs_offset):
        raise ValueError(f"{constraint.name}.rhs_offset is not finite")
    # s = [rhs*x + d, A*x+a], represented by Aclarabel*x+s=b.
    block = np.vstack((-rhs[None, :], -A))
    rows.append(sparse.csc_matrix(block))
    bs.append(np.concatenate(([float(constraint.rhs_offset)], off)))
    cones.append(("soc", A.shape[0] + 1))


def _append_linear(rows: list[sparse.csc_matrix], bs: list[np.ndarray], cones: list[tuple[str, int]],
                   constraint: LinearConstraint, nvar: int) -> None:
    c = _matrix(np.asarray(constraint.coefficients), (nvar,), f"{constraint.name}.coefficients")
    if not np.isfinite(constraint.rhs):
        raise ValueError(f"{constraint.name}.rhs is not finite")
    if constraint.sense == "le":
        rows.append(sparse.csc_matrix(c[None, :]))
        bs.append(np.array([float(constraint.rhs)], dtype=np.float64))
        cones.append(("nonnegative", 1))
    elif constraint.sense == "eq":
        rows.append(sparse.csc_matrix(c[None, :]))
        bs.append(np.array([float(constraint.rhs)], dtype=np.float64))
        cones.append(("zero", 1))
    else:
        raise ValueError(f"{constraint.name}: sense must be 'le' or 'eq'")


def _validate_gram(value: np.ndarray, name: str, n: int) -> np.ndarray:
    return _matrix(np.asarray(value), (n, n), name)


def solve_fitseason_problem(
    *,
    energy_gram: np.ndarray,
    task_y_gram: np.ndarray | None = None,
    task_q_gram: np.ndarray | None = None,
    teacher_grams: Sequence[np.ndarray] | Mapping[int, np.ndarray] | None = None,
    mode: str = "FULL_RP2_A",
    task_weights: tuple[float, float, float] | None = None,
    energy_weight: float = 1e-2,
    detection: Iterable[DetectionConstraint] = (),
    soc_constraints: Iterable[SOCConstraint] = (),
    linear_constraints: Iterable[LinearConstraint] = (),
    sensor_null_fit: np.ndarray | None = None,
    sensor_null_eval: np.ndarray | None = None,
    energy_cap: float | None = None,
    solver_settings: object | None = None,
    postsolve_tolerance: float = 1e-7,
) -> SolveResult:
    """Solve one RP2-A conic problem and independently read back every gate.

    ``energy_gram`` is the already normalized E_F Gram from the v1.82 lock;
    ``energy_cap=1`` therefore enforces the locked RMS bound. A cap is a
    bound on ``||L_E z||`` (not its square or a temperature in Celsius).
    Independent representation, eval-carrier and max-absolute-value gates
    can be supplied as generic SOC/linear constraints; this numerical layer
    does not prove that the caller supplied every scientific gate.

    Only Clarabel's ``Solved`` status followed by the independent read-back
    checks returns coefficients. No infeasible certificate is a candidate.
    """
    if mode not in _MODES:
        raise ValueError(f"unknown RP2-A mode {mode!r}")
    if energy_weight != 1e-2:
        raise ValueError("v1.82 locks energy_weight at 1e-2")
    if not np.isfinite(postsolve_tolerance) or postsolve_tolerance <= 0:
        raise ValueError("postsolve_tolerance must be positive")
    e = np.asarray(energy_gram, dtype=np.float64)
    if e.ndim != 2 or not e.shape[0] or e.shape[0] != e.shape[1]:
        raise ValueError("energy_gram must be nonempty and square")
    d = e.shape[0]
    _validate_gram(e, "energy_gram", d)
    energy_factor, e_report = _psd_factor(e, "energy_gram")
    psd_reports = {"energy_gram": e_report}
    detection = tuple(detection)
    soc_constraints = tuple(soc_constraints)
    linear_constraints = tuple(linear_constraints)
    # Duplicate names could otherwise overwrite a failed read-back gate.
    names = [item.name for item in (*detection, *soc_constraints, *linear_constraints)]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("hard constraints require unique, nonempty names")
    active = mode in {"FULL_RP2_A", "SENSOR_NULL_A"}
    if mode == "SENSOR_NULL_A":
        if sensor_null_fit is None or sensor_null_eval is None:
            raise ValueError("SENSOR_NULL_A requires both fit and eval sensor maps")
    elif sensor_null_fit is not None or sensor_null_eval is not None:
        raise ValueError("sensor-null maps are only allowed in SENSOR_NULL_A")
    teacher_factors = []
    # Objective G = lambda_Y GY + lambda_Q GQ + lambda_E GE.
    gy = np.zeros((d, d), dtype=np.float64)
    gq = np.zeros((d, d), dtype=np.float64)
    teachers: list[np.ndarray] = []
    if active:
        if task_y_gram is None or task_q_gram is None or teacher_grams is None:
            raise ValueError(f"{mode} requires task_y_gram, task_q_gram and teacher_grams")
        gy = _validate_gram(task_y_gram, "task_y_gram", d)
        gq = _validate_gram(task_q_gram, "task_q_gram", d)
        _, psd_reports["task_y_gram"] = _psd_factor(gy, "task_y_gram")
        _, psd_reports["task_q_gram"] = _psd_factor(gq, "task_q_gram")
        if isinstance(teacher_grams, Mapping):
            if set(teacher_grams) != set(range(90, 95)):
                raise ValueError("teacher mapping must use the five locked seeds 90..94")
            teachers = [teacher_grams[seed] for seed in range(90, 95)]
        else:
            teachers = list(teacher_grams)
        if len(teachers) != 5:
            raise ValueError("RP2-A requires exactly five frozen teacher Grams")
        teachers = [_validate_gram(g, "teacher_gram", d) for g in teachers]
        for i, gram in enumerate(teachers):
            factor, report = _psd_factor(gram, f"teacher_gram[{i}]")
            teacher_factors.append(factor)
            psd_reports[f"teacher_{i}"] = report
    else:
        # A task-off run may retain artifacts in a caller's cache, but must not
        # silently use them: explicit presence is a configuration error.
        if teacher_grams is not None and len(teacher_grams):
            raise ValueError(f"{mode} cannot receive active teacher Grams")
        if task_y_gram is not None or task_q_gram is not None:
            raise ValueError(f"{mode} cannot receive inactive task Grams")
    locked_weights = (1.0, 1.0, 1.0) if active else (0.0, 0.0, 0.0)
    if task_weights is not None and tuple(task_weights) != locked_weights:
        raise ValueError(f"{mode} requires task_weights={locked_weights}")
    wy, wq, wj = locked_weights
    objective_gram = (wy * gy + wq * gq + float(energy_weight) * e)
    objective_gram = (objective_gram + objective_gram.T) / 2.0
    # x = [z,t] for active tasks, x=z for ablations. Clarabel uses 1/2 x'Px+q'x.
    extra = int(active)
    nvar = d + extra
    P = sparse.block_diag((sparse.csc_matrix(2.0 * objective_gram), sparse.csc_matrix((extra, extra))), format="csc")
    P = sparse.triu(P, format="csc")
    q = np.zeros(nvar, dtype=np.float64)
    if active:
        q[-1] = wj

    rows: list[sparse.csc_matrix] = []
    bs: list[np.ndarray] = []
    cones: list[tuple[str, int]] = []
    def extend_z_matrix(m: np.ndarray) -> np.ndarray:
        return np.pad(np.asarray(m, dtype=np.float64), ((0, 0), (0, int(active))))

    def extend_z_vector(v: np.ndarray) -> np.ndarray:
        return np.pad(np.asarray(v, dtype=np.float64), (0, int(active)))

    for item in detection:
        soc = item.as_soc()
        _append_soc(rows, bs, cones,
                    SOCConstraint(extend_z_matrix(soc.norm_matrix), soc.norm_offset,
                                  extend_z_vector(soc.rhs), soc.rhs_offset, soc.name), nvar)
        _append_linear(rows, bs, cones,
                       LinearConstraint(extend_z_vector(item.floor_constraint().coefficients),
                                        item.floor_constraint().rhs, "le", item.floor_constraint().name), nvar)
    for item in soc_constraints:
        _append_soc(rows, bs, cones,
                    SOCConstraint(extend_z_matrix(item.norm_matrix), item.norm_offset,
                                  extend_z_vector(item.rhs), item.rhs_offset, item.name), nvar)
    for item in linear_constraints:
        _append_linear(rows, bs, cones,
                       LinearConstraint(extend_z_vector(item.coefficients), item.rhs, item.sense, item.name), nvar)

    # Teacher epigraph: ||[2 Lz, t-1]|| <= t+1.
    for i, L in enumerate(teacher_factors if active else ()):
        nm = L.shape[0]
        A = np.zeros((nm + 2, nvar), dtype=np.float64)
        A[0, -1] = -1.0
        A[1:1 + nm, :d] = -2.0 * L
        A[-1, -1] = -1.0
        rows.append(sparse.csc_matrix(A))
        bs.append(np.r_[1.0, np.zeros(nm), -1.0].astype(np.float64))
        cones.append(("soc", nm + 2))
    if energy_cap is not None:
        cap = float(energy_cap)
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("energy cap must be positive")
        A = np.zeros((energy_factor.shape[0] + 1, nvar), dtype=np.float64)
        A[1:, :d] = -energy_factor
        rows.append(sparse.csc_matrix(A))
        bs.append(np.r_[cap, np.zeros(energy_factor.shape[0])].astype(np.float64))
        cones.append(("soc", energy_factor.shape[0] + 1))
    for label, mat in (("sensor_null_fit", sensor_null_fit), ("sensor_null_eval", sensor_null_eval)):
        if mat is not None:
            m = np.asarray(mat, dtype=np.float64)
            if m.ndim != 2 or m.shape[1] != d or not np.isfinite(m).all():
                raise ValueError(f"{label} must be finite with {d} columns")
            for row in m:
                _append_linear(rows, bs, cones,
                               LinearConstraint(extend_z_vector(row), 0.0, "eq", f"{label}_{len(rows)}"), nvar)

    if not rows:
        # Clarabel accepts a zero-row problem poorly; add a harmless t+1 >= 0.
        coeff = np.r_[np.zeros(d), -1.0] if active else np.zeros(d)
        rhs = 1.0 if active else 0.0
        _append_linear(rows, bs, cones, LinearConstraint(coeff, rhs, "le", "epigraph_floor"), nvar)
    A = sparse.vstack(rows, format="csc")
    b = np.concatenate(bs).astype(np.float64)
    try:
        import clarabel
    except Exception as exc:  # pragma: no cover - environment-dependent
        return SolveResult("BACKEND_UNAVAILABLE", False, metadata={"error": repr(exc)})
    settings = solver_settings if solver_settings is not None else clarabel.DefaultSettings()
    if solver_settings is None:
        settings.verbose = False
    native = []
    for typ, dim in cones:
        native.append({"soc": clarabel.SecondOrderConeT, "nonnegative": clarabel.NonnegativeConeT,
                       "zero": clarabel.ZeroConeT}[typ](dim))
    try:
        solver = clarabel.DefaultSolver(P, q, A, b, native, settings)
        sol = solver.solve()
    except Exception as exc:
        return SolveResult("SOLVER_ERROR", False, metadata={"error": repr(exc), "variable_dimension": nvar})
    status = str(sol.status)
    x = np.asarray(sol.x, dtype=np.float64) if getattr(sol, "x", None) is not None else None
    if x is None or x.shape != (nvar,) or not np.isfinite(x).all():
        return SolveResult(status, False, clarabel_status=status,
                           metadata={"variable_dimension": nvar, "cone_count": len(cones)})
    z, t = x[:d], (float(x[-1]) if active else None)
    violations: dict[str, float] = {}
    if active:
        for i, gram in enumerate(teachers):
            violations[f"teacher_{i}"] = float(z @ gram @ z - t)
    for item in detection:
        norm = np.linalg.norm(np.asarray(item.norm_matrix) @ z + item.norm_offset)
        score = float(np.asarray(item.score) @ z + item.score_offset)
        violations[f"{item.name}:soc"] = float(item.alpha * norm - score)
        violations[f"{item.name}:floor"] = float(item.floor - score)
    for item in soc_constraints:
        violations[item.name] = float(np.linalg.norm(item.norm_matrix @ z + item.norm_offset)
                                      - (item.rhs @ z + item.rhs_offset))
    if energy_cap is not None:
        violations["energy_cap"] = float(np.linalg.norm(energy_factor @ z) - energy_cap)
    for item in linear_constraints:
        val = float(item.coefficients @ z)
        violations[item.name] = (val - float(item.rhs)) if item.sense == "le" else abs(val - float(item.rhs))
    for label, mat in (("sensor_null_fit", sensor_null_fit), ("sensor_null_eval", sensor_null_eval)):
        if mat is not None:
            violations[label] = float(np.max(np.abs(np.asarray(mat) @ z)))
    max_violation = max([0.0] + list(violations.values()))
    accepted = status == _SOLVED and max_violation <= postsolve_tolerance
    result_status = status if status != _SOLVED or accepted else "POSTSOLVE_REJECTED"
    return SolveResult(result_status, accepted, z, t,
                       float(sol.obj_val) if np.isfinite(sol.obj_val) else None,
                       status, violations,
                       {"variable_dimension": nvar, "cone_count": len(cones),
                        "mode": mode, "teacher_count": len(teachers),
                        "psd_reports": psd_reports,
                        "max_violation": max_violation})


__all__ = ["SOCConstraint", "LinearConstraint", "DetectionConstraint", "SolveResult",
           "solve_fitseason_problem"]
