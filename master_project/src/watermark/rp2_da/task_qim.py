"""Task-aware dithered QIM primitives for the RP2 redesign.

The module only handles the small coefficient-space QIM problem.  It does
not read OISST values, train a model, choose a key, or decide a scientific
threshold.  A production caller supplies a fit-only field Gram ``E`` and a
fit-only task cost ``C``.  The returned directions are orthonormal in the
field-energy metric, so a QIM feature error has a direct physical-energy
interpretation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sym_psd(value: np.ndarray, name: str, *, positive: bool = False) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite square matrix")
    a = (a + a.T) / 2.0
    eig = np.linalg.eigvalsh(a)
    scale = max(1.0, float(np.max(np.abs(eig))))
    if eig[0] < -1e-10 * scale:
        raise ValueError(f"{name} is indefinite: minimum eigenvalue {eig[0]:.3g}")
    if positive and eig[0] <= 1e-12 * scale:
        raise ValueError(f"{name} must be positive definite")
    return a


def trace_normalize(value: np.ndarray, name: str = "matrix") -> np.ndarray:
    """Normalize a positive semidefinite cost without changing its directions."""
    a = _sym_psd(value, name)
    trace = float(np.trace(a))
    if not np.isfinite(trace) or trace <= 0:
        raise ValueError(f"{name} must have positive trace")
    return a / trace


def task_cost_matrix(
    energy_gram: np.ndarray,
    task_y_gram: np.ndarray,
    task_q_gram: np.ndarray,
    teacher_grams: list[np.ndarray] | tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(E, C)`` for the fit-only task-aware direction design.

    Each task term is trace-normalized before summation.  This prevents a
    choice of units or a large raw Gram from silently deciding the directions.
    The teacher term is the mean of the five registered teacher costs; the
    independent evaluation still reports the worst teacher and is the actual
    evidence for the robust claim.
    """
    e = _sym_psd(energy_gram, "energy_gram", positive=True)
    gy = trace_normalize(task_y_gram, "task_y_gram")
    gq = trace_normalize(task_q_gram, "task_q_gram")
    if len(teacher_grams) != 5:
        raise ValueError("the redesign requires the five registered teachers")
    tj = [trace_normalize(g, f"teacher_gram[{i}]") for i, g in enumerate(teacher_grams)]
    c = (gy + gq + sum(tj) / len(tj)) / 3.0
    return e, _sym_psd(c, "task_cost")


def task_aware_directions(
    energy_gram: np.ndarray,
    task_cost: np.ndarray,
    count: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose low-task-cost directions with ``W.T @ E @ W = I``.

    The generalized eigenproblem is solved by whitening the positive-definite
    energy Gram.  The lowest eigenvectors are the directions used by QIM.  A
    deterministic sign gauge (largest-magnitude entry positive) is applied so
    basis files are reproducible.  This is a construction rule, not a claim
    that the directions are sensor-null or that downstream equivalence is
    already proved.
    """
    e = _sym_psd(energy_gram, "energy_gram", positive=True)
    c = _sym_psd(task_cost, "task_cost")
    d = e.shape[0]
    if c.shape != (d, d) or not 1 <= count <= d:
        raise ValueError("task cost and direction count do not match")
    evals, vecs = np.linalg.eigh(e)
    if evals[0] <= 0:
        raise ValueError("energy Gram must be positive definite")
    invsqrt = (vecs * (1.0 / np.sqrt(evals))) @ vecs.T
    whitened = (invsqrt @ c @ invsqrt)
    values, vectors = np.linalg.eigh((whitened + whitened.T) / 2.0)
    order = np.argsort(values, kind="stable")[:count]
    w = invsqrt @ vectors[:, order]
    for col in range(w.shape[1]):
        pivot = int(np.argmax(np.abs(w[:, col])))
        if w[pivot, col] < 0:
            w[:, col] *= -1
    residual = np.linalg.norm(w.T @ e @ w - np.eye(count), ord=np.inf)
    if residual > 1e-8:
        raise ValueError(f"direction energy orthogonality failed: {residual:.3e}")
    return w.astype(np.float64, copy=False), values[order].astype(np.float64, copy=False)


@dataclass(frozen=True)
class QIMSpec:
    """Dithered two-coset QIM rule for one coded payload vector."""

    step: float
    dither: np.ndarray
    bit_count: int = 240

    def __post_init__(self) -> None:
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError("QIM step must be positive and finite")
        d = np.asarray(self.dither, dtype=np.float64)
        if d.shape != (self.bit_count,) or not np.isfinite(d).all():
            raise ValueError("dither must have one finite value per coded bit")
        if np.any(d < 0) or np.any(d >= self.step):
            raise ValueError("dither values must lie in [0, step)")


def _nearest_lattice(value: float, step: float, dither: float, bit: int) -> float:
    offset = dither + step * (0.5 * int(bit))
    index = np.floor((value - offset) / step + 0.5)
    return float(offset + step * index)


def qim_embed_features(features: np.ndarray, bits: np.ndarray, spec: QIMSpec) -> tuple[np.ndarray, np.ndarray]:
    """Quantize host features to the requested bit cosets.

    Returns ``(target, delta)``.  Every feature displacement is at most
    ``step/2`` apart from an exact floating-point tie, which is resolved
    deterministically by the floor rule.
    """
    x = np.asarray(features, dtype=np.float64)
    b = np.asarray(bits, dtype=np.uint8)
    if x.shape != (spec.bit_count,) or b.shape != x.shape or np.any(b > 1) or not np.isfinite(x).all():
        raise ValueError("features and bits must be finite vectors of bit_count")
    target = np.array([_nearest_lattice(float(x[i]), spec.step, float(spec.dither[i]), int(b[i]))
                       for i in range(spec.bit_count)], dtype=np.float64)
    return target, target - x


def qim_decode_features(features: np.ndarray, spec: QIMSpec) -> tuple[np.ndarray, np.ndarray]:
    """Blindly decode the nearest of the two dithered QIM cosets."""
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (spec.bit_count,) or not np.isfinite(x).all():
        raise ValueError("features must be a finite vector of bit_count")
    targets = np.empty((2, spec.bit_count), dtype=np.float64)
    residuals = np.empty((2, spec.bit_count), dtype=np.float64)
    for bit in (0, 1):
        for i in range(spec.bit_count):
            targets[bit, i] = _nearest_lattice(float(x[i]), spec.step, float(spec.dither[i]), bit)
            residuals[bit, i] = abs(x[i] - targets[bit, i])
    bits = np.argmin(residuals, axis=0).astype(np.uint8)
    confidence = np.abs(residuals[1] - residuals[0])
    return bits, confidence


def qim_embed_coefficients(
    coefficients: np.ndarray,
    energy_gram: np.ndarray,
    directions: np.ndarray,
    bits: np.ndarray,
    spec: QIMSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embed QIM in a fixed coefficient representation.

    ``directions`` must satisfy ``directions.T @ energy_gram @ directions = I``.
    The host coefficients are only used to compute the current feature point;
    no labels, task output, or evaluation score is involved.  Returns
    ``(watermarked_coefficients, target_features, feature_delta)``.
    """
    h = np.asarray(coefficients, dtype=np.float64)
    e = np.asarray(energy_gram, dtype=np.float64)
    w = np.asarray(directions, dtype=np.float64)
    if h.ndim != 1 or not np.isfinite(h).all():
        raise ValueError("coefficients must be a finite vector")
    if e.shape != (h.size, h.size) or not np.isfinite(e).all():
        raise ValueError("energy_gram must be a finite square matrix matching coefficients")
    if w.shape != (h.size, spec.bit_count) or not np.isfinite(w).all():
        raise ValueError("directions must have shape (coefficient_count, bit_count)")
    metric_residual = np.linalg.norm(w.T @ e @ w - np.eye(spec.bit_count), ord=np.inf)
    if metric_residual > 1e-7:
        raise ValueError(f"directions are not energy-orthonormal: {metric_residual:.3e}")
    features = w.T @ e @ h
    target, feature_delta = qim_embed_features(features, bits, spec)
    return h + w @ feature_delta, target, feature_delta


def qim_decode_coefficients(
    coefficients: np.ndarray,
    energy_gram: np.ndarray,
    directions: np.ndarray,
    spec: QIMSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode QIM from the same fixed coefficient representation."""
    h = np.asarray(coefficients, dtype=np.float64)
    e = np.asarray(energy_gram, dtype=np.float64)
    w = np.asarray(directions, dtype=np.float64)
    if h.ndim != 1 or e.shape != (h.size, h.size) or w.shape != (h.size, spec.bit_count):
        raise ValueError("coefficient, energy, and direction dimensions do not match")
    if not np.isfinite(h).all() or not np.isfinite(e).all() or not np.isfinite(w).all():
        raise ValueError("coefficient, energy, and directions must be finite")
    return qim_decode_features(w.T @ e @ h, spec)


def max_normalized_energy(step: float, bit_count: int = 240) -> float:
    """Worst-case normalized field energy for an E-orthonormal QIM basis."""
    if not np.isfinite(step) or step <= 0 or bit_count < 1:
        raise ValueError("step and bit_count must be positive")
    return float(bit_count * (step / 2.0) ** 2)


__all__ = [
    "QIMSpec", "max_normalized_energy", "qim_decode_coefficients", "qim_decode_features",
    "qim_embed_coefficients", "qim_embed_features",
    "task_aware_directions", "task_cost_matrix", "trace_normalize",
]
