"""Geometry-only lower bounds for the RP2-A detection cone.

The detector condition for one bit is ``gamma * ||v|| <= 1^T v/sqrt(n)``.
For a fixed host vector, :func:`cone_distance` gives the smallest Euclidean
perturbation that can satisfy this condition.  It does not depend on the
dictionary, POD basis, solver, or evaluation data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ConeDistance:
    """Distance of a host vector to ``a >= gamma*||x||``."""

    norm: float
    signed_sum: float
    count: int
    gamma: float
    axial: float
    radial: float
    distance: float
    inside: bool
    polar: bool


def cone_distance(norm: float, signed_sum: float, count: int, gamma: float = 0.05) -> ConeDistance:
    """Return the exact Euclidean distance to a circular second-order cone.

    ``signed_sum`` is the payload-signed detector sum.  The detector's
    normalized score is ``axial = signed_sum/sqrt(count)`` and ``radial`` is
    the norm of the orthogonal component.  The formula is the standard
    second-order-cone projection, including the zero (polar) case.
    """
    n = int(count)
    if n < 1:
        raise ValueError("count must be positive")
    h = float(norm)
    s = float(signed_sum)
    g = float(gamma)
    if not np.isfinite(h) or not np.isfinite(s) or h < 0:
        raise ValueError("norm and signed_sum must be finite with norm >= 0")
    if not 0 < g < 1:
        raise ValueError("gamma must be in (0,1)")
    axial = s / np.sqrt(n)
    radial_sq = max(0.0, h * h - axial * axial)
    radial = np.sqrt(radial_sq)
    inside = bool(axial >= g * h)
    polar = bool((not inside) and (g * axial + np.sqrt(1.0 - g * g) * radial <= 0.0))
    if inside:
        distance = 0.0
    elif polar:
        distance = h
    else:
        distance = max(0.0, g * radial - np.sqrt(1.0 - g * g) * axial)
    return ConeDistance(h, s, n, g, float(axial), float(radial), float(distance), inside, polar)


def physical_rms_lower_bound(distances: np.ndarray, n_points: int, n_weeks: int) -> float:
    """Convert disjoint paired detector distances to a weekly-field RMS bound.

    The V1 detector uses ``(week_1-week_2)/2``.  Therefore a full weekly field
    has squared norm at least twice the sum of the disjoint detector-vector
    squared norms.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("distances must be a finite nonnegative vector")
    denom = int(n_points) * int(n_weeks)
    if denom <= 0:
        raise ValueError("field dimensions must be positive")
    return float(np.sqrt(2.0 * float(d @ d) / denom))

