"""Utilities specific to the frozen Original versus Watermarked A/B experiment."""

from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import scipy.linalg

from .data import matlab_vectorize
from .metrics import reconstruction_metrics


def load_authorized_ocean_matrix(path: str | Path, ocean_indices: np.ndarray,
                                 variable: str = "sst") -> np.ndarray:
    """Read either explicitly configured A/B branch without using Original-only guard."""
    with netCDF4.Dataset(Path(path)) as nc:
        var = nc.variables[variable]
        n_time = var.shape[0]
        matrix = np.empty((len(ocean_indices), n_time), dtype=np.float64)
        scale = float(getattr(var, "scale_factor", 1.0))
        offset = float(getattr(var, "add_offset", 0.0))
        var.set_auto_maskandscale(False)
        for t in range(n_time):
            decoded = np.asarray(var[t], dtype=np.float64) * scale + offset
            matrix[:, t] = matlab_vectorize(decoded)[ocean_indices]
    return matrix


def absolute_metrics(reconstruction_anomaly: np.ndarray, branch_mean: np.ndarray,
                     absolute_truth: np.ndarray) -> dict:
    reconstruction = reconstruction_anomaly + branch_mean[:, None]
    return reconstruction_metrics(reconstruction, absolute_truth)


def subspace_comparison(phi_a: np.ndarray, phi_b: np.ndarray, k: int) -> dict:
    cosines = np.clip(scipy.linalg.svdvals(phi_a[:, :k].T @ phi_b[:, :k]), -1.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    projector_distance = np.sqrt(max(0.0, 2.0 * k - 2.0 * np.square(cosines).sum()))
    return {
        "k": int(k),
        "min_principal_cosine": float(cosines.min()),
        "mean_principal_angle_degrees": float(angles.mean()),
        "max_principal_angle_degrees": float(angles.max()),
        "projector_frobenius_distance": float(projector_distance),
        "normalized_projector_distance": float(projector_distance / np.sqrt(2.0 * k)),
    }


def paired_summary(original: list[float], watermarked: list[float]) -> dict:
    import scipy.stats

    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(watermarked, dtype=np.float64)
    delta = b - a
    n = len(delta)
    std = float(delta.std(ddof=1)) if n > 1 else 0.0
    half_width = float(scipy.stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
    mean_delta = float(delta.mean())
    return {
        "n": n,
        "original": a.tolist(),
        "watermarked": b.tolist(),
        "paired_delta_watermarked_minus_original": delta.tolist(),
        "mean_original": float(a.mean()),
        "mean_watermarked": float(b.mean()),
        "mean_paired_delta": mean_delta,
        "std_paired_delta": std,
        "paired_delta_95ci": [mean_delta - half_width, mean_delta + half_width],
    }
