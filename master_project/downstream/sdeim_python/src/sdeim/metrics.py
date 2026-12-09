from __future__ import annotations

import numpy as np


def reconstruction_metrics(reconstruction: np.ndarray, truth: np.ndarray, histogram_bins: int = 200) -> dict:
    error = np.asarray(reconstruction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    weekly = np.linalg.norm(error, axis=0) / np.linalg.norm(truth, axis=0)
    absolute = np.abs(error)
    counts, edges = np.histogram(error, bins=histogram_bins)
    return {
        "mean_relative_error": float(weekly.mean()),
        "max_relative_error": float(weekly.max()),
        "weekly_relative_error": weekly.tolist(),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(absolute.mean()),
        "within_1c_ratio": float(np.mean(absolute <= 1.0)),
        "pointwise_error_histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
    }

