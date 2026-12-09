from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CommonEvaluator:
    """RQ3 evaluator using the locked Original-train reference center.

    This wrapper is intentionally independent of ``sdeim.metrics``.  The native
    metric remains unchanged; this class supplies the benchmark denominator and
    weekly sufficient statistics required by v1.45.
    """

    epsilon_multiplier: float = 1e-12

    def evaluate(
        self,
        reconstruction: np.ndarray,
        truth: np.ndarray,
        original_train: np.ndarray,
    ) -> dict[str, Any]:
        reconstruction = np.asarray(reconstruction, dtype=np.float64)
        truth = np.asarray(truth, dtype=np.float64)
        original_train = np.asarray(original_train, dtype=np.float64)
        if reconstruction.ndim != 2 or truth.ndim != 2 or original_train.ndim != 2:
            raise ValueError("reconstruction, truth, and original_train must be 2-D point x time arrays")
        if reconstruction.shape != truth.shape:
            raise ValueError(f"reconstruction/truth shape mismatch: {reconstruction.shape} != {truth.shape}")
        if reconstruction.shape[0] != original_train.shape[0]:
            raise ValueError("Original train and scoring arrays must have the same spatial dimension")
        if not (np.isfinite(reconstruction).all() and np.isfinite(truth).all() and np.isfinite(original_train).all()):
            raise ValueError("non-finite values are not accepted by the common evaluator")

        reference_center = original_train.mean(axis=1, dtype=np.float64)
        train_anomaly = original_train - reference_center[:, None]
        epsilon_ref = self.epsilon_multiplier * max(
            1.0,
            float(np.sqrt(np.mean(np.sum(train_anomaly * train_anomaly, axis=0)))),
        )
        error = reconstruction - truth
        truth_anomaly = truth - reference_center[:, None]
        sse = np.sum(error * error, axis=0, dtype=np.float64)
        sae = np.sum(np.abs(error), axis=0, dtype=np.float64)
        l2_error = np.sqrt(sse)
        raw_denominator = np.sqrt(np.sum(truth_anomaly * truth_anomaly, axis=0, dtype=np.float64))
        denominator = np.maximum(raw_denominator, epsilon_ref)
        weekly_relative_error = l2_error / denominator
        point_count, week_count = error.shape
        return {
            "schema_version": "rq3_common_metrics_v1.46",
            "shape": {"ocean_points": int(point_count), "weeks": int(week_count)},
            "reference": {
                "center": "original_train_mean",
                "epsilon_rule": "1e-12 * max(1, rms_training_spatial_anomaly_norm)",
                "epsilon_ref": float(epsilon_ref),
                "clamped_week_count": int(np.count_nonzero(raw_denominator <= epsilon_ref)),
            },
            "rmse": float(np.sqrt(np.sum(sse, dtype=np.float64) / (point_count * week_count))),
            "mae": float(np.sum(sae, dtype=np.float64) / (point_count * week_count)),
            "mean_relative_error": float(np.mean(weekly_relative_error)),
            "weekly_sufficient_statistics": {
                "sse": sse.tolist(),
                "sae": sae.tolist(),
                "l2_error": l2_error.tolist(),
                "raw_reference_denominator": raw_denominator.tolist(),
                "reference_denominator": denominator.tolist(),
                "relative_error": weekly_relative_error.tolist(),
            },
            "native_metric_modified": False,
        }


def evaluate_common(reconstruction: np.ndarray, truth: np.ndarray, original_train: np.ndarray) -> dict[str, Any]:
    return CommonEvaluator().evaluate(reconstruction, truth, original_train)
