from __future__ import annotations

import numpy as np
import scipy.linalg


def cpqr_sensors(phi_m: np.ndarray, sensor_count: int) -> np.ndarray:
    """Official sensorplacement.m: qr(phi_m(:,1:r)', 'vector'), first r pivots."""
    _, _, pivots = scipy.linalg.qr(
        phi_m[:, :sensor_count].T, mode="economic", pivoting=True,
        check_finite=False,
    )
    return np.asarray(pivots[:sensor_count], dtype=np.int64)

