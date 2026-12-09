from __future__ import annotations

import numpy as np
import scipy.linalg


def build_kernel(phi: np.ndarray, sensor_indices: np.ndarray):
    b = phi[np.asarray(sensor_indices, dtype=np.int64), :]
    b_plus = scipy.linalg.pinv(b, check_finite=False)
    z = scipy.linalg.null_space(b)
    return b, b_plus, z


def kernel_diagnostics(b: np.ndarray, z: np.ndarray) -> dict:
    return {
        "B_rank": int(np.linalg.matrix_rank(b)),
        "null_dimension": int(z.shape[1]),
        "Z_orthonormality_spectral_error": float(np.linalg.norm(z.T @ z - np.eye(z.shape[1]), ord=2)) if z.shape[1] else 0.0,
        "B_Z_spectral_norm": float(np.linalg.norm(b @ z, ord=2)) if z.shape[1] else 0.0,
    }


def optimal_coordinates(phi: np.ndarray, z: np.ndarray, fields: np.ndarray) -> np.ndarray:
    return z.T @ (phi.T @ fields)

