from __future__ import annotations

import numpy as np
import scipy.linalg


def exact_pod(train: np.ndarray, modes: int):
    """MATLAB svd(T_train,'econ') counterpart using exact LAPACK GESDD."""
    u, singular_values, _ = scipy.linalg.svd(
        np.asarray(train, dtype=np.float64), full_matrices=False,
        overwrite_a=False, check_finite=False, lapack_driver="gesdd",
    )
    energy = np.square(singular_values)
    explained = energy / energy.sum()
    return u[:, :modes], singular_values, explained, np.cumsum(explained)


def orthonormality_error(phi: np.ndarray) -> float:
    identity = np.eye(phi.shape[1], dtype=np.float64)
    return float(np.linalg.norm(phi.T @ phi - identity, ord=2))

