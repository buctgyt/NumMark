"""Deterministic, column-sign-equivariant null-space gauge for diagnostics."""

from __future__ import annotations

import numpy as np
import scipy.linalg


def null_projector(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return pinv(B) and the symmetrized coefficient-space null projector."""
    matrix = np.asarray(b, dtype=np.float64)
    b_plus = scipy.linalg.pinv(matrix, check_finite=False)
    projector = np.eye(matrix.shape[1], dtype=np.float64) - b_plus @ matrix
    projector = 0.5 * (projector + projector.T)
    return b_plus, projector


def _column_anchor_signs(b: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Signs that transform equivariantly when columns of B change sign."""
    signs = np.ones(len(indices), dtype=np.float64)
    for position, index in enumerate(indices):
        column = b[:, index]
        anchor = int(np.argmax(np.abs(column)))  # first index is the deterministic tie rule
        if column[anchor] < 0.0:
            signs[position] = -1.0
    return signs


def canonical_null_basis(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct Zc from P_N using deterministic pivots and symmetric whitening.

    If B2 = B1 @ D for a diagonal +/-1 matrix D, this construction obeys
    Zc(B2) ~= D @ Zc(B1). Consequently Phi2=Phi1@D yields the same physical
    basis Phi@Zc and the same target coordinates without reading another branch.
    """
    matrix = np.asarray(b, dtype=np.float64)
    _, projector = null_projector(matrix)
    rank = int(np.linalg.matrix_rank(matrix))
    nullity = matrix.shape[1] - rank
    if nullity == 0:
        return np.empty((matrix.shape[1], 0)), projector, {
            "rank_B": rank, "nullity": 0, "pivot_indices": [], "anchor_rows": [],
        }

    _, _, pivots = scipy.linalg.qr(projector, mode="economic", pivoting=True,
                                    check_finite=False)
    selected = np.asarray(pivots[:nullity], dtype=np.int64)
    columns = projector[:, selected]
    basis, triangular = scipy.linalg.qr(columns, mode="economic", pivoting=False,
                                        check_finite=False)
    diagonal = np.diag(triangular)
    tolerance = np.finfo(np.float64).eps * max(columns.shape) * float(np.linalg.norm(columns, 2))
    if float(np.min(np.abs(diagonal))) <= tolerance:
        raise np.linalg.LinAlgError("Selected null-projector columns are numerically dependent")
    # Fix the otherwise arbitrary QR signs by requiring diag(R)>0.
    qr_signs = np.where(diagonal < 0.0, -1.0, 1.0)
    basis *= qr_signs[None, :]
    anchor_signs = _column_anchor_signs(matrix, selected)
    basis *= anchor_signs[None, :]
    anchor_rows = [int(np.argmax(np.abs(matrix[:, index]))) for index in selected]
    diagnostics = {
        "rank_B": rank, "nullity": nullity, "pivot_indices": selected.tolist(),
        "anchor_rows": anchor_rows, "minimum_absolute_R_diagonal": float(np.min(np.abs(diagonal))),
        "orthogonality_spectral_error": float(np.linalg.norm(
            basis.T @ basis - np.eye(nullity), ord=2
        )),
        "null_residual_spectral_norm": float(np.linalg.norm(matrix @ basis, ord=2)),
        "projector_reconstruction_spectral_error": float(np.linalg.norm(
            basis @ basis.T - projector, ord=2
        )),
    }
    return basis, projector, diagnostics
