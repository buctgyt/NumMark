"""Exact bit-level compression of the RP2 detection SOC construction.

The expanded V1 detection map for one coded bit is ``B_j x`` with
``x = [z, 1]`` and ``B_j = [A_j, r_j]``.  A thin factor ``R_j`` satisfying
``R_j.T @ R_j = B_j.T @ B_j`` preserves the Euclidean norm exactly.  The
linear detection margin is preserved by solving ``R_j.T beta_j =
m_j B_j.T 1``.  Consequently the expanded vector never needs to be a
Clarabel row block: the exact SOC is built from ``R_j x`` and ``beta_j``.

This module contains numerical helpers only.  It does not import Clarabel,
does not access source data, and does not generate a watermark candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection_soc import DetectionBitSpec, deterministic_sum, deterministic_vector_sum


@dataclass(frozen=True, slots=True)
class CompressedBit:
    """One exact compressed detection representation."""

    bit_id: int
    rank: int
    R: np.ndarray
    beta: np.ndarray
    gram: np.ndarray
    linear_sum: np.ndarray
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float


def augmented_gram_and_sum(a_map: np.ndarray, r_map: np.ndarray, *, chunk_rows: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate ``B.T @ B`` and ``B.T @ 1`` in a fixed row order.

    ``B`` is never allocated.  The fixed chunk loop makes accumulation order
    explicit and keeps the temporary below a few tens of MiB for the locked
    481-column map.
    """
    if a_map.ndim != 2 or a_map.shape[1] != 480 or a_map.dtype != np.dtype("float64"):
        raise TypeError("A_j must be a float64 matrix with 480 columns")
    if r_map.ndim != 1 or r_map.shape[0] != a_map.shape[0] or r_map.dtype != np.dtype("float64"):
        raise TypeError("r_j must be a float64 vector matching A_j rows")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    gram = np.zeros((481, 481), dtype=np.float64)
    linear_sum = np.zeros(481, dtype=np.float64)
    for start in range(0, a_map.shape[0], chunk_rows):
        stop = min(start + chunk_rows, a_map.shape[0])
        a_chunk = np.asarray(a_map[start:stop, :], dtype=np.float64)
        r_chunk = np.asarray(r_map[start:stop], dtype=np.float64)
        gram[:480, :480] += a_chunk.T @ a_chunk
        gram[:480, 480] += a_chunk.T @ r_chunk
        gram[480, :480] += r_chunk @ a_chunk
        gram[480, 480] += r_chunk @ r_chunk
        linear_sum[:480] += deterministic_sum(a_chunk)
        linear_sum[480] += deterministic_vector_sum(r_chunk)
    gram = (gram + gram.T) * np.float64(0.5)
    return gram, linear_sum


def compress_bit(a_map: np.ndarray, r_map: np.ndarray, spec: DetectionBitSpec, *, chunk_rows: int = 8192) -> CompressedBit:
    """Return an exact Cholesky compressed bit map.

    Rank reduction is deliberately not performed.  If the augmented map is
    not numerically positive definite, the caller must stop and record a
    formulation blocker rather than silently changing the cone dimension.
    """
    if a_map.shape != (spec.count, 480) or r_map.shape != (spec.count,):
        raise ValueError("Bit count and affine-map shape disagree")
    gram, linear_sum = augmented_gram_and_sum(a_map, r_map, chunk_rows=chunk_rows)
    eigenvalues = np.linalg.eigvalsh(gram)
    min_eigenvalue = float(eigenvalues[0])
    max_eigenvalue = float(eigenvalues[-1])
    if not np.isfinite(eigenvalues).all() or min_eigenvalue <= 0.0:
        raise np.linalg.LinAlgError(
            f"bit {spec.bit_id} augmented detection map is not positive definite: "
            f"min_eigenvalue={min_eigenvalue}"
        )
    lower = np.linalg.cholesky(gram)
    R = np.asarray(lower.T, dtype=np.float64)
    # beta.T R x = m * 1.T B x.  R.T beta = m * B.T 1.
    beta = np.asarray(np.linalg.solve(R.T, spec.payload_sign * linear_sum), dtype=np.float64)
    if not np.isfinite(R).all() or not np.isfinite(beta).all():
        raise FloatingPointError(f"bit {spec.bit_id} compressed map is non-finite")
    return CompressedBit(
        bit_id=spec.bit_id,
        rank=481,
        R=R,
        beta=beta,
        gram=gram,
        linear_sum=linear_sum,
        min_eigenvalue=min_eigenvalue,
        max_eigenvalue=max_eigenvalue,
        condition_number=max_eigenvalue / min_eigenvalue,
    )


def compressed_standard_block(comp: CompressedBit, spec: DetectionBitSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact reduced SOC-plus-floor block in Clarabel standard form.

    Rows are ``[beta.T y, alpha*y, beta.T y-floor]`` as slacks, where
    ``y = R[:, :480] z + R[:, 480]``.  The returned matrix is the negative
    affine coefficient map, matching ``A z + s = b``.
    """
    if comp.R.shape != (481, 481) or comp.beta.shape != (481,):
        raise ValueError("Compressed bit dimensions are not canonical")
    Rz = comp.R[:, :480]
    Rc = comp.R[:, 480]
    top = -np.asarray(comp.beta @ Rz, dtype=np.float64)
    norm_rows = -np.asarray(spec.alpha * Rz, dtype=np.float64)
    floor_row = top.copy()
    top_b = float(comp.beta @ Rc)
    b = np.concatenate((
        np.array([top_b], dtype=np.float64),
        spec.alpha * Rc,
        np.array([top_b - spec.floor], dtype=np.float64),
    ))
    block = np.vstack((top, norm_rows, floor_row)).astype(np.float64, copy=False)
    return block, b


def validate_compressed_bit(
    a_map: np.ndarray,
    r_map: np.ndarray,
    spec: DetectionBitSpec,
    comp: CompressedBit,
    *,
    seed: int = 70,
) -> dict:
    """Compare direct expanded and compressed norm/margin equations."""
    rng = np.random.Generator(np.random.PCG64(seed + spec.bit_id))
    max_norm_abs = 0.0
    max_margin_abs = 0.0
    max_soc_abs = 0.0
    max_norm_relative = 0.0
    max_margin_relative = 0.0
    factor_residual = float(np.linalg.norm(comp.R.T @ comp.R - comp.gram) / np.linalg.norm(comp.gram))
    margin_residual = float(np.linalg.norm(comp.R.T @ comp.beta - spec.payload_sign * comp.linear_sum)
                            / max(np.linalg.norm(comp.linear_sum), np.finfo(np.float64).tiny))
    if factor_residual > 1e-12 or margin_residual > 1e-12:
        raise ValueError("Compressed factor/margin identity is outside float64 tolerance")
    probes = []
    block, rhs = compressed_standard_block(comp, spec)
    max_standard_error = 0.0
    for probe_id, scale in enumerate((0.0, 1e-5, 1e-4, 1.0)):
        z = rng.normal(0.0, scale, 480).astype(np.float64)
        x = np.concatenate((z, np.array([1.0], dtype=np.float64)))
        v = np.asarray(a_map @ z + r_map, dtype=np.float64)
        y = np.asarray(comp.R @ x, dtype=np.float64)
        direct_norm = float(np.linalg.norm(v))
        compressed_norm = float(np.linalg.norm(y))
        direct_margin = float(spec.payload_sign * deterministic_vector_sum(v))
        compressed_margin = float(comp.beta @ y)
        norm_abs = abs(direct_norm - compressed_norm)
        margin_abs = abs(direct_margin - compressed_margin)
        soc_abs = abs(spec.alpha * direct_norm - direct_margin - (spec.alpha * compressed_norm - compressed_margin))
        max_norm_abs = max(max_norm_abs, norm_abs)
        max_margin_abs = max(max_margin_abs, margin_abs)
        max_soc_abs = max(max_soc_abs, soc_abs)
        norm_relative = norm_abs / max(direct_norm, np.finfo(np.float64).tiny)
        margin_relative = margin_abs / max(abs(direct_margin), np.finfo(np.float64).tiny)
        max_norm_relative = max(max_norm_relative, norm_relative)
        max_margin_relative = max(max_margin_relative, margin_relative)
        slack = rhs - block @ z
        expected = np.r_[compressed_margin, spec.alpha * y, compressed_margin - spec.floor]
        standard_error = float(np.max(np.abs(slack - expected)))
        max_standard_error = max(max_standard_error, standard_error)
        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(y))
                and norm_abs <= 2e-9 + 1e-12 * direct_norm
                and margin_abs <= 2e-9 + 1e-12 * abs(direct_margin)
                and soc_abs <= 4e-9 + 1e-12 * (spec.alpha * direct_norm + abs(direct_margin))
                and standard_error <= 2e-9 + 1e-12 * np.max(np.abs(expected))):
            raise ValueError(f"Compressed SOC equivalence failed for bit {spec.bit_id}")
        probes.append({
            "probe_id": probe_id,
            "scale": scale,
            "direct_norm": direct_norm,
            "compressed_norm": compressed_norm,
            "direct_margin": direct_margin,
            "compressed_margin": compressed_margin,
            "norm_abs_error": norm_abs,
            "margin_abs_error": margin_abs,
            "soc_residual_abs_error": soc_abs,
            "norm_relative_error": norm_relative,
            "margin_relative_error": margin_relative,
            "standard_form_max_abs_error": standard_error,
        })
    return {
        "status": "PASS",
        "max_norm_abs_error": max_norm_abs,
        "max_margin_abs_error": max_margin_abs,
        "max_soc_residual_abs_error": max_soc_abs,
        "max_norm_relative_error": max_norm_relative,
        "max_margin_relative_error": max_margin_relative,
        "factor_relative_frobenius_residual": factor_residual,
        "linear_margin_relative_residual": margin_residual,
        "max_standard_form_abs_error": max_standard_error,
        "probes": probes,
        "comparison": {
            "expanded": "v_j=A_j z+r_j; alpha_j*||v_j|| <= m_j*1.T*v_j",
            "compressed": "y_j=R_j[z;1]; alpha_j*||y_j|| <= beta_j.T*y_j",
            "identity": "R_j.T R_j=B_j.T B_j and R_j.T beta_j=m_j B_j.T 1",
        },
    }


__all__ = [
    "CompressedBit",
    "augmented_gram_and_sum",
    "compress_bit",
    "compressed_standard_block",
    "validate_compressed_bit",
]
