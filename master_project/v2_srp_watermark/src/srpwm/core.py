"""SRP-WM V2 carrier construction and implicit orthogonal projections."""

from __future__ import annotations

import numpy as np
import scipy.linalg

from watermark.carrier import carrier_vector, pair_sign
from watermark.data import temporal_blocks, week_pairs
from watermark.payload import bit_signs, encode_payload


def area_weight_vector(ocean_indices: np.ndarray, latitudes: np.ndarray,
                       longitude_count: int) -> np.ndarray:
    latitude_indices = np.asarray(ocean_indices, dtype=np.int64) // int(longitude_count)
    weights = np.cos(np.deg2rad(np.asarray(latitudes, dtype=np.float64)[latitude_indices]))
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("Invalid cosine latitude weights")
    return weights / np.linalg.norm(weights)


def build_spatial_basis(u_k: np.ndarray, area_weights: np.ndarray) -> np.ndarray:
    """orth([U_k, a]) without forming a spatial projector."""
    u = np.asarray(u_k, dtype=np.float64)
    a = np.asarray(area_weights, dtype=np.float64)
    residual = a - u @ (u.T @ a)
    norm = np.linalg.norm(residual)
    if norm <= np.finfo(np.float64).eps * np.sqrt(a.size):
        return u.copy()
    return np.column_stack((u, residual / norm))


def build_temporal_basis(v_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return W=J.T@V_k and orth(W), with J represented implicitly."""
    v = np.asarray(v_k, dtype=np.float64)
    if v.shape[0] % 2:
        raise ValueError("Paired-week basis requires an even number of snapshots")
    w = (v[0::2, :] - v[1::2, :]) / np.sqrt(2.0)
    q_tau = scipy.linalg.orth(w)
    return w, q_tau


def generate_raw_carrier(
    key: bytes,
    n_points: int,
    n_times: int,
    dataset_id: int,
    coded_bits: int,
    block_weeks: int,
    partial_min: int,
) -> np.ndarray:
    """Generate N x pair keyed carrier exactly from frozen V1 primitives."""
    _, coded = encode_payload(dataset_id)
    if len(coded) != coded_bits:
        raise ValueError("Configured coded-bit count differs from payload encoder")
    payload_signs = bit_signs(coded)
    blocks = temporal_blocks(n_times, block_weeks, partial_min)
    total_pairs = sum(len(week_pairs(block)) for block in blocks)
    if total_pairs * 2 != n_times:
        raise ValueError("All weeks must be covered by complete pairs")
    carrier = np.empty((n_points, total_pairs), dtype=np.int8)
    column = 0
    for block_id, block in enumerate(blocks):
        for pair_id, _ in enumerate(week_pairs(block)):
            parts, pn = carrier_vector(key, block_id, pair_id, n_points, coded_bits)
            q = pair_sign(key, block_id, pair_id)
            for bit_id, local_indices in enumerate(parts):
                carrier[local_indices, column] = (
                    pn[bit_id] * np.int8(payload_signs[bit_id] * q)
                )
            column += 1
    return carrier


def project_carrier(raw_carrier: np.ndarray, q_tau: np.ndarray,
                    q_spatial: np.ndarray) -> tuple[np.ndarray, dict]:
    """D0=P_s_perp[G P_tau_perp J.T], using no explicit projector matrices."""
    g = np.asarray(raw_carrier, dtype=np.float64)
    temporal_coefficients = g @ q_tau
    g1 = g - temporal_coefficients @ q_tau.T
    del temporal_coefficients
    n_points, n_pairs = g1.shape
    g2 = np.empty((n_points, 2 * n_pairs), dtype=np.float64)
    g2[:, 0::2] = g1 / np.sqrt(2.0)
    g2[:, 1::2] = -g1 / np.sqrt(2.0)
    del g1
    raw_energy = float(np.square(g2).sum())
    spatial_coefficients = q_spatial.T @ g2
    d0 = g2 - q_spatial @ spatial_coefficients
    retained_energy = float(np.square(d0).sum())
    return d0, {
        "raw_paired_carrier_energy": raw_energy,
        "projected_carrier_energy": retained_energy,
        "carrier_energy_retention_ratio": retained_energy / raw_energy,
        "carrier_norm_retention_ratio": np.sqrt(retained_energy / raw_energy),
    }
