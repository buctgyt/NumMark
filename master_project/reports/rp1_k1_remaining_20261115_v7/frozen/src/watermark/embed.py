"""Paired-week antithetic watermark embedding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from .carrier import carrier_vector, pair_sign
from .data import create_float_sst_copy, temporal_blocks, week_pairs
from .payload import bit_signs, encode_payload


def compute_sigma(path: str | Path, ocean_idx: np.ndarray, sst_name: str = "sst", chunk: int = 16) -> np.ndarray:
    """Sample standard deviation over time using float64 sufficient statistics."""
    total = np.zeros(len(ocean_idx), dtype=np.float64)
    total2 = np.zeros(len(ocean_idx), dtype=np.float64)
    count = 0
    with netCDF4.Dataset(path) as nc:
        var = nc.variables[sst_name]
        n_time = var.shape[0]
        for start in range(0, n_time, chunk):
            values = np.asarray(var[start:start + chunk], dtype=np.float64).reshape(-1, var.shape[1] * var.shape[2])[:, ocean_idx]
            total += values.sum(axis=0)
            total2 += np.square(values).sum(axis=0)
            count += values.shape[0]
    variance = np.maximum((total2 - total * total / count) / (count - 1), 0.0)
    return np.sqrt(variance)


def embed_file(
    original_path: str | Path,
    destination_path: str | Path,
    key: bytes,
    ocean_idx: np.ndarray,
    dataset_id: int,
    lam: float,
    max_abs_delta: float,
    block_weeks: int = 52,
    partial_min: int = 26,
    sst_name: str = "sst",
    compression_level: int = 4,
    max_blocks: int | None = None,
) -> dict[str, Any]:
    sigma = compute_sigma(original_path, ocean_idx, sst_name)
    alpha = np.minimum(lam * sigma, max_abs_delta).astype(np.float32)
    if not np.all(np.isfinite(alpha)) or np.any(alpha < 0):
        raise ValueError("Invalid alpha map")
    _, coded = encode_payload(dataset_id)
    signs = bit_signs(coded)
    create_float_sst_copy(original_path, destination_path, sst_name, compression_level)
    with netCDF4.Dataset(original_path) as size_source:
        n_times = size_source.dimensions["time"].size
    blocks = temporal_blocks(n_times, block_weeks, partial_min)
    selected_blocks = blocks if max_blocks is None else blocks[:max_blocks]
    pair_point_residual_max = 0.0
    pair_mean_error_max = 0.0
    pairs_embedded = 0
    with netCDF4.Dataset(original_path) as original, netCDF4.Dataset(destination_path, "r+") as watermarked:
        src = original.variables[sst_name]
        dst = watermarked.variables[sst_name]
        n_space = src.shape[1] * src.shape[2]
        for block_id, block in enumerate(selected_blocks):
            for pair_id, (t1, t2) in enumerate(week_pairs(block)):
                parts, carriers = carrier_vector(key, block_id, pair_id, len(ocean_idx), len(coded))
                q = pair_sign(key, block_id, pair_id)
                delta_ocean = np.empty(len(ocean_idx), dtype=np.float32)
                for bit_id, local_indices in enumerate(parts):
                    delta_ocean[local_indices] = (
                        alpha[local_indices]
                        * np.float32(signs[bit_id] * q)
                        * carriers[bit_id].astype(np.float32)
                    )
                first_original = np.asarray(src[t1], dtype=np.float32).reshape(n_space)
                second_original = np.asarray(src[t2], dtype=np.float32).reshape(n_space)
                first = first_original.copy()
                second = second_original.copy()
                first[ocean_idx] += delta_ocean
                second[ocean_idx] -= delta_ocean
                dst[t1] = first.reshape(src.shape[1:])
                dst[t2] = second.reshape(src.shape[1:])
                actual_first = first[ocean_idx] - first_original[ocean_idx]
                actual_second = second[ocean_idx] - second_original[ocean_idx]
                residual = actual_first + actual_second
                pair_point_residual_max = max(pair_point_residual_max, float(np.max(np.abs(residual))))
                pair_mean_error_max = max(pair_mean_error_max, float(abs(np.mean(residual, dtype=np.float64))))
                pairs_embedded += 1
    return {
        "lambda": lam,
        "max_abs_delta_config": max_abs_delta,
        "sigma_min": float(alpha.min() / lam) if lam else 0.0,
        "sigma_max": float(alpha.max() / lam) if lam and alpha.max() < max_abs_delta else float(sigma.max()),
        "alpha_min": float(alpha.min()),
        "alpha_max": float(alpha.max()),
        "blocks_total": len(blocks),
        "blocks_embedded": len(selected_blocks),
        "block_lengths": [int(len(block)) for block in blocks],
        "pairs_embedded": pairs_embedded,
        "pair_point_residual_max": pair_point_residual_max,
        "pair_spatial_mean_error_max": pair_mean_error_max,
    }
