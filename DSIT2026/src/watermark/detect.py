"""Strictly blind candidate-only paired-difference detector."""

from __future__ import annotations

from math import erf, sqrt
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from .carrier import carrier_vector, pair_sign
from .data import temporal_blocks, week_pairs
from .payload import bit_signs, decode_scores, encode_payload


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def detect_file(
    candidate_path: str | Path,
    key: bytes,
    ocean_idx: np.ndarray,
    expected_dataset_id: int,
    coded_bits: int = 240,
    block_weeks: int = 52,
    partial_min: int = 26,
    sst_name: str = "sst",
    max_blocks: int | None = None,
) -> dict[str, Any]:
    with netCDF4.Dataset(candidate_path) as nc:
        var = nc.variables[sst_name]
        blocks = temporal_blocks(var.shape[0], block_weeks, partial_min)
        selected_blocks = blocks if max_blocks is None else blocks[:max_blocks]
        numerators = np.zeros(coded_bits, dtype=np.float64)
        energy = np.zeros(coded_bits, dtype=np.float64)
        counts = np.zeros(coded_bits, dtype=np.int64)
        per_block: list[dict[str, Any]] = []
        n_space = var.shape[1] * var.shape[2]
        for block_id, block in enumerate(selected_blocks):
            block_num = np.zeros(coded_bits, dtype=np.float64)
            block_energy = np.zeros(coded_bits, dtype=np.float64)
            block_counts = np.zeros(coded_bits, dtype=np.int64)
            for pair_id, (t1, t2) in enumerate(week_pairs(block)):
                first = np.asarray(var[t1], dtype=np.float64).reshape(n_space)[ocean_idx]
                second = np.asarray(var[t2], dtype=np.float64).reshape(n_space)[ocean_idx]
                difference = (first - second) * 0.5
                parts, carriers = carrier_vector(key, block_id, pair_id, len(ocean_idx), coded_bits)
                q = pair_sign(key, block_id, pair_id)
                for bit_id, local_indices in enumerate(parts):
                    host = difference[local_indices]
                    centered = host - host.mean()
                    carrier = carriers[bit_id].astype(np.float64) * q
                    value = float(np.dot(centered, carrier))
                    block_num[bit_id] += value
                    block_energy[bit_id] += float(np.dot(centered, centered))
                    block_counts[bit_id] += len(local_indices)
            valid = (block_energy > 0) & (block_counts > 0)
            block_scores = np.zeros(coded_bits, dtype=np.float64)
            block_scores[valid] = block_num[valid] / np.sqrt(block_energy[valid] * block_counts[valid])
            expected_sign = bit_signs(encode_payload(expected_dataset_id)[1]).astype(np.float64)
            matched = block_scores * expected_sign
            denom = matched.std(ddof=1) / np.sqrt(coded_bits)
            z_score = float(matched.mean() / denom) if denom > 0 else 0.0
            per_block.append({
                "block_id": block_id,
                "weeks": int(len(block)),
                "pairs": int(len(week_pairs(block))),
                "mean_abs_score": float(np.mean(np.abs(block_scores))),
                "expected_match_z": z_score,
            })
            numerators += block_num
            energy += block_energy
            counts += block_counts
    valid = (energy > 0) & (counts > 0)
    scores = np.zeros(coded_bits, dtype=np.float64)
    scores[valid] = numerators[valid] / np.sqrt(energy[valid] * counts[valid])
    decoded = decode_scores(scores)
    expected_uncoded, expected_coded = encode_payload(expected_dataset_id)
    coded_errors = int(np.count_nonzero(decoded["coded_bits"] != expected_coded))
    uncoded_errors = int(np.count_nonzero(decoded["uncoded_bits"] != expected_uncoded))
    matched = scores * bit_signs(expected_coded)
    standard_error = matched.std(ddof=1) / np.sqrt(coded_bits)
    z_score = float(matched.mean() / standard_error) if standard_error > 0 else 0.0
    confidence = float(max(0.0, 2.0 * _normal_cdf(z_score) - 1.0))
    return {
        "detector": "blind_paired_difference_normalized_correlation_v1",
        "candidate": str(candidate_path),
        "blocks_used": len(selected_blocks),
        "pairs_used": int(sum(len(week_pairs(block)) for block in selected_blocks)),
        "recovered_dataset_id_hex": decoded["dataset_id_hex"],
        "expected_dataset_id_hex": f"{expected_dataset_id:016x}",
        "payload_match": decoded["dataset_id"] == expected_dataset_id,
        "crc_pass": bool(decoded["crc_pass"]),
        "observed_crc_hex": decoded["observed_crc_hex"],
        "expected_crc_for_recovered_id_hex": decoded["expected_crc_hex"],
        "coded_bit_errors": coded_errors,
        "coded_ber": coded_errors / coded_bits,
        "payload_bit_errors": uncoded_errors,
        "payload_ber": uncoded_errors / len(expected_uncoded),
        "confidence": confidence,
        "confidence_definition": "max(0, 2*Phi(expected_payload_match_z)-1)",
        "confidence_z": z_score,
        "mean_expected_signed_score": float(matched.mean()),
        "mean_abs_score": float(np.mean(np.abs(scores))),
        "per_bit_score": scores.tolist(),
        "per_block_score": per_block,
    }
