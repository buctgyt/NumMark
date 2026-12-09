"""Analysis-only helpers for the frozen V1 lambda sweep."""

from __future__ import annotations

from math import erf, sqrt
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from .carrier import carrier_vector, pair_sign
from .data import temporal_blocks, week_pairs
from .payload import bit_signs, decode_scores, encode_payload


def lambda_label(value: float) -> str:
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _confidence(z_score: float) -> float:
    cdf = 0.5 * (1.0 + erf(z_score / sqrt(2.0)))
    return float(max(0.0, 2.0 * cdf - 1.0))


def _decode_score_summary(scores: np.ndarray, expected_dataset_id: int) -> dict[str, Any]:
    expected_uncoded, expected_coded = encode_payload(expected_dataset_id)
    decoded = decode_scores(scores)
    coded_errors = int(np.count_nonzero(decoded["coded_bits"] != expected_coded))
    payload_errors = int(np.count_nonzero(decoded["uncoded_bits"] != expected_uncoded))
    matched = scores * bit_signs(expected_coded)
    standard_error = matched.std(ddof=1) / np.sqrt(len(expected_coded))
    z_score = float(matched.mean() / standard_error) if standard_error > 0 else 0.0
    return {
        "recovered_dataset_id_hex": decoded["dataset_id_hex"],
        "payload_match": bool(decoded["dataset_id"] == expected_dataset_id),
        "crc_pass": bool(decoded["crc_pass"]),
        "coded_bit_errors": coded_errors,
        "coded_ber": float(coded_errors / len(expected_coded)),
        "payload_bit_errors": payload_errors,
        "payload_ber": float(payload_errors / len(expected_uncoded)),
        "confidence_z": z_score,
        "confidence": _confidence(z_score),
        "mean_expected_signed_score": float(matched.mean()),
        "mean_abs_score": float(np.mean(np.abs(scores))),
    }


def detect_file_with_block_decoding(
    candidate_path: str | Path,
    key: bytes,
    ocean_idx: np.ndarray,
    expected_dataset_id: int,
    coded_bits: int = 240,
    block_weeks: int = 52,
    partial_min: int = 26,
    sst_name: str = "sst",
) -> dict[str, Any]:
    """Frozen detector formula plus per-block payload/CRC decoding."""
    with netCDF4.Dataset(candidate_path) as nc:
        var = nc.variables[sst_name]
        blocks = temporal_blocks(var.shape[0], block_weeks, partial_min)
        total_num = np.zeros(coded_bits, dtype=np.float64)
        total_energy = np.zeros(coded_bits, dtype=np.float64)
        total_counts = np.zeros(coded_bits, dtype=np.int64)
        per_block = []
        n_space = var.shape[1] * var.shape[2]
        for block_id, block in enumerate(blocks):
            numerator = np.zeros(coded_bits, dtype=np.float64)
            energy = np.zeros(coded_bits, dtype=np.float64)
            counts = np.zeros(coded_bits, dtype=np.int64)
            pairs = week_pairs(block)
            for pair_id, (t1, t2) in enumerate(pairs):
                first = np.asarray(var[t1], dtype=np.float64).reshape(n_space)[ocean_idx]
                second = np.asarray(var[t2], dtype=np.float64).reshape(n_space)[ocean_idx]
                difference = (first - second) * 0.5
                parts, carriers = carrier_vector(key, block_id, pair_id, len(ocean_idx), coded_bits)
                q = pair_sign(key, block_id, pair_id)
                for bit_id, local_indices in enumerate(parts):
                    host = difference[local_indices]
                    centered = host - host.mean()
                    carrier = carriers[bit_id].astype(np.float64) * q
                    numerator[bit_id] += float(np.dot(centered, carrier))
                    energy[bit_id] += float(np.dot(centered, centered))
                    counts[bit_id] += len(local_indices)
            valid = (energy > 0) & (counts > 0)
            scores = np.zeros(coded_bits, dtype=np.float64)
            scores[valid] = numerator[valid] / np.sqrt(energy[valid] * counts[valid])
            decoded = _decode_score_summary(scores, expected_dataset_id)
            decoded.update({
                "block_id": block_id,
                "weeks": int(len(block)),
                "pairs": int(len(pairs)),
                # Block success is payload recovery with a valid CRC. Coded-bit
                # errors may remain because repetition-3 is designed to correct them.
                "success": bool(decoded["crc_pass"] and decoded["payload_match"]),
            })
            per_block.append(decoded)
            total_num += numerator
            total_energy += energy
            total_counts += counts
    valid = (total_energy > 0) & (total_counts > 0)
    scores = np.zeros(coded_bits, dtype=np.float64)
    scores[valid] = total_num[valid] / np.sqrt(total_energy[valid] * total_counts[valid])
    result = _decode_score_summary(scores, expected_dataset_id)
    result.update({
        "detector": "blind_paired_difference_normalized_correlation_v1",
        "candidate": str(candidate_path),
        "blocks_used": len(blocks),
        "pairs_used": int(sum(len(week_pairs(block)) for block in blocks)),
        "per_bit_score": scores.tolist(),
        "per_block": per_block,
    })
    return result
