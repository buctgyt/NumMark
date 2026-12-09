"""HMAC-derived deterministic assignments, pair signs, and balanced PN carriers."""

from __future__ import annotations

import hashlib
import hmac
import struct

import numpy as np


DOMAIN = b"OISST-WATERMARK-V1"


def read_key(path: str) -> bytes:
    with open(path, "rb") as handle:
        data = handle.read().strip()
    if not data:
        raise ValueError("Secret key file is empty")
    try:
        decoded = bytes.fromhex(data.decode("ascii"))
        if len(decoded) >= 16:
            return decoded
    except (ValueError, UnicodeDecodeError):
        pass
    if len(data) < 16:
        raise ValueError("Secret key must contain at least 128 bits")
    return data


def hmac_digest(key: bytes, block_id: int, pair_id: int, bit_id: int) -> bytes:
    message = DOMAIN + struct.pack(">qqq", block_id, pair_id, bit_id)
    return hmac.new(key, message, hashlib.sha256).digest()


def deterministic_seed(key: bytes, block_id: int, pair_id: int, bit_id: int) -> int:
    return int.from_bytes(hmac_digest(key, block_id, pair_id, bit_id)[:16], "big")


def pair_sign(key: bytes, block_id: int, pair_id: int) -> int:
    return 1 if hmac_digest(key, block_id, pair_id, -2)[0] & 1 else -1


def spatial_partition(key: bytes, block_id: int, pair_id: int, n_points: int, n_bits: int) -> list[np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(deterministic_seed(key, block_id, pair_id, -1)))
    permutation = rng.permutation(n_points)
    return [part.astype(np.int64, copy=False) for part in np.array_split(permutation, n_bits)]


def balanced_pn(key: bytes, block_id: int, pair_id: int, bit_id: int, size: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(deterministic_seed(key, block_id, pair_id, bit_id)))
    signs = np.empty(size, dtype=np.int8)
    half = size // 2
    signs[:half] = -1
    signs[half:2 * half] = 1
    if size % 2:
        signs[-1] = 1 if rng.integers(0, 2) else -1
    rng.shuffle(signs)
    return signs


def carrier_vector(key: bytes, block_id: int, pair_id: int, n_points: int, n_bits: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    parts = spatial_partition(key, block_id, pair_id, n_points, n_bits)
    signs = [balanced_pn(key, block_id, pair_id, bit_id, len(part)) for bit_id, part in enumerate(parts)]
    return parts, signs

