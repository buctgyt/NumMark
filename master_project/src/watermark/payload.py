"""80-bit payload, CRC-16, and repetition-3 coding."""

from __future__ import annotations

import numpy as np


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").astype(np.uint8)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    values = np.asarray(bits, dtype=np.uint8)
    if values.ndim != 1 or len(values) % 8:
        raise ValueError("Bit vector must be one-dimensional and byte-aligned")
    return np.packbits(values, bitorder="big").tobytes()


def make_payload(dataset_id: int) -> bytes:
    if not 0 <= dataset_id < 2**64:
        raise ValueError("Dataset ID must fit in 64 bits")
    identity = dataset_id.to_bytes(8, "big")
    return identity + crc16_ccitt_false(identity).to_bytes(2, "big")


def encode_payload(dataset_id: int, repetition: int = 3) -> tuple[np.ndarray, np.ndarray]:
    uncoded = bytes_to_bits(make_payload(dataset_id))
    coded = np.repeat(uncoded, repetition)
    return uncoded, coded


def bit_signs(bits: np.ndarray) -> np.ndarray:
    return 2 * np.asarray(bits, dtype=np.int8) - 1


def decode_scores(scores: np.ndarray, repetition: int = 3) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) % repetition:
        raise ValueError("Coded score length is incompatible with repetition factor")
    coded_bits = (scores > 0).astype(np.uint8)
    grouped = coded_bits.reshape(-1, repetition)
    uncoded_bits = (grouped.sum(axis=1) > repetition // 2).astype(np.uint8)
    payload = bits_to_bytes(uncoded_bits)
    identity, crc_bytes = payload[:8], payload[8:10]
    observed_crc = int.from_bytes(crc_bytes, "big")
    expected_crc = crc16_ccitt_false(identity)
    return {
        "coded_bits": coded_bits,
        "uncoded_bits": uncoded_bits,
        "dataset_id": int.from_bytes(identity, "big"),
        "dataset_id_hex": identity.hex(),
        "observed_crc_hex": f"{observed_crc:04x}",
        "expected_crc_hex": f"{expected_crc:04x}",
        "crc_pass": observed_crc == expected_crc,
    }

