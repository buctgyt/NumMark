"""Canonical RP2 numerical dictionary and factorized Frobenius operator.

This module is deliberately limited to dictionary realization.  It does not
build an objective, import a solver, embed a candidate, run the detector, or
evaluate a scientific endpoint.

The logical dictionary is represented by a keyed sparse carrier table and the
three frozen projection factors ``Q_s``, ``Q_tau`` and ``J``.  A full
``N x M`` perturbation is created only as the return value of ``apply``; no
collection of 480 full fields is retained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..carrier import carrier_vector, pair_sign
from ..payload import bit_signs, encode_payload


N = 44_219
M = 1_670
P = 832
CODED_BITS = 240
DIMENSION = 480
ORDERING_ID = "G_1..G_240_then_SST_G_1..SST_G_240"
DICTIONARY_ID = "RP2_DA_NUMERICAL_DICTIONARY_480_V1"
ZERO_TOLERANCE = 1e-12
DEPENDENCY_TOLERANCE = 1e-12
RANK_RULE = "480*eps_float64*max(sigma1,1)"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _require_float64(array: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(array)
    if value.dtype != np.dtype("float64"):
        raise TypeError(f"{name} must be float64")
    return value


def _payload_signs() -> np.ndarray:
    _, coded = encode_payload(0x4F49535354563231, repetition=3)
    signs = bit_signs(coded).astype(np.int8, copy=False)
    if signs.shape != (CODED_BITS,):
        raise ValueError("The locked payload did not produce 240 coded bits")
    return signs


def build_carrier_table(
    key: bytes,
    pair_block_ids: np.ndarray,
    pair_local_ids: np.ndarray,
    *,
    n_points: int = N,
    n_pairs: int = P,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the keyed V1-compatible sparse carrier table.

    Indices use C-order flattened ``(spatial, pair)`` positions.  Entries are
    ordered by logical coded bit, then global pair order, then the native
    keyed partition order.  The secret key is used only during construction
    and is not returned or serialized.
    """

    blocks = np.asarray(pair_block_ids)
    locals_ = np.asarray(pair_local_ids)
    if blocks.shape != (n_pairs,) or locals_.shape != (n_pairs,):
        raise ValueError("Canonical pair identity has the wrong shape")
    if not np.issubdtype(blocks.dtype, np.integer) or not np.issubdtype(locals_.dtype, np.integer):
        raise TypeError("Pair identifiers must be integer arrays")

    index_parts: list[list[np.ndarray]] = [[] for _ in range(CODED_BITS)]
    sign_parts: list[list[np.ndarray]] = [[] for _ in range(CODED_BITS)]
    for pair_position in range(n_pairs):
        block_id = int(blocks[pair_position])
        local_pair_id = int(locals_[pair_position])
        parts, carriers = carrier_vector(
            key, block_id, local_pair_id, n_points, CODED_BITS
        )
        q = np.int8(pair_sign(key, block_id, local_pair_id))
        for bit_id, (rows, pn) in enumerate(zip(parts, carriers)):
            rows = np.asarray(rows, dtype=np.int64)
            pn = np.asarray(pn, dtype=np.int8)
            if rows.ndim != 1 or pn.shape != rows.shape:
                raise ValueError("Native carrier partition shape mismatch")
            # C-order index for H[spatial, pair].  Each logical bit owns each
            # (spatial, pair) location exactly once.
            flat = (rows * n_pairs + pair_position).astype(np.uint32, copy=False)
            index_parts[bit_id].append(flat)
            sign_parts[bit_id].append((pn * q).astype(np.int8, copy=False))

    offsets = np.zeros(CODED_BITS + 1, dtype=np.uint64)
    index_chunks: list[np.ndarray] = []
    sign_chunks: list[np.ndarray] = []
    cursor = 0
    for bit_id in range(CODED_BITS):
        indices = np.concatenate(index_parts[bit_id]).astype(np.uint32, copy=False)
        signs = np.concatenate(sign_parts[bit_id]).astype(np.int8, copy=False)
        if indices.shape != signs.shape:
            raise ValueError("Carrier index/sign table mismatch")
        index_chunks.append(indices)
        sign_chunks.append(signs)
        cursor += int(indices.size)
        offsets[bit_id + 1] = cursor
    indices = np.concatenate(index_chunks).astype(np.uint32, copy=False)
    signs = np.concatenate(sign_chunks).astype(np.int8, copy=False)
    if indices.size != n_points * n_pairs:
        raise ValueError("Carrier table does not cover the canonical support")
    if not np.all(np.isin(signs, (-1, 1))):
        raise ValueError("Carrier signs must be exactly +/-1")
    return offsets, indices, signs, _payload_signs()


@dataclass(slots=True)
class CanonicalDictionaryOperator:
    """Factorized RP2 dictionary with a Frobenius adjoint."""

    Q_s: np.ndarray
    Q_tau: np.ndarray
    J: np.ndarray
    sensor_indices: np.ndarray
    carrier_offsets: np.ndarray
    carrier_indices: np.ndarray
    carrier_signs: np.ndarray
    coded_signs: np.ndarray
    _sensor_mask: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.Q_s = _require_float64(self.Q_s, "Q_s")
        self.Q_tau = _require_float64(self.Q_tau, "Q_tau")
        self.J = _require_float64(self.J, "J")
        if self.Q_s.shape != (N, 301):
            raise ValueError("Q_s must have shape (44219, 301)")
        if self.Q_tau.shape != (P, 300):
            raise ValueError("Q_tau must have shape (832, 300)")
        if self.J.shape != (M, P):
            raise ValueError("J must have shape (1670, 832)")
        if self.carrier_offsets.shape != (CODED_BITS + 1,):
            raise ValueError("Carrier offsets must have length 241")
        if self.carrier_indices.dtype != np.dtype("uint32"):
            raise TypeError("Carrier indices must be uint32")
        if self.carrier_signs.dtype != np.dtype("int8"):
            raise TypeError("Carrier signs must be int8")
        if self.carrier_indices.shape != self.carrier_signs.shape:
            raise ValueError("Carrier table index/sign mismatch")
        if self.carrier_offsets[-1] != self.carrier_indices.size:
            raise ValueError("Carrier offsets do not cover the table")
        self.sensor_indices = np.asarray(self.sensor_indices, dtype=np.int64)
        if self.sensor_indices.shape != (100,):
            raise ValueError("sensor_indices must have shape (100,)")
        if np.any(self.sensor_indices < 0) or np.any(self.sensor_indices >= N):
            raise ValueError("Sensor indices are outside the ocean support")
        self._sensor_mask = np.zeros(N, dtype=bool)
        self._sensor_mask[self.sensor_indices] = True
        self.coded_signs = np.asarray(self.coded_signs, dtype=np.int8)
        if self.coded_signs.shape != (CODED_BITS,) or not np.all(np.isin(self.coded_signs, (-1, 1))):
            raise ValueError("coded_signs must contain 240 +/-1 values")

    @classmethod
    def from_preparation(
        cls,
        preparation: Path,
        *,
        key: bytes,
    ) -> "CanonicalDictionaryOperator":
        preparation = Path(preparation)
        blocks = np.load(preparation / "pair_block_ids.npy", allow_pickle=False)
        locals_ = np.load(preparation / "pair_local_ids.npy", allow_pickle=False)
        offsets, indices, signs, coded = build_carrier_table(key, blocks, locals_)
        return cls(
            Q_s=np.load(preparation / "Q_s.npy", allow_pickle=False),
            Q_tau=np.load(preparation / "Q_tau.npy", allow_pickle=False),
            J=np.load(preparation / "J.npy", allow_pickle=False),
            sensor_indices=np.load(preparation / "sensor_indices.npy", allow_pickle=False),
            carrier_offsets=offsets,
            carrier_indices=indices,
            carrier_signs=signs,
            coded_signs=coded,
        )

    @classmethod
    def from_table(cls, preparation: Path, table_path: Path) -> "CanonicalDictionaryOperator":
        """Load a private carrier table without reopening key material."""

        preparation = Path(preparation)
        table_path = Path(table_path)
        with np.load(table_path, allow_pickle=False) as table:
            return cls(
                Q_s=np.load(preparation / "Q_s.npy", allow_pickle=False),
                Q_tau=np.load(preparation / "Q_tau.npy", allow_pickle=False),
                J=np.load(preparation / "J.npy", allow_pickle=False),
                sensor_indices=np.load(preparation / "sensor_indices.npy", allow_pickle=False),
                carrier_offsets=table["carrier_offsets"],
                carrier_indices=table["carrier_indices"],
                carrier_signs=table["carrier_signs"],
                coded_signs=table["coded_signs"],
            )

    @staticmethod
    def _validate_coefficients(z: np.ndarray) -> np.ndarray:
        value = np.asarray(z)
        if value.shape != (DIMENSION,) or value.dtype != np.dtype("float64"):
            raise TypeError("Dictionary coefficients must be a float64 vector of length 480")
        if not np.isfinite(value).all():
            raise ValueError("Dictionary coefficients must be finite")
        return value

    @staticmethod
    def _validate_field(x: np.ndarray) -> np.ndarray:
        value = np.asarray(x)
        if value.shape != (N, M) or value.dtype != np.dtype("float64"):
            raise TypeError("A dictionary field must have shape (44219, 1670) and dtype float64")
        if not np.isfinite(value).all():
            raise ValueError("Dictionary fields must be finite")
        return value

    def _project_pair_field(self, field: np.ndarray) -> np.ndarray:
        temporal = field @ self.Q_tau
        field -= temporal @ self.Q_tau.T
        spatial = self.Q_s.T @ field
        field -= self.Q_s @ spatial
        return field

    def apply(self, z: np.ndarray) -> np.ndarray:
        """Return ``Delta(z)`` with shape ``(N, M)`` in float64."""

        coeffs = self._validate_coefficients(z)
        pair_field = np.zeros((N, P), dtype=np.float64)
        flat = pair_field.ravel(order="C")
        for bit_id in range(CODED_BITS):
            start, stop = int(self.carrier_offsets[bit_id]), int(self.carrier_offsets[bit_id + 1])
            indices = self.carrier_indices[start:stop]
            values = coeffs[bit_id] * float(self.coded_signs[bit_id]) * self.carrier_signs[start:stop]
            flat[indices] += values
        for bit_id in range(CODED_BITS):
            coefficient = coeffs[CODED_BITS + bit_id]
            if coefficient == 0.0:
                continue
            start, stop = int(self.carrier_offsets[bit_id]), int(self.carrier_offsets[bit_id + 1])
            indices = self.carrier_indices[start:stop]
            rows = indices // P
            keep = self._sensor_mask[rows]
            values = coefficient * float(self.coded_signs[bit_id]) * self.carrier_signs[start:stop]
            flat[indices[keep]] += values[keep]
        projected = self._project_pair_field(pair_field)
        return projected @ self.J.T

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        """Return the Frobenius adjoint coefficients ``D.T x``."""

        field = self._validate_field(x)
        pair_field = field @ self.J
        pair_field = self._project_pair_field(pair_field)
        flat = pair_field.ravel(order="C")
        result = np.zeros(DIMENSION, dtype=np.float64)
        for bit_id in range(CODED_BITS):
            start, stop = int(self.carrier_offsets[bit_id]), int(self.carrier_offsets[bit_id + 1])
            indices = self.carrier_indices[start:stop]
            weights = self.carrier_signs[start:stop]
            result[bit_id] = float(self.coded_signs[bit_id]) * np.dot(flat[indices], weights)
            rows = indices // P
            keep = self._sensor_mask[rows]
            result[CODED_BITS + bit_id] = float(self.coded_signs[bit_id]) * np.dot(
                flat[indices[keep]], weights[keep]
            )
        return result


__all__ = [
    "CanonicalDictionaryOperator",
    "CODED_BITS",
    "DEPENDENCY_TOLERANCE",
    "DIMENSION",
    "DICTIONARY_ID",
    "M",
    "N",
    "ORDERING_ID",
    "P",
    "RANK_RULE",
    "ZERO_TOLERANCE",
    "build_carrier_table",
]
