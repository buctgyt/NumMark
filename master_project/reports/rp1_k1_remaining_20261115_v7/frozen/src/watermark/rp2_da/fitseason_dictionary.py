"""Fit-only RP2-A dictionary, isolated from the historical 832-pair operator.

D(z) = (I-Q_s Q_s.T) B(z) (I-Q_tau Q_tau.T) J.T.  The 480
columns comprise 240 coded carriers followed by their sensor-supported copies.
No SST values, teacher, solver, or evaluation logic are used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from ..carrier import carrier_vector, pair_sign
from ..payload import bit_signs, encode_payload

N = 44_219
CODED_BITS = 240
DIMENSION = 480
ORTHOGONALITY_TOLERANCE = 2e-10
_ARRAY_NAMES = (
    "Q_s", "Q_tau", "J", "sensor_indices", "carrier_offsets",
    "carrier_indices", "carrier_signs", "coded_signs",
)


def _payload_signs() -> np.ndarray:
    _, coded = encode_payload(0x4F49535354563231, repetition=3)
    signs = bit_signs(coded).astype(np.int8, copy=False)
    if signs.shape != (CODED_BITS,):
        raise ValueError("The locked payload did not produce 240 coded bits")
    return signs


def build_fitseason_carrier_table(
    key: bytes,
    pair_block_ids: np.ndarray,
    pair_local_ids: np.ndarray,
    *,
    n_points: int = N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build keyed carriers in bit/pair/native-partition order; never return key."""
    blocks, locals_ = np.asarray(pair_block_ids), np.asarray(pair_local_ids)
    if blocks.ndim != 1 or locals_.shape != blocks.shape or blocks.size < 1:
        raise ValueError("pair block/local IDs must be non-empty one-dimensional arrays")
    if not np.issubdtype(blocks.dtype, np.integer) or not np.issubdtype(locals_.dtype, np.integer):
        raise TypeError("pair identifiers must be integer arrays")
    if np.any(blocks < 0) or np.any(locals_ < 0) or np.any(locals_ >= 26):
        raise ValueError("pair IDs require nonnegative block and within-block ID 0..25")
    if np.unique(np.column_stack((blocks, locals_)), axis=0).shape[0] != blocks.size:
        raise ValueError("pair identities must be unique")
    if not isinstance(n_points, (int, np.integer)) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    n_pairs = int(blocks.size)
    if n_points * n_pairs > np.iinfo(np.uint32).max:
        raise ValueError("carrier support exceeds uint32 indexing capacity")
    index_parts: list[list[np.ndarray]] = [[] for _ in range(CODED_BITS)]
    sign_parts: list[list[np.ndarray]] = [[] for _ in range(CODED_BITS)]
    for pair_position, (block_id, local_id) in enumerate(zip(blocks, locals_)):
        parts, carriers = carrier_vector(key, int(block_id), int(local_id), n_points, CODED_BITS)
        q = np.int8(pair_sign(key, int(block_id), int(local_id)))
        for bit_id, (rows, pn) in enumerate(zip(parts, carriers)):
            flat = (rows * n_pairs + pair_position).astype(np.uint32, copy=False)
            index_parts[bit_id].append(flat)
            sign_parts[bit_id].append((pn * q).astype(np.int8, copy=False))
    counts = [sum(part.size for part in parts) for parts in index_parts]
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.uint64)
    indices = np.concatenate([np.concatenate(parts) for parts in index_parts]).astype(np.uint32)
    signs = np.concatenate([np.concatenate(parts) for parts in sign_parts]).astype(np.int8)
    return offsets, indices, signs, _payload_signs()


def _array(value: np.ndarray, name: str, dtype: str) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype != np.dtype(dtype):
        raise TypeError(f"{name} must be {dtype}")
    return value


def _orthonormal(value: np.ndarray, name: str) -> None:
    if value.ndim != 2 or value.shape[1] == 0 or value.shape[1] > value.shape[0]:
        raise ValueError(f"{name} must have non-empty orthonormal columns")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    residual = np.linalg.norm(value.T @ value - np.eye(value.shape[1]), ord="fro")
    if residual > ORTHOGONALITY_TOLERANCE:
        raise ValueError(f"{name} is not orthonormal: residual={residual:.3e}")


@dataclass(slots=True)
class FitSeasonDictionaryOperator:
    """Exact 480-column operator for either registered RP2-A time scope.

    ``allow_test_dimensions`` is an explicit escape hatch for small numerical
    tests.  Production construction always requires N=44219, Q_s=(N,301),
    100 distinct sensors and J=(1253,624) or (364,182).
    """
    Q_s: np.ndarray
    Q_tau: np.ndarray
    J: np.ndarray
    sensor_indices: np.ndarray
    carrier_offsets: np.ndarray
    carrier_indices: np.ndarray
    carrier_signs: np.ndarray
    coded_signs: np.ndarray
    n_points: int = N
    allow_test_dimensions: bool = False
    _sensor_mask: np.ndarray = field(init=False, repr=False)
    _positive_weeks: np.ndarray = field(init=False, repr=False)
    _negative_weeks: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("Q_s", "Q_tau", "J"):
            setattr(self, name, _array(getattr(self, name), name, "float64"))
        if not isinstance(self.n_points, (int, np.integer)) or self.n_points < 1:
            raise ValueError("n_points must be a positive integer")
        if self.Q_s.ndim != 2 or self.Q_s.shape[0] != self.n_points:
            raise ValueError("Q_s row count must equal n_points")
        if self.J.ndim != 2 or min(self.J.shape) < 1 or not np.isfinite(self.J).all():
            raise ValueError("J must be a finite non-empty (M,P) matrix")
        if self.Q_tau.ndim != 2 or self.Q_tau.shape[0] != self.n_pairs:
            raise ValueError("Q_tau rows must equal the pair count in J")
        if self.Q_tau.shape[1] > 26:
            raise ValueError("Option A seasonal rank q must be <= 26")
        self.sensor_indices = _array(self.sensor_indices, "sensor_indices", "int64")
        if self.sensor_indices.ndim != 1 or self.sensor_indices.size == 0:
            raise ValueError("sensor_indices must be a non-empty vector")
        if np.any(self.sensor_indices < 0) or np.any(self.sensor_indices >= self.n_points):
            raise ValueError("sensor_indices outside spatial support")
        if np.unique(self.sensor_indices).size != self.sensor_indices.size:
            raise ValueError("sensor_indices must be unique")
        if not self.allow_test_dimensions:
            if self.n_points != N or self.Q_s.shape != (N, 301) or self.sensor_indices.shape != (100,):
                raise ValueError("production spatial dimensions require N=44219, k+1=301, r=100")
            if self.J.shape not in ((1253, 624), (364, 182)):
                raise ValueError("production J requires fit (1253,624) or evaluation (364,182)")
            blocks = 24 if self.n_pairs == 624 else 7
            block_lift = self.Q_tau.reshape(blocks, 26, -1)
            if not np.allclose(block_lift, block_lift[0], atol=2e-12, rtol=0):
                raise ValueError("production Q_tau must repeat the frozen 26-row seasonal factor")
        _orthonormal(self.Q_s, "Q_s")
        _orthonormal(self.Q_tau, "Q_tau")
        # Every column is a disjoint, normalized antithetic adjacent pair.
        self._positive_weeks = np.argmax(self.J, axis=0)
        self._negative_weeks = np.argmin(self.J, axis=0)
        expected = np.zeros_like(self.J)
        columns = np.arange(self.n_pairs)
        expected[self._positive_weeks, columns] = 1.0 / np.sqrt(2.0)
        expected[self._negative_weeks, columns] = -1.0 / np.sqrt(2.0)
        used = np.concatenate((self._positive_weeks, self._negative_weeks))
        if not np.allclose(self.J, expected, atol=2e-15, rtol=0) or np.unique(used).size != 2 * self.n_pairs:
            raise ValueError("J must contain disjoint normalized antithetic pairs")
        if not np.array_equal(self._negative_weeks, self._positive_weeks + 1):
            raise ValueError("J pairs must use adjacent weeks in chronological order")
        if not self.allow_test_dimensions and not np.array_equal(self._positive_weeks, 2 * columns):
            raise ValueError("production J must match the locked consecutive pair schedule")
        self._sensor_mask = np.zeros(self.n_points, dtype=bool)
        self._sensor_mask[self.sensor_indices] = True
        for name, dtype in (("carrier_offsets", "uint64"), ("carrier_indices", "uint32"),
                            ("carrier_signs", "int8"), ("coded_signs", "int8")):
            setattr(self, name, _array(getattr(self, name), name, dtype))
        if self.carrier_offsets.shape != (CODED_BITS + 1,) or self.carrier_offsets[0] != 0:
            raise ValueError("carrier_offsets must have length 241 and start at zero")
        if np.any(self.carrier_offsets[:-1] > self.carrier_offsets[1:]):
            raise ValueError("carrier_offsets must be non-decreasing")
        if self.carrier_indices.ndim != 1 or self.carrier_indices.shape != self.carrier_signs.shape:
            raise ValueError("carrier index/sign table mismatch")
        count = self.n_points * self.n_pairs
        if self.carrier_indices.size != count or int(self.carrier_offsets[-1]) != count:
            raise ValueError("carrier table must cover every spatial-pair position")
        if np.any(self.carrier_indices >= count):
            raise ValueError("carrier index outside pair-field support")
        seen = np.zeros(count, dtype=bool)
        seen[self.carrier_indices] = True
        if not seen.all():
            raise ValueError("carrier positions must be unique and cover the support")
        if not np.all(np.isin(self.carrier_signs, (-1, 1))):
            raise ValueError("carrier_signs must be +/-1")
        if self.coded_signs.shape != (CODED_BITS,) or not np.all(np.isin(self.coded_signs, (-1, 1))):
            raise ValueError("coded_signs must contain 240 +/-1 values")

    @property
    def n_weeks(self) -> int:
        return int(self.J.shape[0])

    @property
    def n_pairs(self) -> int:
        return int(self.J.shape[1])

    def _validate_coefficients(self, z: np.ndarray) -> np.ndarray:
        value = _array(z, "coefficients", "float64")
        if value.shape != (DIMENSION,) or not np.isfinite(value).all():
            raise ValueError("coefficients must be a finite float64 vector of length 480")
        return value

    def _validate_field(self, x: np.ndarray, *, pair_field: bool = False) -> np.ndarray:
        value = _array(x, "field", "float64")
        expected = (self.n_points, self.n_pairs if pair_field else self.n_weeks)
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"field must be finite float64 with shape {expected}")
        return value

    def _project_pair_field(self, pair_field: np.ndarray) -> np.ndarray:
        pair_field = pair_field - (pair_field @ self.Q_tau) @ self.Q_tau.T
        return pair_field - self.Q_s @ (self.Q_s.T @ pair_field)

    def raw_pair(self, z: np.ndarray) -> np.ndarray:
        """Return unprojected B(z), with shape (N,P)."""
        coeffs = self._validate_coefficients(z)
        pair_field = np.zeros((self.n_points, self.n_pairs), dtype=np.float64)
        flat = pair_field.ravel()
        for bit in range(CODED_BITS):
            start, stop = map(int, self.carrier_offsets[bit:bit + 2])
            indices = self.carrier_indices[start:stop]
            selected = self._sensor_mask[indices // self.n_pairs]
            flat[indices] = (coeffs[bit] + coeffs[CODED_BITS + bit] * selected) * self.coded_signs[bit] * self.carrier_signs[start:stop]
        return pair_field

    def apply_pair(self, z: np.ndarray) -> np.ndarray:
        """Return the projected pair field before isometric temporal lift."""
        return self._project_pair_field(self.raw_pair(z))

    def _lift(self, pair_field: np.ndarray) -> np.ndarray:
        result = np.zeros((pair_field.shape[0], self.n_weeks), dtype=np.float64)
        result[:, self._positive_weeks] = pair_field / np.sqrt(2.0)
        result[:, self._negative_weeks] = -pair_field / np.sqrt(2.0)
        return result

    def apply(self, z: np.ndarray) -> np.ndarray:
        """Return D(z) with shape (N,M); all unpaired weeks are exactly zero."""
        return self._lift(self.apply_pair(z))

    def adjoint_pair(self, x: np.ndarray) -> np.ndarray:
        """Adjoint of apply_pair, without allocating a full N x M field."""
        projected = self._project_pair_field(self._validate_field(x, pair_field=True))
        flat = projected.ravel()
        result = np.zeros(DIMENSION, dtype=np.float64)
        for bit in range(CODED_BITS):
            start, stop = map(int, self.carrier_offsets[bit:bit + 2])
            indices, weights = self.carrier_indices[start:stop], self.carrier_signs[start:stop]
            values = flat[indices] * weights * self.coded_signs[bit]
            result[bit] = values.sum()
            result[CODED_BITS + bit] = values[self._sensor_mask[indices // self.n_pairs]].sum()
        return result

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        """Return the exact Frobenius adjoint D.T(x)."""
        value = self._validate_field(x)
        pairs = (value[:, self._positive_weeks] - value[:, self._negative_weeks]) / np.sqrt(2.0)
        return self.adjoint_pair(pairs)

    def sensor_delta(self, z: np.ndarray) -> np.ndarray:
        """Return S.T D(z) using one N x P field, with no N x M allocation."""
        raw = self.raw_pair(z)
        sensors = raw[self.sensor_indices] - self.Q_s[self.sensor_indices] @ (self.Q_s.T @ raw)
        sensors -= (sensors @ self.Q_tau) @ self.Q_tau.T
        return self._lift(sensors)

    def sensor_matrix(self) -> np.ndarray:
        """Return the exact (r,M,480) sensor map using sparse pair carriers.

        A single sparse N x 240 matrix per pair replaces constructing 480 full
        perturbation fields.  Only the sensor response tensor is retained.
        """
        owner = np.empty(self.n_points * self.n_pairs, dtype=np.uint8)
        weights = np.empty_like(owner, dtype=np.int8)
        for bit in range(CODED_BITS):
            start, stop = map(int, self.carrier_offsets[bit:bit + 2])
            indices = self.carrier_indices[start:stop]
            owner[indices] = bit
            weights[indices] = self.carrier_signs[start:stop] * self.coded_signs[bit]
        owner = owner.reshape(self.n_points, self.n_pairs)
        weights = weights.reshape(self.n_points, self.n_pairs)
        r = self.sensor_indices.size
        q_sensor = self.Q_s[self.sensor_indices]
        sensor_projector = np.eye(r) - q_sensor @ q_sensor.T
        pair_map = np.empty((r, self.n_pairs, DIMENSION), dtype=np.float64)
        pointers = np.arange(self.n_points + 1, dtype=np.int64)
        rows = np.arange(r)
        for pair in range(self.n_pairs):
            carrier = sparse.csr_matrix((weights[:, pair].astype(np.float64), owner[:, pair].astype(np.int32), pointers), shape=(self.n_points, CODED_BITS))
            spatial = np.asarray(carrier.T @ self.Q_s).T
            raw_sensor = np.zeros((r, CODED_BITS), dtype=np.float64)
            raw_sensor[rows, owner[self.sensor_indices, pair]] = weights[self.sensor_indices, pair]
            pair_map[:, pair, :CODED_BITS] = raw_sensor - q_sensor @ spatial
            pair_map[:, pair, CODED_BITS:] = sensor_projector @ raw_sensor
        # Right projection is applied after the spatial map; they commute.
        flat = pair_map.transpose(0, 2, 1).reshape(r * DIMENSION, self.n_pairs)
        flat -= (flat @ self.Q_tau) @ self.Q_tau.T
        pair_map = flat.reshape(r, DIMENSION, self.n_pairs).transpose(0, 2, 1)
        result = np.zeros((r, self.n_weeks, DIMENSION), dtype=np.float64)
        result[:, self._positive_weeks] = pair_map / np.sqrt(2.0)
        result[:, self._negative_weeks] = -pair_map / np.sqrt(2.0)
        return result

    @classmethod
    def from_npz(cls, path: Path, *, allow_test_dimensions: bool = False) -> "FitSeasonDictionaryOperator":
        """Load the self-contained private operator without reopening its key."""
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in _ARRAY_NAMES}
        return cls(**arrays, n_points=arrays["Q_s"].shape[0], allow_test_dimensions=allow_test_dimensions)

    @classmethod
    def from_table(cls, preparation: Path, table_path: Path, *, allow_test_dimensions: bool = False) -> "FitSeasonDictionaryOperator":
        """Load factors from a fit/eval preparation directory and private table."""
        preparation = Path(preparation)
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
                allow_test_dimensions=allow_test_dimensions,
            )


__all__ = ["FitSeasonDictionaryOperator", "build_fitseason_carrier_table", "CODED_BITS", "DIMENSION", "N"]
