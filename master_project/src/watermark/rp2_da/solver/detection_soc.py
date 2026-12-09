r"""Exact construction-level detection SOC blocks.

The detection affine artifact stores the already carrier-signed vector

    v_j(z) = A_j z + r_j = c_j \odot H_j(T + Gz),

where ``c_j`` is the V1 balanced-PN times pair-sign vector.  Therefore the
locked constraint ``m_j c_j.T H_j >= alpha_j ||H_j||`` is represented with
``beta_j = m_j * ones`` as ``alpha_j ||v_j|| <= beta_j.T v_j``.  Payload sign
is applied exactly once; no surrogate or random map is used.

The emitted block uses Clarabel's standard form ``A z + s = b``.  Its slack is
``[beta.T v, alpha*v]`` in a SOC, followed by one nonnegative floor slack for
the closed non-degeneracy condition.  The strict norm test remains a required
post-solve read-back gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


ETA = 0.05
NONDEGENERACY_SCALE = 1.0e-12


@dataclass(frozen=True, slots=True)
class DetectionBitSpec:
    bit_id: int
    start: int
    stop: int
    count: int
    payload_sign: int

    @property
    def alpha(self) -> float:
        return ETA * float(np.sqrt(self.count))

    @property
    def epsilon(self) -> float:
        return NONDEGENERACY_SCALE * float(np.sqrt(self.count))

    @property
    def floor(self) -> float:
        return self.alpha * self.epsilon


def bit_specs(bit_metadata: dict) -> tuple[DetectionBitSpec, ...]:
    """Load and validate the immutable bit slices and payload signs."""
    if bit_metadata.get("bit_count") != 240 or bit_metadata.get("coefficient_dimension") != 480:
        raise ValueError("Detection bit metadata dimensions are not canonical")
    if bit_metadata.get("dtype") != "float64":
        raise TypeError("Detection affine precision must be float64")
    signs = bit_metadata.get("coded_signs")
    slices = bit_metadata.get("bit_slices")
    if not isinstance(signs, list) or len(signs) != 240 or not all(int(x) in (-1, 1) for x in signs):
        raise ValueError("The payload coded signs are missing or invalid")
    if not isinstance(slices, list) or len(slices) != 240:
        raise ValueError("The detection bit slices are missing")
    result = []
    expected = 0
    for bit_id, item in enumerate(slices):
        start, stop = int(item["start"]), int(item["stop"])
        count = int(item["total_count"])
        if int(item["bit_id"]) != bit_id or start != expected or stop <= start or stop - start != count:
            raise ValueError("Detection bit slices are not contiguous and canonical")
        if int(item["pairs"]) != 832 or int(item["per_pair_count"]) * 832 != count:
            raise ValueError("Detection bit count does not match the locked pair schedule")
        result.append(DetectionBitSpec(bit_id, start, stop, count, int(signs[bit_id])))
        expected = stop
    if expected != int(bit_metadata.get("total_rows", -1)):
        raise ValueError("Detection slice total does not match metadata")
    if sum(spec.payload_sign == 1 for spec in result) != 120:
        raise ValueError("The locked payload must have 120 positive and 120 negative coded signs")
    return tuple(result)


def deterministic_sum(values: np.ndarray, *, chunk_rows: int = 8192) -> np.ndarray:
    """Sum rows in a fixed order, preserving float64 deterministic semantics."""
    if values.ndim != 2 or values.dtype != np.dtype("float64"):
        raise TypeError("Detection map chunks must be a float64 matrix")
    result = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, values.shape[0], chunk_rows):
        result += np.sum(values[start:start + chunk_rows], axis=0, dtype=np.float64)
    return result


def deterministic_vector_sum(values: np.ndarray, *, chunk_rows: int = 8192) -> float:
    if values.ndim != 1 or values.dtype != np.dtype("float64"):
        raise TypeError("Detection offsets must be a float64 vector")
    total = np.float64(0.0)
    for start in range(0, values.shape[0], chunk_rows):
        total += np.sum(values[start:start + chunk_rows], dtype=np.float64)
    return float(total)


def affine_soc_parameters(a_map: np.ndarray, r_map: np.ndarray, spec: DetectionBitSpec):
    """Return the exact top row, lower scale, RHS and floor row coefficients.

    The returned map is represented as a row block with rows:
    ``[SOC scalar, alpha * v, nondegeneracy floor]``.
    """
    if a_map.shape != (spec.count, 480) or a_map.dtype != np.dtype("float64"):
        raise TypeError("A_j has the wrong shape or precision")
    if r_map.shape != (spec.count,) or r_map.dtype != np.dtype("float64"):
        raise TypeError("r_j has the wrong shape or precision")
    signed_sum_a = deterministic_sum(a_map)
    signed_sum_r = deterministic_vector_sum(r_map)
    top = -float(spec.payload_sign) * signed_sum_a
    floor_row = top.copy()
    b = np.concatenate((
        np.array([float(spec.payload_sign) * signed_sum_r], dtype=np.float64),
        spec.alpha * r_map,
        np.array([float(spec.payload_sign) * signed_sum_r - spec.floor], dtype=np.float64),
    ))
    return top, floor_row, b


def build_dense_value_csc(a_map: np.ndarray, r_map: np.ndarray, spec: DetectionBitSpec):
    """Build one exact CSC block without a dense full-map copy.

    Each column has rows ``0`` (SOC scalar), ``1..n`` (scaled norm vector),
    and ``n+1`` (linear floor), so at most one column-sized temporary is held.
    """
    if a_map.shape != (spec.count, 480) or r_map.shape != (spec.count,):
        raise ValueError("Detection affine slice shape mismatch")
    top, floor_row, b = affine_soc_parameters(a_map, r_map, spec)
    rows = spec.count + 2
    stride = rows
    nnz = rows * 480
    data = np.empty(nnz, dtype=np.float64)
    indices = np.empty(nnz, dtype=np.int32)
    indptr = np.arange(0, nnz + 1, stride, dtype=np.int64)
    row_sequence = np.arange(rows, dtype=np.int32)
    for column in range(480):
        begin = column * stride
        end = begin + stride
        data[begin] = top[column]
        data[begin + 1:begin + 1 + spec.count] = -spec.alpha * a_map[:, column]
        data[end - 1] = floor_row[column]
        indices[begin:end] = row_sequence
    matrix = sparse.csc_matrix((data, indices, indptr), shape=(rows, 480))
    matrix.sort_indices()
    if matrix.dtype != np.dtype("float64") or matrix.shape != (rows, 480):
        raise RuntimeError("Detection SOC CSC block read-back shape/precision failed")
    return matrix, b, {
        "type": "SecondOrderConeT",
        "dimension": spec.count + 1,
        "floor_cone": {"type": "NonnegativeConeT", "dimension": 1},
        "A_shape": [rows, 480],
        "A_nnz": int(matrix.nnz),
        "b_shape": [rows],
        "dtype": "float64",
        "format": "csc",
        "standard_form": "A z + s = b; s_SOC in SOC, s_floor in R_+",
        "slack_rows": "[m_j*sum(v_j), alpha_j*v_j, m_j*sum(v_j)-alpha_j*epsilon_j]",
        "coefficient_dimension": 480,
        "equality_rows": 0,
    }


def validate_block_affine(a_map, r_map, spec, matrix, b, *, seed=70):
    """Check exact source-map and saved-Cone affine equations for probes."""
    rng = np.random.Generator(np.random.PCG64(seed + spec.bit_id))
    reports = []
    for probe_id, scale in enumerate((0.0, 1e-5, 1e-4)):
        z = rng.normal(0.0, scale, 480).astype(np.float64)
        v = r_map + a_map @ z
        source_expected = np.concatenate((
            np.array([spec.payload_sign * deterministic_vector_sum(v)], dtype=np.float64),
            spec.alpha * v,
            np.array([spec.payload_sign * deterministic_vector_sum(v) - spec.floor], dtype=np.float64),
        ))
        saved_slack = b - matrix @ z
        error = float(np.max(np.abs(saved_slack - source_expected)))
        norm = float(np.linalg.norm(v))
        score_side = float(spec.payload_sign * deterministic_vector_sum(v))
        margin_side = float(spec.alpha * norm)
        reports.append({"probe_id": probe_id, "scale": scale, "finite": bool(np.isfinite(z).all()),
                        "max_saved_affine_error": error, "h_norm": norm,
                        "signed_numerator": score_side, "margin_rhs": margin_side,
                        "floor_slack": score_side - spec.floor})
        if error > 2e-11:
            raise ValueError(f"Detection SOC affine read-back failed for bit {spec.bit_id}")
    return reports
