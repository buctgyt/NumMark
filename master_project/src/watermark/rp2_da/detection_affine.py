"""Exact affine representation of the frozen V1 detection construction.

The canonical Phase 2 dictionary is linear in its 480 coefficients.  This
module applies the V1 paired-difference construction to that linear operator
without reopening key material or changing the native payload/sign rules:

* use the locked 832 ``pair_weeks`` schedule;
* take ``(first - second) / 2`` for every pair;
* partition each pair using the already materialized keyed carrier table;
* center each bit partition independently; and
* multiply by the table's keyed PN times pair sign.

The resulting vector is bit-major, global-pair-major, and native partition
order.  For a host ``T`` and ``Delta = G z`` it is exactly
``h(T + Delta) = r_detection + A_detection @ z`` up to float64 arithmetic.
The payload's coded bit sign is intentionally metadata only: the V1 detector
applies it when forming the payload-matched score, while the carrier table
already contains the V1 keyed pair sign and PN sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .numerical_dictionary import CODED_BITS, DIMENSION, M, N, P, CanonicalDictionaryOperator


@dataclass(frozen=True, slots=True)
class BitSlice:
    """One coded-bit slice in the concatenated affine vector."""

    bit_id: int
    start: int
    stop: int
    pairs: int
    per_pair_count: int

    @property
    def total_count(self) -> int:
        return self.stop - self.start


def bit_slices(operator: CanonicalDictionaryOperator) -> tuple[BitSlice, ...]:
    """Validate and describe the canonical carrier-table row layout."""

    offsets = np.asarray(operator.carrier_offsets)
    if offsets.shape != (CODED_BITS + 1,) or offsets.dtype != np.dtype("uint64"):
        raise TypeError("carrier_offsets must be uint64 with length 241")
    if offsets[0] != 0:
        raise ValueError("carrier_offsets must start at zero")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Every coded bit must have a nonempty carrier slice")
    slices: list[BitSlice] = []
    for bit_id in range(CODED_BITS):
        start = int(offsets[bit_id])
        stop = int(offsets[bit_id + 1])
        length = stop - start
        if length % P:
            raise ValueError(f"Carrier slice {bit_id} is not pair-major")
        slices.append(BitSlice(bit_id, start, stop, P, length // P))
    return tuple(slices)


def _validate_pair_weeks(pair_weeks: np.ndarray) -> np.ndarray:
    pairs = np.asarray(pair_weeks)
    if pairs.shape != (P, 2) or pairs.dtype != np.dtype("int64"):
        raise TypeError("pair_weeks must be int64 with shape (832, 2)")
    if np.any(pairs < 0) or np.any(pairs >= M):
        raise ValueError("pair_weeks contains an out-of-support week")
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("A V1 pair must contain two distinct weeks")
    return pairs


def _validate_pair_field(pair_field: np.ndarray) -> np.ndarray:
    value = np.asarray(pair_field)
    if value.shape != (N, P) or value.dtype != np.dtype("float64"):
        raise TypeError("pair_field must be float64 with shape (44219, 832)")
    if not np.isfinite(value).all():
        raise ValueError("pair_field contains non-finite values")
    return value


def paired_difference(field: np.ndarray, pair_weeks: np.ndarray) -> np.ndarray:
    """Return the locked V1 pair differences in global-pair order."""

    value = np.asarray(field)
    if value.shape != (N, M) or value.dtype != np.dtype("float64"):
        raise TypeError("field must be float64 with shape (44219, 1670)")
    if not np.isfinite(value).all():
        raise ValueError("field contains non-finite values")
    pairs = _validate_pair_weeks(pair_weeks)
    # The temporary is one pair field only.  It is deliberately constructed by
    # the same subtraction/scale expression as the V1 detector.
    return 0.5 * (value[:, pairs[:, 0]] - value[:, pairs[:, 1]])


def transform_pair_field(
    pair_field: np.ndarray,
    operator: CanonicalDictionaryOperator,
    slices: Iterable[BitSlice] | None = None,
) -> np.ndarray:
    """Apply V1 centering and keyed carrier signs to a pair field.

    Output rows are bit-major, then global pair, then the native keyed
    partition order.  This is the construction-side ``h`` vector, before the
    detector's nonlinear score normalization and payload sign matching.
    """

    pair = _validate_pair_field(pair_field)
    described = tuple(slices) if slices is not None else bit_slices(operator)
    output = np.empty(int(operator.carrier_offsets[-1]), dtype=np.float64)
    flat = pair.ravel(order="C")
    for item in described:
        indices = operator.carrier_indices[item.start:item.stop]
        signs = operator.carrier_signs[item.start:item.stop]
        selected = flat[indices].astype(np.float64, copy=True).reshape(P, item.per_pair_count)
        # V1 centers every keyed bit partition separately for each pair.
        selected -= selected.mean(axis=1, dtype=np.float64)[:, None]
        selected *= signs.reshape(P, item.per_pair_count)
        output[item.start:item.stop] = selected.ravel(order="C")
    if not np.isfinite(output).all():
        raise ValueError("Transformed detection vector contains non-finite values")
    return output


def direct_detection_vector(
    host: np.ndarray,
    delta: np.ndarray,
    pair_weeks: np.ndarray,
    operator: CanonicalDictionaryOperator,
    slices: Iterable[BitSlice] | None = None,
) -> np.ndarray:
    """Evaluate ``h(T + Delta)`` directly in the float64 construction path."""

    host_value = np.asarray(host)
    delta_value = np.asarray(delta)
    if host_value.shape != (N, M) or host_value.dtype != np.dtype("float64"):
        raise TypeError("host must be float64 with shape (44219, 1670)")
    if delta_value.shape != (N, M) or delta_value.dtype != np.dtype("float64"):
        raise TypeError("delta must be float64 with shape (44219, 1670)")
    if not np.isfinite(host_value).all() or not np.isfinite(delta_value).all():
        raise ValueError("host and delta must be finite")
    pairs = _validate_pair_weeks(pair_weeks)
    # Keep the expression explicit: this is the direct detector input, not a
    # linearized approximation or a post-construction detector gate.
    pair = 0.5 * (
        (host_value[:, pairs[:, 0]] + delta_value[:, pairs[:, 0]])
        - (host_value[:, pairs[:, 1]] + delta_value[:, pairs[:, 1]])
    )
    return transform_pair_field(pair, operator, slices)


def affine_dimensions(operator: CanonicalDictionaryOperator) -> tuple[int, int]:
    """Return the exact concatenated map dimensions ``(rows, columns)``."""

    described = bit_slices(operator)
    return int(operator.carrier_offsets[-1]), DIMENSION


__all__ = [
    "BitSlice",
    "affine_dimensions",
    "bit_slices",
    "direct_detection_vector",
    "paired_difference",
    "transform_pair_field",
]
