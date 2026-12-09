"""Memory-bounded block representation of the RP2 Clarabel conic problem.

Clarabel 0.11.1 accepts one global CSC matrix.  The exact detection lifting is
too large for that representation under the locked 64 GiB cell limit, so this
module keeps the mathematically identical row blocks independently addressable.
It contains no solver import and never turns the blocks into one global matrix.
"""

from __future__ import annotations

from dataclasses import dataclass


BYTES_PER_FLOAT64 = 8
DEFAULT_INDEX_BYTES = 8
GIB = 1024 ** 3


@dataclass(frozen=True, slots=True)
class RowBlock:
    block_id: str
    role: str
    rows: int
    columns: int
    nnz: int
    a_path: str
    b_path: str
    cone: dict
    row_offset: int
    source_sha256: dict


def csc_storage_bytes(*, rows: int, columns: int, nnz: int, index_bytes: int = DEFAULT_INDEX_BYTES) -> int:
    """Estimate a materialized CSC block, including data and index arrays."""
    if min(rows, columns, nnz, index_bytes) < 0:
        raise ValueError("CSC dimensions and index size must be non-negative")
    return int(nnz * BYTES_PER_FLOAT64 + nnz * index_bytes + (columns + 1) * index_bytes)


def dense_csc_value_bytes(nnz: int) -> int:
    return int(nnz * BYTES_PER_FLOAT64)


def build_cone_sequence(detection_blocks: list[RowBlock], rms: RowBlock, dominant: RowBlock) -> list[dict]:
    """Return Clarabel cone order matching the row-block order exactly."""
    cones: list[dict] = []
    for block in detection_blocks:
        cones.append({"type": "SecondOrderConeT", "dimension": block.cone["soc_dimension"],
                      "block_id": block.block_id, "role": "detection_margin"})
        cones.append({"type": "NonnegativeConeT", "dimension": 1,
                      "block_id": block.block_id, "role": "detection_nondegeneracy_floor"})
    cones.extend([
        {"type": "SecondOrderConeT", "dimension": rms.cone["dimension"],
         "block_id": rms.block_id, "role": "rms_physical_cap"},
        {"type": "SecondOrderConeT", "dimension": dominant.cone["dimension"],
         "block_id": dominant.block_id, "role": "dominant_order_trust_ball"},
    ])
    return cones


def resource_estimate(*, rows: int, columns: int, nnz: int, max_block_nnz: int,
                      total_b_rows: int, cap_bytes: int = 64 * GIB) -> dict:
    """Estimate direct-global and block-lifted memory without allocating A."""
    global_value = dense_csc_value_bytes(nnz)
    global_int64 = csc_storage_bytes(rows=rows, columns=columns, nnz=nnz, index_bytes=8)
    global_int32 = csc_storage_bytes(rows=rows, columns=columns, nnz=nnz, index_bytes=4)
    block_int64 = csc_storage_bytes(rows=rows, columns=columns,
                                    nnz=max_block_nnz, index_bytes=8)
    b_bytes = total_b_rows * BYTES_PER_FLOAT64
    # One block, its RHS, P/q, and bookkeeping are simultaneously live.  A
    # conservative 2x factor covers scipy sparse read-back and serialization.
    peak = 2 * block_int64 + b_bytes + columns * columns * BYTES_PER_FLOAT64
    return {
        "cap_bytes": cap_bytes,
        "cap_gib": cap_bytes / GIB,
        "direct_global_csc": {
            "value_bytes": global_value,
            "value_gib": global_value / GIB,
            "int32_index_bytes": global_int32,
            "int32_index_gib": global_int32 / GIB,
            "int64_index_bytes": global_int64,
            "int64_index_gib": global_int64 / GIB,
            "fits_locked_cap": global_int64 <= cap_bytes,
        },
        "block_lifted": {
            "largest_block_nnz": max_block_nnz,
            "largest_block_int64_csc_bytes": block_int64,
            "largest_block_int64_csc_gib": block_int64 / GIB,
            "global_b_bytes": b_bytes,
            "conservative_peak_bytes": peak,
            "conservative_peak_gib": peak / GIB,
            "fits_locked_cap": peak <= cap_bytes,
            "simultaneous_detection_blocks": 1,
        },
        "method": "exact row-block CSC; no global detection CSC materialization",
    }


__all__ = ["RowBlock", "build_cone_sequence", "csc_storage_bytes", "resource_estimate"]
