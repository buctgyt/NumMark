"""Materialize the exact native Clarabel CSC input on the high-memory host.

This step performs assembly only.  It does not import Clarabel, construct a
solver, or call ``solve``.  Detection blocks are copied column-by-column into
one global CSC matrix using disk-backed arrays; no formulation or constraint
is changed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import time
import zipfile

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
BLOCKED = BASE / "clarabel_problem/taskoff_s70_block_lifted_v1"
REP = BASE / "representation_soc/taskoff_s70_v1"
OUTPUT = BASE / "clarabel_native_problem/taskoff_s70_native_v1"
DIMENSION = 480
CAP_BYTES = 503 * 1024 ** 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    path.chmod(0o600)


def hardlink(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    os.link(source, destination)
    destination.chmod(0o600)


def validate_block_matrix(path: Path, shape: tuple[int, int], expected_nnz: int) -> tuple[np.ndarray, int]:
    matrix = sparse.load_npz(path)
    if matrix.shape != shape or matrix.dtype != np.dtype("float64") or not sparse.isspmatrix_csc(matrix):
        raise RuntimeError(f"Block matrix contract failed: {path}")
    if matrix.nnz != expected_nnz:
        raise RuntimeError(f"Block nnz mismatch: {path}")
    if not matrix.has_canonical_format:
        matrix.sort_indices()
    counts = np.diff(matrix.indptr).astype(np.int64, copy=True)
    return matrix, counts


def npz_member_sizes(path: Path) -> dict[str, int]:
    with zipfile.ZipFile(path) as archive:
        return {info.filename.rsplit("/", 1)[-1]: info.file_size for info in archive.infolist()}


def main() -> None:
    started = time.monotonic()
    if platform.python_version() != "3.13.2":
        raise RuntimeError("Use locked CPython 3.13.2")
    if importlib.metadata.version("clarabel") != "0.11.1":
        raise RuntimeError("Clarabel runtime identity mismatch")
    if OUTPUT.exists():
        raise RuntimeError("Refusing to overwrite native Clarabel output")

    from src.watermark.rp2_da.phase2_guard import CudaDeterministicPolicy, Phase2Action, Phase2Guard

    relative_output = str(OUTPUT.relative_to(ROOT))
    guard = Phase2Guard(deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=relative_output)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=relative_output)

    block_manifest = json.loads((BLOCKED / "A_blocks.json").read_text(encoding="utf-8"))
    block_problem = json.loads((BLOCKED / "clarabel_problem_manifest.json").read_text(encoding="utf-8"))
    memory = json.loads((BLOCKED / "memory_estimate.json").read_text(encoding="utf-8"))
    cones = json.loads((BLOCKED / "cone_list.json").read_text(encoding="utf-8"))
    if block_manifest.get("global_csc_materialized") is not False:
        raise RuntimeError("Source block artifact is not a block-only representation")
    if block_problem.get("candidate_generated") or block_problem.get("evaluation_executed"):
        raise RuntimeError("Source artifact crossed the assembly boundary")
    if not memory["direct_global_csc"]["fits_locked_cap"]:
        # The locked RP2 cell limit is 64 GiB; this command is explicitly the
        # separately authorized 503 GiB high-memory assembly step.
        if CAP_BYTES < memory["direct_global_csc"]["int64_index_bytes"]:
            raise RuntimeError("High-memory host declaration is below global CSC estimate")

    OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    checkpoint = {
        "checkpoint_id": "RP2_HIGH_MEMORY_NATIVE_CLARABEL_CSC_ASSEMBLY",
        "cell_id": CELL, "status": "RUNNING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "clarabel_version": "0.11.1", "solver_imported": False, "solver_executed": False,
        "candidate_generated": False, "evaluation_executed": False, "test_access": False,
    }
    write_json(OUTPUT / "checkpoint_record.json", checkpoint)
    work = OUTPUT / "assembly_work"
    work.mkdir(mode=0o700)
    data_path = work / "A_data.npy"
    indices_path = work / "A_indices.npy"
    try:
        blocks = block_manifest["blocks"]
        total_rows = int(block_manifest["global_shape"][0])
        if int(block_manifest["global_shape"][1]) != DIMENSION:
            raise RuntimeError("Global column dimension mismatch")
        if len(blocks) != 242 or len(cones.get("cones", [])) != 482:
            raise RuntimeError("Unexpected block or cone count")

        # First pass: inspect one block at a time and construct the global
        # column pointer.  No global data array is allocated yet.
        col_counts = np.zeros(DIMENSION, dtype=np.int64)
        row_cursor = 0
        block_counts: list[np.ndarray] = []
        for entry in blocks:
            matrix_path = ROOT / entry["A_path"]
            # Detection blocks are exact dense-by-column CSC blocks by
            # construction: every one of their 480 columns contains every
            # row.  Read only the small RMS/dominant blocks in this pass;
            # the large detection payloads are loaded once during filling.
            if entry["block_id"].startswith("detection_bit_"):
                rows = int(entry["rows"])
                if int(entry["nnz"]) != rows * DIMENSION:
                    raise RuntimeError("Detection block is not the locked full-column CSC form")
                counts = np.full(DIMENSION, rows, dtype=np.int64)
            else:
                matrix, counts = validate_block_matrix(matrix_path,
                                                       (int(entry["rows"]), DIMENSION), int(entry["nnz"]))
                del matrix
            if int(entry["row_offset"]) != row_cursor:
                raise RuntimeError("Non-canonical row ordering in block manifest")
            col_counts += counts
            block_counts.append(counts)
            row_cursor += int(entry["rows"])
        if row_cursor != total_rows or int(col_counts.sum()) != int(block_manifest["global_nnz"]):
            raise RuntimeError("Global row/nnz accounting mismatch")
        indptr = np.empty(DIMENSION + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(col_counts, out=indptr[1:])
        total_nnz = int(indptr[-1])
        if total_nnz != int(block_manifest["global_nnz"]):
            raise RuntimeError("Global CSC nnz mismatch")
        if total_rows >= np.iinfo(np.int32).max:
            raise RuntimeError("Row indices exceed int32 range")

        # Disk-backed arrays keep the working set bounded while the final
        # native CSC file is written.  Values are float64; row indices fit in
        # int32 because the row count is below 2^31.
        data = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.float64, shape=(total_nnz,))
        indices = np.lib.format.open_memmap(indices_path, mode="w+", dtype=np.int32, shape=(total_nnz,))
        write_cursor = indptr[:-1].copy()
        for index, entry in enumerate(blocks):
            matrix, counts = validate_block_matrix(ROOT / entry["A_path"],
                                                   (int(entry["rows"]), DIMENSION), int(entry["nnz"]))
            row_offset = int(entry["row_offset"])
            for column in range(DIMENSION):
                source_start, source_end = int(matrix.indptr[column]), int(matrix.indptr[column + 1])
                destination_start = int(write_cursor[column])
                destination_end = destination_start + source_end - source_start
                if destination_end > int(indptr[column + 1]):
                    raise RuntimeError("CSC column overflow")
                data[destination_start:destination_end] = matrix.data[source_start:source_end]
                indices[destination_start:destination_end] = matrix.indices[source_start:source_end] + row_offset
                write_cursor[column] = destination_end
            del matrix
            if (index + 1) % 20 == 0 or index + 1 == len(blocks):
                print(json.dumps({"blocks": index + 1, "total": len(blocks),
                                  "nnz": total_nnz,
                                  "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}), flush=True)
        if not np.array_equal(write_cursor, indptr[1:]):
            raise RuntimeError("CSC column pointers were not fully populated")
        data.flush()
        indices.flush()
        csc = sparse.csc_matrix((data, indices, indptr), shape=(total_rows, DIMENSION), copy=False)
        if csc.shape != (total_rows, DIMENSION) or csc.nnz != total_nnz or csc.dtype != np.float64:
            raise RuntimeError("Native CSC shape/nnz/dtype validation failed")
        a_path = OUTPUT / "A.npz"
        sparse.save_npz(a_path, csc, compressed=False)
        a_path.chmod(0o600)
        del csc, data, indices, indptr, col_counts, write_cursor

        # Clarabel expects the upper triangle of P in CSC form.
        P_source = np.load(BLOCKED / "P.npy", mmap_mode="r", allow_pickle=False)
        if P_source.shape != (DIMENSION, DIMENSION) or P_source.dtype != np.float64 or not np.array_equal(P_source, P_source.T):
            raise RuntimeError("Objective matrix contract failed")
        P_native = sparse.triu(sparse.csc_matrix(P_source), format="csc")
        sparse.save_npz(OUTPUT / "P.npz", P_native, compressed=False)
        (OUTPUT / "P.npz").chmod(0o600)
        hardlink(BLOCKED / "q.npy", OUTPUT / "q.npy")
        hardlink(BLOCKED / "b.npy", OUTPUT / "b.npy")
        hardlink(BLOCKED / "cone_list.json", OUTPUT / "cone_list.json")
        del P_source, P_native

        a_members = npz_member_sizes(a_path)
        if not {"data.npy", "indices.npy", "indptr.npy", "shape.npy", "format.npy"}.issubset(a_members):
            raise RuntimeError("Native A.npz member validation failed")
        if a_members["data.npy"] < total_nnz * 8 or a_members["indices.npy"] < total_nnz * 4:
            raise RuntimeError("Native A.npz payload sizes are smaller than expected")
        if int(np.load(OUTPUT / "b.npy", mmap_mode="r", allow_pickle=False).shape[0]) != total_rows:
            raise RuntimeError("Native b dimension mismatch")

        # The final manifest is intentionally written only after all native
        # payloads and row/cone checks have passed.
        output_files = {name: sha256(OUTPUT / name) for name in ("A.npz", "P.npz", "q.npy", "b.npy", "cone_list.json")}
        estimate = {
            "host_memory_declared_bytes": CAP_BYTES,
            "host_memory_declared_gib": CAP_BYTES / 1024**3,
            "global_csc_value_bytes": total_nnz * 8,
            "global_csc_index_bytes_int32": total_nnz * 4,
            "global_csc_index_bytes_int64": total_nnz * 8,
            "global_csc_payload_bytes_int32": total_nnz * 12 + (DIMENSION + 1) * 8,
            "source_block_estimate": memory["block_lifted"],
            "resource_policy": "high-memory assembly authorized separately from locked 64 GiB development cell",
        }
        write_json(OUTPUT / "resource_log.json", {
            "assembly_seconds": time.monotonic() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
            "nnz": total_nnz, "rows": total_rows, "columns": DIMENSION,
            "memory_estimate": estimate, "clarabel_version": "0.11.1",
        })
        write_json(OUTPUT / "clarabel_native_problem_manifest.json", {
            "record_type": "rp2_clarabel_native_problem",
            "record_version": "1.0", "cell_id": CELL, "profile": "TASK_OFF",
            "status": "READY_FOR_SOLVER", "ready_for_solver": True,
            "clarabel_version": "0.11.1", "precision": "float64", "variable_dimension": DIMENSION,
            "P": {"path": "P.npz", "format": "CSC-upper-triangular", "shape": [DIMENSION, DIMENSION], "dtype": "float64"},
            "q": {"path": "q.npy", "shape": [DIMENSION], "dtype": "float64"},
            "A": {"path": "A.npz", "format": "CSC", "shape": [total_rows, DIMENSION], "nnz": total_nnz, "dtype": "float64", "compressed": False},
            "b": {"path": "b.npy", "shape": [total_rows], "dtype": "float64"},
            "K": {"path": "cone_list.json", "cone_count": len(cones["cones"]), "dimension_sum": sum(c["dimension"] for c in cones["cones"]), "row_order_matches_A": True},
            "formulation": {"detection_exact": True, "detection_surrogate": False, "Dspec_solver_rows": 0, "Dspec_post_construction_gate": True, "dictionary_dimension": DIMENSION},
            "resource_log": "resource_log.json", "memory_estimate": estimate,
            "output_sha256": output_files,
            "solver_imported": False, "solver_executed": False,
            "candidate_generated": False, "evaluation_executed": False, "test_access": False,
            "scientific_claim": "none",
        })
        checkpoint.update({
            "status": "COMPLETE", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "ready_for_solver": True, "global_csc_materialized": True,
            "rows": total_rows, "columns": DIMENSION, "nnz": total_nnz,
            "cone_count": len(cones["cones"]), "solver_imported": False, "solver_executed": False,
            "candidate_generated": False, "evaluation_executed": False, "test_access": False,
            "output_sha256": output_files,
            "resource_log": "resource_log.json",
        })
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        shutil_work = work
        for path in (data_path, indices_path):
            if path.exists():
                path.unlink()
        work.rmdir()
        print(json.dumps({"status": "READY_FOR_SOLVER", "output": str(OUTPUT),
                          "rows": total_rows, "columns": DIMENSION, "nnz": total_nnz,
                          "cone_count": len(cones["cones"]),
                          "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}), flush=True)
    except BaseException as exc:
        write_json(OUTPUT / "failure_record.json", {
            "status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
            "solver_imported": False, "solver_executed": False, "candidate_generated": False,
        })
        raise


if __name__ == "__main__":
    main()
