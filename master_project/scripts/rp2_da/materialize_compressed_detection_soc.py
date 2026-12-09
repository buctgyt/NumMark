"""Materialize exact bit-level compressed detection SOCs.

The source affine map is read one coded-bit slice at a time.  For each bit the
script computes a 481-dimensional Cholesky factor of the augmented map and
emits a mathematically equivalent SOC block.  No solver, candidate, detector,
Test data, or full expanded CSC is touched.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
AFFINE = BASE / "detection_affine_map/taskoff_s70_v1"
OUTPUT = BASE / "detection_soc_compressed/taskoff_s70_v1"
BITS = 240
DIMENSION = 480
AUGMENTED_DIMENSION = 481
SOURCE_ROWS = 36_790_208
SOURCE_A_SHA256 = "7ce4c619b7325437105f08e846b19b8c3e4c86f2ff89f22ae53d2ba559bfece1"
SOURCE_R_SHA256 = "3641d12c4460bbc9fa224e973776df9383601c1c6e283c7d3289a8dc8d5ccb5a"
SOURCE_BIT_METADATA_SHA256 = "c8a3e1c2fc4181565a1798af1f48ff1cb9840a1ae086463ea8599b31d115706c"
SOURCE_NORMALIZATION_SHA256 = "49a68d39a4c6ef3c89fc9b0a52c2d484d14433a4f52d39fe692a13db058a5300"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    path.chmod(0o600)


def main() -> None:
    started = time.monotonic()
    revalidate = sys.argv[1:] == ["--revalidate"]
    if sys.argv[1:] and not revalidate:
        raise ValueError("Only --revalidate is supported; it verifies this entry's completed output")
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use the locked CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("torch", "clarabel")):
        raise RuntimeError("Solver/model imports are forbidden")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.umask(0o077)
    cap = 256 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    def expire(signum, frame):
        raise TimeoutError("Compressed detection SOC assembly reached six-hour wall limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(21600)

    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
    )
    from src.watermark.rp2_da.solver.detection_compressed import (
        compress_bit, compressed_standard_block, validate_compressed_bit,
    )
    from src.watermark.rp2_da.solver.detection_soc import bit_specs

    inputs: dict[str, str] = {}
    input_stats: dict[str, tuple] = {}

    def signature(path: Path) -> tuple:
        info = path.stat()
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def record(path: Path, expected: str | None = None, *, hash_file: bool = True) -> str:
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise RuntimeError(f"Symlinked input/output is forbidden: {path}")
        actual = sha256(path) if hash_file else expected
        if actual is None:
            raise RuntimeError(f"No identity recorded for {path}")
        if expected is not None and actual != expected:
            raise RuntimeError(f"Input identity mismatch: {path.name}")
        inputs[str(path.relative_to(ROOT))] = actual
        input_stats[str(path.relative_to(ROOT))] = signature(path)
        return actual

    lock = LockIdentity()
    for name, digest in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                         (lock.execution_lock_id, lock.execution_lock_sha256),
                         (lock.runtime_record_id, lock.runtime_record_sha256)):
        record(ROOT / "docs" / (name + ".md"), digest)
    bit_metadata_path = AFFINE / "bit_metadata.json"
    norm_metadata_path = AFFINE / "normalization_metadata.json"
    record(bit_metadata_path, SOURCE_BIT_METADATA_SHA256)
    record(norm_metadata_path, SOURCE_NORMALIZATION_SHA256)
    bit_metadata = json.loads(bit_metadata_path.read_text(encoding="utf-8"))
    norm_metadata = json.loads(norm_metadata_path.read_text(encoding="utf-8"))
    if norm_metadata.get("detector") != "blind_paired_difference_normalized_correlation_v1":
        raise RuntimeError("Unexpected detector identity")
    specs = bit_specs(bit_metadata)
    if len(specs) != BITS or sum(item.count for item in specs) != SOURCE_ROWS:
        raise RuntimeError("Canonical detection bit slices are inconsistent")
    a_path = AFFINE / "A_detection.npy"
    r_path = AFFINE / "r_detection.npy"
    print(json.dumps({"stage": "verify_source_digests"}), flush=True)
    record(a_path, SOURCE_A_SHA256)
    record(r_path, SOURCE_R_SHA256)
    for relative in ("src/watermark/rp2_da/solver/detection_compressed.py",
                     "src/watermark/rp2_da/solver/detection_soc.py",
                     "scripts/rp2_da/materialize_compressed_detection_soc.py",
                     "src/watermark/rp2_da/phase_guard.py",
                     "src/watermark/rp2_da/phase2_guard.py"):
        record(ROOT / relative)

    output_ref = str((OUTPUT / "checkpoint_record.json").relative_to(ROOT))
    guard = Phase2Guard(deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    for parent in (OUTPUT, *OUTPUT.parents):
        if parent.is_symlink():
            raise RuntimeError("Output redirection is forbidden")
    if revalidate:
        previous = json.loads((OUTPUT / "checkpoint_record.json").read_text())
        if (previous.get("checkpoint_id") != "RP2_CORE_EXACT_BIT_LEVEL_DETECTION_COMPRESSION"
                or previous.get("status") != "COMPLETE"):
            raise RuntimeError("Revalidation requires this entry's completed output")
    elif OUTPUT.exists():
        raise RuntimeError("Compressed detection output already exists; no overwrite is allowed")
    else:
        OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    boundary = {name: False for name in (
        "solver_imported", "solver_executed", "candidate_generated", "embedding_executed",
        "detection_executed", "evaluation_executed", "test_access", "validation_workflow",
        "confirmation_workflow", "raw_key_read", "raw_oisst_read", "full_expanded_csc_created",
    )}
    checkpoint = {
        "checkpoint_id": "RP2_CORE_EXACT_BIT_LEVEL_DETECTION_COMPRESSION",
        "cell_id": CELL, "status": "RUNNING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": inputs, "execution_boundary": boundary,
        "scientific_claim": "none", "solver_executed": False,
        "candidate_generated": False, "test_access": False,
        "revalidate_existing": revalidate,
    }
    write_json(OUTPUT / "checkpoint_record.json", checkpoint)

    try:
        import numpy as np
        from scipy import sparse

        a_map = np.load(a_path, mmap_mode="r", allow_pickle=False)
        r_map = np.load(r_path, mmap_mode="r", allow_pickle=False)
        if a_map.shape != (SOURCE_ROWS, DIMENSION) or a_map.dtype != np.dtype("float64") or not a_map.flags.f_contiguous:
            raise RuntimeError("A_detection shape/order/precision mismatch")
        if r_map.shape != (SOURCE_ROWS,) or r_map.dtype != np.dtype("float64"):
            raise RuntimeError("r_detection shape/precision mismatch")
        if a_path.stat().st_size != 128 + SOURCE_ROWS * DIMENSION * 8:
            raise RuntimeError("A_detection file size is inconsistent with its pinned identity")
        if r_path.stat().st_size != 128 + SOURCE_ROWS * 8:
            raise RuntimeError("r_detection file size mismatch")

        rows_per_bit = AUGMENTED_DIMENSION + 2  # SOC scalar + 481 vector + floor
        detection_rows = BITS * rows_per_bit
        detection_nnz = detection_rows * DIMENSION
        R_all_path = OUTPUT / "R_all.npy"
        beta_all_path = OUTPUT / "beta_all.npy"
        if revalidate:
            R_all = np.load(R_all_path, mmap_mode="r", allow_pickle=False)
            beta_all = np.load(beta_all_path, mmap_mode="r", allow_pickle=False)
        else:
            R_all = np.lib.format.open_memmap(R_all_path, mode="w+", dtype=np.float64,
                                              shape=(BITS, AUGMENTED_DIMENSION, AUGMENTED_DIMENSION))
            beta_all = np.lib.format.open_memmap(beta_all_path, mode="w+", dtype=np.float64,
                                                 shape=(BITS, AUGMENTED_DIMENSION))
        diagnostics: list[dict] = []
        validation_reports: list[dict] = []
        blocks: list[np.ndarray] = []
        rhs_blocks: list[np.ndarray] = []
        for completed, spec in enumerate(specs, start=1):
            a_slice = a_map[spec.start:spec.stop, :]
            r_slice = r_map[spec.start:spec.stop]
            comp = compress_bit(a_slice, r_slice, spec)
            if revalidate:
                if not (np.array_equal(R_all[spec.bit_id], comp.R)
                        and np.array_equal(beta_all[spec.bit_id], comp.beta)):
                    raise RuntimeError("Deterministic factor read-back mismatch")
            else:
                R_all[spec.bit_id, :, :] = comp.R
                beta_all[spec.bit_id, :] = comp.beta
            block, rhs = compressed_standard_block(comp, spec)
            blocks.append(block)
            rhs_blocks.append(rhs)
            validation = validate_compressed_bit(a_slice, r_slice, spec, comp)
            if validation["status"] != "PASS":
                raise RuntimeError(f"Compressed detection equivalence failed for bit {spec.bit_id}")
            diagnostics.append({
                "bit_id": spec.bit_id, "count": spec.count, "payload_sign": spec.payload_sign,
                "alpha": spec.alpha, "epsilon": spec.epsilon, "floor": spec.floor,
                "rank": comp.rank, "R_shape": list(comp.R.shape),
                "min_eigenvalue": comp.min_eigenvalue, "max_eigenvalue": comp.max_eigenvalue,
                "condition_number": comp.condition_number,
            })
            validation_reports.append(validation)
            # Release clean source-map pages after each bit. The 141 GB
            # read-only mapping is virtual address space, not a live RSS need.
            del a_slice, r_slice
            a_map._mmap.madvise(mmap.MADV_DONTNEED)
            r_map._mmap.madvise(mmap.MADV_DONTNEED)
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 >= 64 * 1024**3:
                raise MemoryError("Compression exceeded the 64 GiB resident-memory boundary")
            if completed == 1 or completed % 20 == 0 or completed == BITS:
                print(json.dumps({"bits": completed, "total": BITS,
                                  "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
        if not revalidate:
            R_all.flush()
            beta_all.flush()
        del R_all, beta_all

        # Build one manageable native CSC only for the compressed rows.  Its
        # row order is bit-major and each bit retains one SOC and one floor.
        data = np.empty(detection_nnz, dtype=np.float64)
        indices = np.tile(np.arange(detection_rows, dtype=np.int32), DIMENSION)
        indptr = np.arange(0, detection_nnz + 1, detection_rows, dtype=np.int64)
        for column in range(DIMENSION):
            column_start = column * detection_rows
            cursor = 0
            for block in blocks:
                data[column_start + cursor:column_start + cursor + rows_per_bit] = block[:, column]
                cursor += rows_per_bit
        compressed_matrix = sparse.csc_matrix((data, indices, indptr), shape=(detection_rows, DIMENSION), copy=False)
        compressed_matrix.sort_indices()
        if compressed_matrix.shape != (detection_rows, DIMENSION) or compressed_matrix.nnz != detection_nnz:
            raise RuntimeError("Compressed detection CSC dimensions are inconsistent")
        concatenated_rhs = np.concatenate(rhs_blocks).astype(np.float64, copy=False)
        if not revalidate:
            sparse.save_npz(OUTPUT / "A_detection_compressed.npz", compressed_matrix, compressed=False)
            with (OUTPUT / "b_detection_compressed.npy.tmp").open("wb") as stream:
                np.save(stream, concatenated_rhs, allow_pickle=False)
            (OUTPUT / "b_detection_compressed.npy.tmp").replace(OUTPUT / "b_detection_compressed.npy")
        (OUTPUT / "b_detection_compressed.npy").chmod(0o600)
        saved = sparse.load_npz(OUTPUT / "A_detection_compressed.npz")
        saved.check_format(full_check=True)
        if not (saved.format == "csc" and saved.shape == compressed_matrix.shape
                and saved.dtype == np.float64 and np.array_equal(saved.data, compressed_matrix.data)
                and np.array_equal(saved.indices, compressed_matrix.indices)
                and np.array_equal(saved.indptr, compressed_matrix.indptr)
                and np.array_equal(np.load(OUTPUT / "b_detection_compressed.npy", allow_pickle=False), concatenated_rhs)):
            raise RuntimeError("Saved CSC/RHS read-back or deterministic reconstruction mismatch")
        del saved
        del compressed_matrix, data, indices, indptr, blocks, rhs_blocks

        max_norm_error = max(item["max_norm_abs_error"] for item in validation_reports)
        max_margin_error = max(item["max_margin_abs_error"] for item in validation_reports)
        max_soc_error = max(item["max_soc_residual_abs_error"] for item in validation_reports)
        max_condition = max(item["condition_number"] for item in diagnostics)
        min_eigen = min(item["min_eigenvalue"] for item in diagnostics)
        max_eigen = max(item["max_eigenvalue"] for item in diagnostics)
        write_json(OUTPUT / "bit_diagnostics.json", {
            "status": "PASS", "bit_count": BITS, "rank_policy": "no runtime rank reduction",
            "rank": 481, "diagnostics": diagnostics,
            "min_eigenvalue_across_bits": min_eigen,
            "max_eigenvalue_across_bits": max_eigen,
            "max_condition_number": max_condition,
            "deterministic_accumulation": "fixed 8192-row chunks; float64; bit order 0..239",
        })
        write_json(OUTPUT / "equivalence_validation.json", {
            "status": "PASS", "bit_count": BITS, "probes_per_bit": 4,
            "max_norm_abs_error": max_norm_error,
            "max_margin_abs_error": max_margin_error,
            "max_soc_residual_abs_error": max_soc_error,
            "tolerance": {"norm_abs": 2e-9, "margin_abs": 2e-9, "relative": 1e-12,
                          "factor_identity_relative": 1e-12, "margin_identity_relative": 1e-12},
            "max_norm_relative_error": max(item["max_norm_relative_error"] for item in validation_reports),
            "max_margin_relative_error": max(item["max_margin_relative_error"] for item in validation_reports),
            "max_factor_relative_frobenius_residual": max(item["factor_relative_frobenius_residual"] for item in validation_reports),
            "max_linear_margin_relative_residual": max(item["linear_margin_relative_residual"] for item in validation_reports),
            "max_standard_form_abs_error": max(item["max_standard_form_abs_error"] for item in validation_reports),
            "saved_csc_rhs_readback": "PASS",
            "expanded_form": "v_j=A_j z+r_j; alpha_j||v_j||_2 <= m_j*1.T*v_j",
            "compressed_form": "y_j=R_j[z;1]; alpha_j||y_j||_2 <= beta_j.T*y_j",
            "exact_identities": ["R_j.T R_j=B_j.T B_j", "R_j.T beta_j=m_j B_j.T 1"],
            "source_affine_reference": str((AFFINE / "A_detection.npy").relative_to(ROOT)),
            "validation_reports": validation_reports,
        })
        npz_path = OUTPUT / "A_detection_compressed.npz"
        b_path = OUTPUT / "b_detection_compressed.npy"
        manifest = {
            "record_type": "rp2_bit_level_compressed_detection_soc_manifest",
            "record_version": "1.0", "cell_id": CELL, "profile": "TASK_OFF",
            "status": "READY", "clarabel_compatible": True,
            "solver_imported": False, "solver_executed": False, "candidate_generated": False,
            "test_access": False, "coefficient_dimension": DIMENSION, "dtype": "float64",
            "compression": {
                "source": "expanded exact V1 affine map, one bit at a time",
                "augmented_map": "B_j=[A_j,r_j], x=[z;1]",
                "factor": "R_j=chol(B_j.T B_j).T",
                "rank": 481, "rank_reduction": False,
                "margin_vector": "beta_j solves R_j.T beta_j=m_j B_j.T 1",
                "carrier_and_payload_semantics": "inherited unchanged from A_detection/r_detection",
            },
            "source_affine": {"A": str((AFFINE / "A_detection.npy").relative_to(ROOT)),
                              "r": str((AFFINE / "r_detection.npy").relative_to(ROOT)),
                              "A_shape": [SOURCE_ROWS, DIMENSION], "r_shape": [SOURCE_ROWS],
                              "A_sha256": SOURCE_A_SHA256, "r_sha256": SOURCE_R_SHA256},
            "detection_soc": {
                "bit_cones": BITS, "soc_dimension_each": 482, "floor_cone_each": 1,
                "rows": detection_rows, "nnz": detection_nnz,
                "row_order": "bit-major; [beta.T y, alpha*y, beta.T y-floor] per bit",
                "A_path": str(npz_path.relative_to(ROOT)), "b_path": str(b_path.relative_to(ROOT)),
                "A_shape": [detection_rows, DIMENSION], "A_format": "CSC",
            },
            "R_path": str(R_all_path.relative_to(ROOT)), "beta_path": str(beta_all_path.relative_to(ROOT)),
            "equivalence_validation": str((OUTPUT / "equivalence_validation.json").relative_to(ROOT)),
            "memory_estimate": {
                "expanded_global_csc_rows": 36_791_650,
                "expanded_global_csc_nnz": 17_659_761_120,
                "expanded_value_bytes": 17_659_761_120 * 8,
                "compressed_detection_rows": detection_rows,
                "compressed_detection_nnz": detection_nnz,
                "compressed_value_bytes": detection_nnz * 8,
                "compressed_int32_index_bytes": detection_nnz * 4,
                "compressed_R_bytes": BITS * AUGMENTED_DIMENSION * AUGMENTED_DIMENSION * 8,
                "compressed_A_storage_gib_approx": (detection_nnz * 8 + detection_nnz * 4) / (1024**3),
                "working_set_excludes_expanded_global_CSC": True,
                "fits_locked_64GiB": True,
            },
            "input_hashes": inputs,
            "scientific_claim": "none",
            "remaining_scope": "Clarabel solve, candidate generation, detection evaluation, and downstream evaluation are not performed",
        }
        write_json(OUTPUT / "compressed_detection_soc_manifest.json", manifest)
        protected = {relative: signature(ROOT / relative) == input_stats[relative] for relative in inputs}
        if not all(protected.values()) or any(name in sys.modules for name in ("clarabel", "torch")):
            raise RuntimeError("Protected input changed or forbidden runtime imported")
        checkpoint.update(
            status="COMPLETE", completed_at_utc=datetime.now(timezone.utc).isoformat(),
            ready_for_clarabel=True, clarabel_input_scope="compressed detection block only; solver not run",
            files={name: {"sha256": sha256(OUTPUT / name), "bytes": (OUTPUT / name).stat().st_size}
                   for name in ("R_all.npy", "beta_all.npy", "A_detection_compressed.npz",
                                "b_detection_compressed.npy", "bit_diagnostics.json",
                                "equivalence_validation.json", "compressed_detection_soc_manifest.json")},
            equivalence_validation="PASS", protected_inputs_unchanged=protected,
            protected_input_check="SHA256 verified before computation; inode/size/mtime/ctime unchanged after computation",
            deterministic_reconstruction="PASS" if revalidate else "not repeated",
            memory_estimate=manifest["memory_estimate"],
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            elapsed_seconds=time.monotonic() - started,
            execution_boundary=boundary,
            remaining_blockers=["No Clarabel solve was run by this step.",
                                "The compressed detection rows must be combined with existing P/q, RMS and dominant SOC rows before a solver call."],
        )
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT),
                          "compressed_A_shape": [detection_rows, DIMENSION],
                          "compressed_A_nnz": detection_nnz,
                          "bit_cones": BITS, "ready_for_clarabel": True,
                          "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    except BaseException as exc:
        checkpoint.update(status="FAILED", error_type=type(exc).__name__, error=str(exc),
                          completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.monotonic() - started, ready_for_clarabel=False)
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
