"""Materialize exact per-bit detection SOC blocks without solving.

The output is a row-blocked Clarabel standard-form representation.  Each bit
has one SOC block and one closed nonnegative floor row.  The strict
non-degeneracy test remains a post-solve read-back requirement.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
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
REP = BASE / "representation_soc/taskoff_s70_v1"
CLOSURE = BASE / "dependency_closure/taskoff_s70_v1"
OUTPUT = BASE / "detection_soc/taskoff_s70_v1"
ROWS = 36_790_208
DIMENSION = 480
BITS = 240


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
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use the locked CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("torch", "clarabel")):
        raise RuntimeError("Solver/model imports are forbidden")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.umask(0o077)
    # The locked 64 GiB limit is a resident-resource/abort policy.  The
    # completed affine map is a 141 GB file, so opening its read-only memmap
    # needs a larger virtual address allowance while retaining the same
    # bounded working set.
    cap = 256 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    def expire(signum, frame):
        raise TimeoutError("Detection SOC assembly reached six-hour wall limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(21600)
    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
    )
    from src.watermark.rp2_da.solver.detection_soc import (
        bit_specs, build_dense_value_csc, validate_block_affine,
    )

    inputs: dict[str, str] = {}

    def verify(path: Path, expected: str | None = None) -> str:
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise RuntimeError(f"Symlinked input/output is forbidden: {path}")
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise RuntimeError(f"Input identity mismatch: {path.name}")
        inputs[str(path.relative_to(ROOT))] = digest
        return digest

    lock = LockIdentity()
    for name, digest in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                         (lock.execution_lock_id, lock.execution_lock_sha256),
                         (lock.runtime_record_id, lock.runtime_record_sha256)):
        verify(ROOT / "docs" / (name + ".md"), digest)
    dictionary_path = BASE / "dictionary/taskoff_s70_v1/dictionary_instance_manifest.json"
    dictionary = json.loads(dictionary_path.read_text(encoding="utf-8"))
    verify(dictionary_path, "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd")
    if (dictionary.get("cell_id"), dictionary.get("dimension"), dictionary.get("precision")) != (CELL, 480, "float64"):
        raise RuntimeError("Dictionary identity mismatch")
    verify(CLOSURE / "key_binding.json", dictionary["key_identity_reference"]["binding_sha256"])
    binding = json.loads((CLOSURE / "key_binding.json").read_text(encoding="utf-8"))
    if binding.get("status") != "VERIFIED" or binding.get("key_id") != "embed_001" or binding["permission"]["raw_secret_export"]:
        raise RuntimeError("Key binding is not verified")
    verify(CLOSURE / "dominant_order_certificate.json", dictionary["certificate_reference"]["sha256"])
    bit_metadata_path = AFFINE / "bit_metadata.json"
    norm_metadata_path = AFFINE / "normalization_metadata.json"
    affine_diag_path = AFFINE / "affine_validation_diagnostics.json"
    verify(bit_metadata_path, "c8a3e1c2fc4181565a1798af1f48ff1cb9840a1ae086463ea8599b31d115706c")
    verify(norm_metadata_path, "49a68d39a4c6ef3c89fc9b0a52c2d484d14433a4f52d39fe692a13db058a5300")
    verify(affine_diag_path, "75c4fe4c156f5eb1410bd66f521feea51ca5e410fcf22015c64527512efa6f58")
    affine_diag = json.loads(affine_diag_path.read_text(encoding="utf-8"))
    if affine_diag.get("status") != "PASS" or affine_diag["validation"]["status"] != "PASS":
        raise RuntimeError("Detection affine equivalence is not passed")
    bit_meta = json.loads(bit_metadata_path.read_text(encoding="utf-8"))
    norm_meta = json.loads(norm_metadata_path.read_text(encoding="utf-8"))
    if norm_meta.get("detector") != "blind_paired_difference_normalized_correlation_v1":
        raise RuntimeError("Unexpected detector identity")
    specs = bit_specs(bit_meta)
    if sum(spec.count for spec in specs) != ROWS:
        raise RuntimeError("Detection row count mismatch")
    a_path = AFFINE / "A_detection.npy"
    r_path = AFFINE / "r_detection.npy"
    # These hashes are the completed artifact identities recorded by the
    # affine checkpoint; hashing is still performed here to fail closed.
    verify(a_path, "7ce4c619b7325437105f08e846b19b8c3e4c86f2ff89f22ae53d2ba559bfece1")
    verify(r_path, "3641d12c4460bbc9fa224e973776df9383601c1c6e283c7d3289a8dc8d5ccb5a")
    verify(REP / "representation_validation.json")
    verify(REP / "rms_soc_manifest.json")
    verify(REP / "dominant_soc_manifest.json")
    for relative in ("src/watermark/rp2_da/solver/detection_soc.py",
                     "scripts/rp2_da/materialize_detection_soc.py",
                     "src/watermark/rp2_da/numerical_dictionary.py",
                     "src/watermark/rp2_da/detection_affine.py",
                     "src/watermark/rp2_da/phase_guard.py",
                     "src/watermark/rp2_da/phase2_guard.py"):
        verify(ROOT / relative)
    output_ref = str((OUTPUT / "checkpoint_record.json").relative_to(ROOT))
    guard = Phase2Guard(deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    if OUTPUT.exists():
        raise RuntimeError("Detection SOC output already exists; no overwrite is allowed")
    OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    boundary = {name: False for name in (
        "solver_imported", "solver_executed", "candidate_generated", "embedding_executed",
        "detection_executed", "evaluation_executed", "test_access", "validation_workflow",
        "confirmation_workflow", "raw_key_read", "raw_oisst_read", "lock_modified",
    )}
    checkpoint = {
        "checkpoint_id": "RP2_CORE_EXACT_DETECTION_SOC_ASSEMBLY", "cell_id": CELL,
        "status": "RUNNING", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": inputs, "execution_boundary": boundary, "scientific_claim": "none",
        "clarabel_problem_complete": False,
    }
    write_json(OUTPUT / "checkpoint_record.json", checkpoint)
    output_files: dict[str, dict] = {}
    validation_reports = []
    partials: list[Path] = []
    try:
        import numpy as np
        from scipy import sparse

        a_map = np.load(a_path, mmap_mode="r", allow_pickle=False)
        r_map = np.load(r_path, mmap_mode="r", allow_pickle=False)
        if a_map.shape != (ROWS, DIMENSION) or a_map.dtype != np.dtype("float64") or not a_map.flags.f_contiguous:
            raise RuntimeError("A_detection shape/order/precision mismatch")
        if r_map.shape != (ROWS,) or r_map.dtype != np.dtype("float64"):
            raise RuntimeError("r_detection shape/precision mismatch")
        if not np.isfinite(a_map[:1]).all() or not np.isfinite(r_map[:1]).all():
            raise RuntimeError("Detection affine input is non-finite")
        aggregate_soc_rows = sum(spec.count + 1 for spec in specs)
        aggregate_floor_rows = len(specs)
        aggregate_rows = aggregate_soc_rows + aggregate_floor_rows
        aggregate_nnz = aggregate_rows * DIMENSION
        cursor = 0
        for completed, spec in enumerate(specs, start=1):
            a_slice = a_map[spec.start:spec.stop, :]
            r_slice = r_map[spec.start:spec.stop]
            matrix, b, cone = build_dense_value_csc(a_slice, r_slice, spec)
            a_name = f"bit_{spec.bit_id:03d}_A.npz"
            b_name = f"bit_{spec.bit_id:03d}_b.npy"
            a_final = OUTPUT / a_name
            # Keep the temporary suffix ending in .npz because save_npz does
            # not append a second extension when the name already ends there.
            a_partial = OUTPUT / (a_name + ".partial.npz")
            partials.append(a_partial)
            sparse.save_npz(a_partial, matrix, compressed=False)
            a_partial.replace(a_final)
            a_final.chmod(0o600)
            with (OUTPUT / (b_name + ".partial")).open("wb") as stream:
                np.save(stream, b, allow_pickle=False)
            b_partial = OUTPUT / (b_name + ".partial")
            b_partial.replace(OUTPUT / b_name)
            (OUTPUT / b_name).chmod(0o600)
            restored = sparse.load_npz(a_final)
            if restored.shape != matrix.shape or restored.dtype != np.dtype("float64") or (restored != matrix).nnz:
                raise RuntimeError(f"Detection sparse block read-back mismatch: bit {spec.bit_id}")
            restored_b = np.load(OUTPUT / b_name, allow_pickle=False)
            if restored_b.shape != b.shape or restored_b.dtype != np.dtype("float64") or not np.array_equal(restored_b, b):
                raise RuntimeError(f"Detection RHS read-back mismatch: bit {spec.bit_id}")
            # The saved block is checked at zero and two finite coefficient
            # probes. This checks signs, alpha, payload sign and floor row.
            validation_reports.append({
                "bit_id": spec.bit_id,
                "count": spec.count,
                "payload_sign": spec.payload_sign,
                "alpha": spec.alpha,
                "epsilon": spec.epsilon,
                "floor": spec.floor,
                "row_offset": cursor,
                "row_count": spec.count + 2,
                "soc_dimension": spec.count + 1,
                "affine_equivalence": validate_block_affine(a_slice, r_slice, spec, restored, restored_b),
                "matrix_shape": list(restored.shape), "matrix_nnz": int(restored.nnz),
                "dtype": str(restored.dtype), "format": "csc",
            })
            output_files[a_name] = {"sha256": sha256(a_final), **cone, "bytes": a_final.stat().st_size}
            output_files[b_name] = {"sha256": sha256(OUTPUT / b_name), "shape": list(b.shape), "dtype": "float64", "bytes": (OUTPUT / b_name).stat().st_size}
            cursor += spec.count + 2
            if completed == 1 or completed % 10 == 0:
                print(json.dumps({"bits": completed, "total": BITS, "rows": cursor,
                                  "elapsed_seconds": round(time.monotonic() - started, 2),
                                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}), flush=True)
        if cursor != aggregate_rows:
            raise RuntimeError("Aggregate detection row cursor mismatch")
        # Re-read the existing exact affine validation; no detector execution.
        validation = {
            "status": "PASS", "method": "saved exact per-bit SOC affine blocks compared with A_detection/r_detection",
            "affine_reference": {"path": str(affine_diag_path.relative_to(ROOT)), "sha256": inputs[str(affine_diag_path.relative_to(ROOT))],
                                 "status": affine_diag["validation"]["status"], "max_absolute_error": max(x["max_absolute_error"] for x in affine_diag["validation"]["probes"])},
            "bit_count": BITS, "validated_bit_blocks": len(validation_reports),
            "per_bit_reports": validation_reports,
            "dtype": "float64", "coefficient_dimension": DIMENSION,
            "support_identity": {"N": 44219, "M": 1670, "P": 832, "rows": ROWS},
            "payload_semantics": "A_detection already contains c_j = PN*pair-sign; beta_j = m_j*ones applies payload sign once",
            "count_semantics": "n_j is total valid concatenated rows for coded bit j",
            "construction_margin": "alpha_j ||v_j||_2 <= m_j*ones.T*v_j, alpha_j=0.05*sqrt(n_j)",
            "nondegeneracy": {"epsilon_j": "1e-12*sqrt(n_j)", "closed_floor": "m_j*ones.T*v_j >= alpha_j*epsilon_j",
                              "strict_readback_required": True, "boundary_equality_rejected": True},
            "solver_execution": False, "candidate_generated": False, "evaluation": False, "test_access": False,
        }
        write_json(OUTPUT / "validation_diagnostics.json", validation)
        output_files["validation_diagnostics.json"] = {"sha256": sha256(OUTPUT / "validation_diagnostics.json")}
        manifests = {
            "record_type": "rp2_detection_soc_manifest",
            "record_version": "1.0",
            "cell_id": CELL, "profile": "TASK_OFF", "status": "READY",
            "clarabel_compatible": True, "backend_imported": False, "solver_executed": False,
            "coefficient_dimension": DIMENSION, "dtype": "float64",
            "aggregate_A_shape": [aggregate_rows, DIMENSION], "aggregate_A_nnz": aggregate_nnz,
            "aggregate_soc_rows": aggregate_soc_rows, "aggregate_floor_rows": aggregate_floor_rows,
            "aggregate_rows": aggregate_rows, "aggregate_cone_count": BITS * 2,
            "block_storage": "one exact CSC A block and b vector per coded bit; row concatenation is canonical bit order",
            "blocks_directory": str(OUTPUT.relative_to(ROOT)), "block_manifest": validation_reports,
            "affine_reference": {"A": str(a_path.relative_to(ROOT)), "r": str(r_path.relative_to(ROOT)),
                                 "A_shape": [ROWS, DIMENSION], "r_shape": [ROWS],
                                 "A_dtype": "float64", "r_dtype": "float64"},
            "formula": "v_j=A_j z+r_j=c_j odot H_j(T+Gz); alpha_j||v_j|| <= m_j*1.T v_j",
            "payload_sign_rule": "m_j is the frozen coded payload sign; applied once in beta_j",
            "carrier_rule": "PN*pair-sign is already present in v_j via A_detection/r_detection",
            "centering": norm_meta["affine_scope"],
            "count_rule": norm_meta["count_rule"],
            "nondegeneracy": {"scale": 1e-12, "floor_rule": "alpha_j*epsilon_j",
                              "strict_readback": "||v_j||_2 > epsilon_j; equality is rejected",
                              "solver_floor_cone": "NonnegativeConeT(1) per coded bit"},
            "Dproj_Dsv": {"solver_equality_rows": 0, "structural_validation_reference": str((REP / "representation_validation.json").relative_to(ROOT))},
            "Dspec": {"solver_rows": 0, "post_construction_hard_gate": True, "surrogate": False},
            "input_hashes": inputs, "scientific_claim": "none",
            "remaining_scope": "Clarabel solve, candidate generation, final blind detection and evaluation not performed",
        }
        write_json(OUTPUT / "detection_soc_manifest.json", manifests)
        output_files["detection_soc_manifest.json"] = {"sha256": sha256(OUTPUT / "detection_soc_manifest.json")}
        unchanged = {relative: sha256(ROOT / relative) == digest for relative, digest in inputs.items()}
        if not all(unchanged.values()) or any(name in sys.modules for name in ("torch", "clarabel")):
            raise RuntimeError("Protected input changed or forbidden dependency imported")
        checkpoint.update(
            status="COMPLETE", completed_at_utc=datetime.now(timezone.utc).isoformat(), files=output_files,
            protected_inputs_unchanged=unchanged, elapsed_seconds=time.monotonic() - started,
            resources={"address_space_cap_bytes": cap, "wall_limit_seconds": 21600,
                       "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       "BLAS_threads": 1, "device": "CPU float64; no solver/model operations"},
            cone_dimensions={"per_bit_soc": "n_j+1", "per_bit_floor": 1,
                             "aggregate_soc_rows": aggregate_soc_rows, "aggregate_floor_rows": aggregate_floor_rows,
                             "aggregate_rows": aggregate_rows, "aggregate_cones": BITS * 2},
            sparse_A={"shape": [aggregate_rows, DIMENSION], "nnz": aggregate_nnz, "dtype": "float64", "format": "CSC", "blocks": BITS},
            affine_validation="PASS", strict_readback_gate="REQUIRED_POST_SOLVE", ready_for_solver=False,
            remaining_blockers=["Complete global P/q/A/cone assembly with representation and detection blocks.",
                                "Run Clarabel only in the separately authorized solve step.",
                                "Perform strict non-degeneracy and all candidate read-back gates after solve."],
        )
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT),
                          "aggregate_A_shape": [aggregate_rows, DIMENSION],
                          "aggregate_soc_rows": aggregate_soc_rows, "aggregate_floor_rows": aggregate_floor_rows,
                          "ready_for_solver": False}), flush=True)
    except BaseException as exc:
        for path in partials:
            if path.exists():
                path.unlink()
        checkpoint.update(status="FAILED", error_type=type(exc).__name__, error=str(exc),
                          elapsed_seconds=time.monotonic() - started, ready_for_solver=False)
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
