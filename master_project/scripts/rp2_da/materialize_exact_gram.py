"""Materialize only the canonical TASK_OFF Gram and physical energy Hessian.

Run from the repository root with .venv/bin/python -B -m
scripts.rp2_da.materialize_exact_gram. No solver, host SST, key secret or teacher
is loaded. Existing preparation/dictionary/closure records remain read-only.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
PREP = BASE / "preparation/canonical_taskoff_s70"
DICTIONARY = BASE / "dictionary/taskoff_s70_v1"
CLOSURE = BASE / "dependency_closure/taskoff_s70_v1"
OUTPUT = BASE / "objective/taskoff_s70_exact_gram_v1"
RMS_CAP = 0.001941739
LAMBDA_E = 1e-2


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    started = time.monotonic()
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use the registered CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("numpy", "scipy", "torch", "clarabel")):
        raise RuntimeError("Use a fresh numerical worker")
    os.umask(0o077)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    cap = 64 * 1024**3
    _, current_hard = resource.getrlimit(resource.RLIMIT_AS)
    if current_hard != resource.RLIM_INFINITY:
        cap = min(cap, current_hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    def expire(signum, frame):
        raise TimeoutError("Exact Gram accumulation reached six-hour wall limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(21600)

    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
        RuntimeEnvironmentIdentity,
    )

    input_hashes = {}

    def verify(path, expected=None):
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise RuntimeError("Symlinked numerical input/output is forbidden")
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise RuntimeError(f"Input identity mismatch: {path.name}")
        input_hashes[str(path.relative_to(ROOT))] = actual

    lock = LockIdentity()
    for name, digest in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                         (lock.execution_lock_id, lock.execution_lock_sha256),
                         (lock.runtime_record_id, lock.runtime_record_sha256)):
        verify(ROOT / "docs" / (name + ".md"), digest)
    dic = json.loads((DICTIONARY / "dictionary_instance_manifest.json").read_text())
    verify(DICTIONARY / "dictionary_instance_manifest.json",
           "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd")
    if (dic["cell_id"], dic["dimension"], dic["precision"]) != (CELL, 480, "float64"):
        raise RuntimeError("Dictionary identity mismatch")
    verify(DICTIONARY / "carrier_operator.npz", dic["operator"]["table_sha256"])
    verify(CLOSURE / "key_binding.json", dic["key_identity_reference"]["binding_sha256"])
    verify(CLOSURE / "dominant_order_certificate.json", dic["certificate_reference"]["sha256"])
    binding = json.loads((CLOSURE / "key_binding.json").read_text())
    certificate = json.loads((CLOSURE / "dominant_order_certificate.json").read_text())
    if binding["status"] != "VERIFIED" or binding["key_id"] != "embed_001":
        raise RuntimeError("Key binding is not verified")
    if certificate["status"] != "CERTIFIED" or certificate["trust_radius"] <= 0:
        raise RuntimeError("Dominant-order dependency is not certified")
    for name, digest in dic["support_identity"]["basis_references"].items():
        verify(PREP / name, digest)
    verify(PREP / "support_provenance.json", dic["support_identity"]["support_provenance_sha256"])
    support = json.loads((PREP / "support_provenance.json").read_text())
    if support["source_role"] != "original_train_full_preparation" or support["test_access"]:
        raise RuntimeError("Invalid preparation source role")
    for relative in ("src/watermark/rp2_da/numerical_dictionary.py",
                     "src/watermark/rp2_da/solver/problem.py",
                     "scripts/rp2_da/materialize_exact_gram.py",
                     "src/watermark/rp2_da/phase_guard.py",
                     "src/watermark/rp2_da/phase2_guard.py"):
        verify(ROOT / relative)
    guard = Phase2Guard(runtime=RuntimeEnvironmentIdentity(),
                        deterministic_policy=CudaDeterministicPolicy())
    output_ref = str((OUTPUT / "checkpoint_record.json").relative_to(ROOT))
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    for parent in (OUTPUT, *OUTPUT.parents):
        if parent.is_symlink():
            raise RuntimeError("Output must not be redirected")
    OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)

    def write(name, data):
        path = OUTPUT / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(path)

    boundary = {name: False for name in (
        "detection_executed", "constraint_assembly", "solver_imported", "solver_executed",
        "candidate_generated", "evaluation_executed", "test_access", "raw_key_read",
        "raw_oisst_read", "teacher_loaded", "validation_workflow", "confirmation_workflow",
    )}
    checkpoint = {
        "checkpoint_id": "RP2_CORE_EXACT_GRAM_ACCUMULATION", "cell_id": CELL,
        "status": "RUNNING", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": input_hashes, "execution_boundary": boundary,
        "scientific_claim": "none", "solver_ready_claim": False,
    }
    write("checkpoint_record.json", checkpoint)
    try:
        import numpy as np
        from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
        from src.watermark.rp2_da.solver.problem import (
            accumulate_exact_gram, energy_objective_matrix, validate_gram_operator,
        )

        if np.__version__ != "2.5.3":
            raise RuntimeError("NumPy identity mismatch")
        operator = CanonicalDictionaryOperator.from_table(PREP, DICTIONARY / "carrier_operator.npz")

        def progress(done, total):
            if done == 1 or done % 10 == 0:
                elapsed = time.monotonic() - started
                print(json.dumps({"columns": done, "total": total, "elapsed_seconds": round(elapsed, 2),
                                  "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}),
                      flush=True)

        workers = min(8, os.cpu_count() or 1)
        gram, diagnostics = accumulate_exact_gram(operator, progress=progress, workers=workers)
        diagnostics["operator_consistency"] = validate_gram_operator(operator, gram)
        # Separate recomputation checks the complete accumulation at the small
        # test scale; here repeated boundary columns test the actual runtime.
        repeats = []
        for index in (0, 239, 240, 479):
            unit = np.zeros(480, dtype=np.float64)
            unit[index] = 1.0
            field = operator.apply(unit)
            first = operator.adjoint(field)
            del field
            field = operator.apply(unit)
            second = operator.adjoint(field)
            del field
            if not np.array_equal(first, second):
                raise RuntimeError("Repeated column is not bitwise deterministic")
            error = float(np.linalg.norm(first-gram[:, index])/max(np.linalg.norm(first), 1.0))
            if error > 1e-10:
                raise RuntimeError("Repeated column differs from accumulated Gram")
            repeats.append({"column_zero_based": index, "bitwise_equal": True,
                            "relative_error_vs_symmetric_gram": error})
        objective = energy_objective_matrix(gram, lambda_E=LAMBDA_E)
        diagnostics["deterministic_checks"] = {
            "column_order": "0..479; serial; all rows computed by existing adjoint order",
            "BLAS_threads": 1, "repeated_columns": repeats,
            "full_canonical_repeat": False, "scope": "same runtime, fixed thread count and input bytes",
            "numpy_build": repr(np.__config__.CONFIG),
        }
        diagnostics["normalization"] = {
            "operator": "G is the existing physical dictionary: Delta = G z",
            "gram_matrix": "G.T @ G",
            "objective_matrix": "2 * lambda_E * gram_matrix (physical energy Hessian)",
            "lambda_E": LAMBDA_E, "solver_quadratic_convention": "0.5 * z.T @ P @ z",
            "v1_81_energy_denominator": 44219 * 1670 * RMS_CAP**2,
            "v1_81_solver_hessian": "objective_matrix.npy / v1_81_energy_denominator",
            "normalization_applied_to_saved_arrays": False,
            "warning": "Do not use the unnormalized physical Hessian directly as the v1.81 normalized objective.",
            "dictionary_rescaled": False, "scientific_lock_modified": False,
        }
        files = {}
        for name, array in (("gram_matrix.npy", gram), ("objective_matrix.npy", objective)):
            path = OUTPUT / name
            with path.open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            restored = np.load(path, allow_pickle=False)
            if restored.shape != (480, 480) or restored.dtype != np.dtype("float64"):
                raise RuntimeError("Matrix read-back shape/precision mismatch")
            if not np.array_equal(restored, array):
                raise RuntimeError("Matrix read-back mismatch")
            files[name] = {"sha256": sha256(path), "shape": list(array.shape),
                           "dtype": str(array.dtype), "bytes": path.stat().st_size}
        diagnostics["objective_formula_exact_array_match"] = bool(np.array_equal(objective, 0.02*gram))
        diagnostics["output_readback"] = "PASS"
        diagnostics["elapsed_seconds"] = time.monotonic() - started
        diagnostics["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        diagnostics["resources"] = {"address_space_cap_bytes": cap, "wall_limit_seconds": 21600}
        diagnostics["runtime"] = {"python": platform.python_version(), "numpy": np.__version__,
                                  "scipy_distribution": importlib.metadata.version("scipy"),
                                  "device": "CPU float64 BLAS; no CUDA/model operations"}
        unchanged = {relative: sha256(ROOT/relative) == expected
                     for relative, expected in input_hashes.items()}
        if not all(unchanged.values()):
            raise RuntimeError("Input/protected source changed during accumulation")
        if any(name in sys.modules for name in ("torch", "clarabel")):
            raise RuntimeError("Unexpected solver/model import")
        write("diagnostics.json", diagnostics)
        files["diagnostics.json"] = {"sha256": sha256(OUTPUT/"diagnostics.json")}
        checkpoint.update(status="COMPLETE", files=files, input_unchanged=unchanged,
                          completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          remaining_scope="Detection/constraints/solve/candidate not performed",
                          dictionary_inactive_policy="unchanged; no pruning or rank-based column removal")
        write("checkpoint_record.json", checkpoint)
        print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT),
                          "elapsed_seconds": diagnostics["elapsed_seconds"],
                          "symmetry_relative": diagnostics["raw_symmetry_relative_frobenius"],
                          "psd": diagnostics["psd"], "peak_rss_bytes": diagnostics["peak_rss_bytes"]}), flush=True)
    except BaseException as exc:
        checkpoint.update(status="FAILED", error_type=type(exc).__name__, error=str(exc),
                          elapsed_seconds=time.monotonic()-started)
        write("checkpoint_record.json", checkpoint)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
