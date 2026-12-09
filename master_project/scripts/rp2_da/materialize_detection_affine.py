"""Materialize the exact V1 detection affine map for the canonical RP2 cell.

This command performs construction-side numerical algebra only.  It uses the
already verified private carrier table and the full Original Train preparation
artifact; it does not reopen the secret key, import Clarabel, run a detector,
create a candidate, or access Validation/Confirmation/Test data.

Run from the repository root with ``.venv/bin/python -B -m
scripts.rp2_da.materialize_detection_affine``.
"""

from __future__ import annotations

import hashlib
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
OUTPUT = BASE / "detection_affine_map/taskoff_s70_v1"
DIMENSION = 480
N = 44_219
M = 1_670
P = 832
CODED_BITS = 240
VALIDATION_SEED = 70
VALIDATION_SCALES = (1.0e-5, 3.0e-5, 1.0e-4, 2.0e-4)
CHUNK_ROWS = 50_000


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


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


_AFFINE_STATE = None


def _init_affine_worker(state):
    global _AFFINE_STATE
    _AFFINE_STATE = state


def _affine_worker(column_index: int):
    import numpy as np

    if _AFFINE_STATE is None:
        raise RuntimeError("Affine worker was not initialized")
    operator, pair_weeks, slices, target = _AFFINE_STATE
    unit = np.zeros(DIMENSION, dtype=np.float64)
    unit[column_index] = 1.0
    delta = operator.apply(unit)
    pair = 0.5 * (delta[:, pair_weeks[:, 0]] - delta[:, pair_weeks[:, 1]])
    # Import locally so a worker owns only the one temporary field/map column.
    from src.watermark.rp2_da.detection_affine import transform_pair_field
    values = transform_pair_field(pair, operator, slices)
    target[:, column_index] = values
    del values, pair, delta, unit
    return column_index


def _host_offset(host: np.ndarray, pair_weeks: np.ndarray, operator, slices) -> np.ndarray:
    from src.watermark.rp2_da.detection_affine import paired_difference, transform_pair_field
    pair = paired_difference(host, pair_weeks)
    vector = transform_pair_field(pair, operator, slices)
    del pair
    return vector


def _direct_probe(host, delta, pair_weeks, operator, slices):
    from src.watermark.rp2_da.detection_affine import direct_detection_vector
    return direct_detection_vector(host, delta, pair_weeks, operator, slices)


def _validate_affine(host, pair_weeks, operator, slices, affine, offset, rng):
    import numpy as np

    reports = []
    for probe_id, scale in enumerate(VALIDATION_SCALES):
        z = rng.normal(loc=0.0, scale=scale, size=DIMENSION).astype(np.float64)
        if not np.isfinite(z).all():
            raise RuntimeError("Validation coefficient probe is not finite")
        delta = operator.apply(z)
        direct = _direct_probe(host, delta, pair_weeks, operator, slices)
        max_abs = 0.0
        residual_sq = 0.0
        direct_sq = 0.0
        affine_max = 0.0
        for start in range(0, direct.size, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, direct.size)
            predicted = offset[start:stop] + affine[start:stop] @ z
            residual = predicted - direct[start:stop]
            max_abs = max(max_abs, float(np.max(np.abs(residual))))
            affine_max = max(affine_max, float(np.max(np.abs(predicted))))
            residual_sq += float(np.dot(residual, residual))
            direct_sq += float(np.dot(direct[start:stop], direct[start:stop]))
        relative_l2 = (residual_sq ** 0.5) / max(direct_sq ** 0.5, np.finfo(np.float64).tiny)
        relative_max = max_abs / max(affine_max, np.finfo(np.float64).tiny)
        reports.append({
            "probe_id": probe_id,
            "rng": "numpy.PCG64",
            "scale": scale,
            "finite_coefficients": True,
            "max_absolute_error": max_abs,
            "relative_l2_error": relative_l2,
            "relative_max_error": relative_max,
            "direct_l2_norm": direct_sq ** 0.5,
        })
        del delta, direct, z
    threshold = 5e-13
    if any(max(item["relative_l2_error"], item["relative_max_error"]) > threshold for item in reports):
        raise RuntimeError("Direct/affine detection equivalence exceeded float64 tolerance")
    return {
        "status": "PASS",
        "seed": VALIDATION_SEED,
        "probe_count": len(reports),
        "threshold": threshold,
        "probes": reports,
        "comparison": "direct h(T + Gz) versus r_detection + A_detection @ z",
        "scope": "construction algebra only; V1 score normalization and blind detector execution not run",
    }


def main() -> None:
    started = time.monotonic()
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use the registered CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("scipy", "torch", "clarabel")):
        raise RuntimeError("Unexpected scientific/solver import before affine construction")
    os.umask(0o077)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    cap = 256 * 1024**3
    _, current_hard = resource.getrlimit(resource.RLIMIT_AS)
    if current_hard != resource.RLIM_INFINITY:
        cap = min(cap, current_hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    def expire(signum, frame):
        raise TimeoutError("Detection affine materialization reached six-hour wall limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(21600)

    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
        RuntimeEnvironmentIdentity,
    )
    from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
    from src.watermark.rp2_da.detection_affine import bit_slices, affine_dimensions

    input_hashes: dict[str, str] = {}

    def verify(path: Path, expected: str | None = None) -> str:
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise RuntimeError(f"Symlinked numerical input/output is forbidden: {path}")
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise RuntimeError(f"Input identity mismatch: {path.name}")
        input_hashes[str(path.relative_to(ROOT))] = actual
        return actual

    lock = LockIdentity()
    for name, digest in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                         (lock.execution_lock_id, lock.execution_lock_sha256),
                         (lock.runtime_record_id, lock.runtime_record_sha256)):
        verify(ROOT / "docs" / (name + ".md"), digest)
    dictionary_manifest_path = DICTIONARY / "dictionary_instance_manifest.json"
    dictionary_manifest = json.loads(dictionary_manifest_path.read_text(encoding="utf-8"))
    verify(dictionary_manifest_path, "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd")
    if (dictionary_manifest.get("cell_id"), dictionary_manifest.get("dimension"), dictionary_manifest.get("precision")) != (CELL, DIMENSION, "float64"):
        raise RuntimeError("Dictionary identity mismatch")
    table_path = DICTIONARY / "carrier_operator.npz"
    verify(table_path, dictionary_manifest["operator"]["table_sha256"])
    binding_path = CLOSURE / "key_binding.json"
    certificate_path = CLOSURE / "dominant_order_certificate.json"
    verify(binding_path, dictionary_manifest["key_identity_reference"]["binding_sha256"])
    verify(certificate_path, dictionary_manifest["certificate_reference"]["sha256"])
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    if binding.get("status") != "VERIFIED" or binding.get("key_id") != "embed_001" or binding.get("permission", {}).get("raw_secret_export"):
        raise RuntimeError("Key binding is not verified or exposes raw key material")
    if certificate.get("status") != "CERTIFIED" or certificate.get("trust_radius", 0) <= 0:
        raise RuntimeError("Dominant-order dependency is not certified")
    prep_manifest = json.loads((PREP / "preparation_manifest.json").read_text(encoding="utf-8"))
    support = json.loads((PREP / "support_provenance.json").read_text(encoding="utf-8"))
    if support.get("source_role") != "original_train_full_preparation" or support.get("test_access"):
        raise RuntimeError("Invalid Original Train preparation source role")
    if prep_manifest.get("cell", {}).get("snapshot_count") != M or prep_manifest.get("cell", {}).get("pair_count") != P:
        raise RuntimeError("Preparation support identity mismatch")
    pair_weeks_path = PREP / "pair_weeks.npy"
    host_path = PREP / "train_anomalies.npy"
    verify(pair_weeks_path, prep_manifest["files"]["pair_weeks.npy"]["sha256"])
    verify(host_path, prep_manifest["files"]["train_anomalies.npy"]["sha256"])
    verify(PREP / "Q_s.npy", prep_manifest["files"]["Q_s.npy"]["sha256"])
    verify(PREP / "Q_tau.npy", prep_manifest["files"]["Q_tau.npy"]["sha256"])
    verify(PREP / "J.npy", prep_manifest["files"]["J.npy"]["sha256"])
    verify(PREP / "sensor_indices.npy", prep_manifest["files"]["sensor_indices.npy"]["sha256"])
    for relative in ("src/watermark/rp2_da/numerical_dictionary.py",
                     "src/watermark/rp2_da/detection_affine.py",
                     "scripts/rp2_da/materialize_detection_affine.py",
                     "src/watermark/rp2_da/phase_guard.py",
                     "src/watermark/rp2_da/phase2_guard.py"):
        verify(ROOT / relative)

    output_ref = str((OUTPUT / "checkpoint_record.json").relative_to(ROOT))
    guard = Phase2Guard(runtime=RuntimeEnvironmentIdentity(), deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    for parent in (OUTPUT, *OUTPUT.parents):
        if parent.is_symlink():
            raise RuntimeError("Output must not be redirected")
    resume_existing = (OUTPUT / "A_detection.npy").is_file() and (OUTPUT / "r_detection.npy").is_file()
    if OUTPUT.exists() and not resume_existing:
        raise RuntimeError("An incomplete detection-affine output directory exists without complete map files")
    if not OUTPUT.exists():
        OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    OUTPUT.chmod(0o700)
    boundary = {name: False for name in (
        "candidate_generated", "solver_imported", "solver_executed", "embedding_executed",
        "detection_executed", "evaluation_executed", "test_access", "validation_workflow",
        "confirmation_workflow", "raw_key_read", "raw_oisst_read",
    )}
    checkpoint = {
        "checkpoint_id": "RP2_CORE_EXACT_DETECTION_AFFINE_MAP",
        "cell_id": CELL, "status": "RUNNING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": input_hashes, "execution_boundary": boundary,
        "scientific_claim": "none", "solver_ready_claim": False,
        "resume_existing_complete_map": resume_existing,
    }
    write_json(OUTPUT / "checkpoint_record.json", checkpoint)
    partial_a = OUTPUT / "A_detection.npy.partial"
    partial_r = OUTPUT / "r_detection.npy.partial"
    try:
        import multiprocessing as mp
        import numpy as np

        operator = CanonicalDictionaryOperator.from_table(PREP, table_path)
        pair_weeks = np.load(pair_weeks_path, allow_pickle=False)
        host = np.load(host_path, mmap_mode="r", allow_pickle=False)
        if host.shape != (N, M) or host.dtype != np.dtype("float64"):
            raise RuntimeError("Host preparation must be float64 with canonical support")
        slices = bit_slices(operator)
        rows, columns = affine_dimensions(operator)
        if (rows, columns) != (int(operator.carrier_offsets[-1]), DIMENSION):
            raise RuntimeError("Detection affine dimensions are inconsistent")
        if pair_weeks.shape != (P, 2) or pair_weeks.dtype != np.dtype("int64"):
            raise RuntimeError("Canonical pair schedule has wrong shape/precision")

        generation_workers = min(8, os.cpu_count() or 1)
        if resume_existing:
            # The previous run completed all columns and failed only while
            # opening a second 141GB mapping under the address-space limit.
            # Reuse one read-only mapping; do not regenerate any column.
            affine = np.load(OUTPUT / "A_detection.npy", mmap_mode="r", allow_pickle=False)
            offset = np.load(OUTPUT / "r_detection.npy", mmap_mode="r", allow_pickle=False)
            workers = generation_workers
        else:
            # Offset is the direct host construction, kept separate from A so
            # the affine map is auditable and callers can read each bit slice by offset.
            r_map = np.lib.format.open_memmap(partial_r, mode="w+", dtype=np.float64, shape=(rows,))
            r_map[:] = _host_offset(host, pair_weeks, operator, slices)
            r_map.flush()
            del r_map

            a_map = np.lib.format.open_memmap(partial_a, mode="w+", dtype=np.float64,
                                              shape=(rows, columns), fortran_order=True)
            workers = generation_workers
            context = mp.get_context("fork")
            state = (operator, pair_weeks, slices, a_map)
            with context.Pool(processes=workers, initializer=_init_affine_worker, initargs=(state,)) as pool:
                for completed, column in enumerate(pool.imap(_affine_worker, range(columns), chunksize=1), start=1):
                    if column != completed - 1:
                        raise RuntimeError("Detection affine columns were not produced in canonical order")
                    if completed == 1 or completed % 10 == 0:
                        print(json.dumps({"columns": completed, "total": columns,
                                          "elapsed_seconds": round(time.monotonic() - started, 2),
                                          "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}), flush=True)
            a_map.flush()
            # Keep this single mapping alive for validation.  Opening another
            # 141GB view while it remains live can exceed RLIMIT_AS.
            affine = a_map
            partial_a.replace(OUTPUT / "A_detection.npy")
            partial_r.replace(OUTPUT / "r_detection.npy")
            (OUTPUT / "A_detection.npy").chmod(0o600)
            (OUTPUT / "r_detection.npy").chmod(0o600)
            offset = np.load(OUTPUT / "r_detection.npy", mmap_mode="r", allow_pickle=False)
        if affine.shape != (rows, columns) or affine.dtype != np.dtype("float64"):
            raise RuntimeError("A_detection read-back shape/precision mismatch")
        if offset.shape != (rows,) or offset.dtype != np.dtype("float64"):
            raise RuntimeError("r_detection read-back shape/precision mismatch")
        rng = np.random.Generator(np.random.PCG64(VALIDATION_SEED))
        validation = _validate_affine(host, pair_weeks, operator, slices, affine, offset, rng)
        del affine, offset, host

        bit_metadata = {
            "bit_count": CODED_BITS, "coefficient_dimension": DIMENSION, "dtype": "float64",
            "cell_id": CELL, "workflow_id": "OISST_LSTM_SDEIM_LOCKED", "key_id": "embed_001",
            "payload_id": "OISSTV21", "payload_bit_order": "msb_first", "repetition": 3,
            "coded_signs": operator.coded_signs.astype(int).tolist(),
            "carrier_sign_semantics": "native V1 balanced PN multiplied by keyed pair sign; coded payload sign is applied by detector score",
            "row_order": "coded_bit_id, global_pair_id, native keyed partition order",
            "bit_slices": [{"bit_id": item.bit_id, "start": item.start, "stop": item.stop,
                            "pairs": item.pairs, "per_pair_count": item.per_pair_count,
                            "total_count": item.total_count} for item in slices],
            "total_rows": rows, "pair_count": P, "spatial_support": N, "temporal_support": M,
            "pair_schedule": "preparation/pair_weeks.npy; global IDs 0..831; six-week remainder excluded",
            "pair_difference": "0.5 * (T[:,t1] - T[:,t2])",
            "centering": "within each coded-bit keyed partition, independently for each global pair",
            "support_identity": "canonical OISST Original Train preparation; N=44219, M=1670, P=832",
            "carrier_table_sha256": dictionary_manifest["operator"]["table_sha256"],
            "dictionary_ordering": dictionary_manifest["ordering_id"],
            "key_binding_reference": {"path": str(binding_path.relative_to(ROOT)), "sha256": input_hashes[str(binding_path.relative_to(ROOT))], "raw_key_exported": False},
        }
        normalization_metadata = {
            "detector": "blind_paired_difference_normalized_correlation_v1",
            "affine_scope": "pre-score construction vector h_j; no nonlinear score denominator is materialized",
            "numerator": "sum over rows in each bit slice of h_j(T+Delta)",
            "score_denominator": "sqrt(sum(h_j(T+Delta)^2) * count_j)",
            "count_rule": "count_j = total rows in the bit slice; per-pair count is retained in bit metadata",
            "degenerate_score_rule": "score is zero when energy or count is zero",
            "payload_matching": "coded score multiplied by V1 payload coded sign after construction",
            "normalization_precision": "float64",
            "host_reference": {"path": str(host_path.relative_to(ROOT)), "sha256": input_hashes[str(host_path.relative_to(ROOT))], "source_role": "original_train_full_preparation"},
        }
        files = {}
        for name in ("A_detection.npy", "r_detection.npy"):
            path = OUTPUT / name
            files[name] = {"sha256": sha256(path), "shape": [rows, columns] if name.startswith("A_") else [rows],
                           "dtype": "float64", "bytes": path.stat().st_size, "storage_order": "Fortran" if name.startswith("A_") else "C"}
        bit_metadata_path = OUTPUT / "bit_metadata.json"
        normalization_path = OUTPUT / "normalization_metadata.json"
        write_json(bit_metadata_path, bit_metadata)
        write_json(normalization_path, normalization_metadata)
        files["bit_metadata.json"] = {"sha256": sha256(bit_metadata_path)}
        files["normalization_metadata.json"] = {"sha256": sha256(normalization_path)}
        diagnostics = {
            "status": "PASS", "validation": validation,
            "shape": {"A_detection": [rows, columns], "r_detection": [rows]},
            "dtype": "float64", "storage_order": {"A_detection": "Fortran", "r_detection": "C"},
            "worker_count": workers, "full_field_outputs_retained_at_once": workers,
            "full_dictionary_materialized": False, "random_approximation": False,
            "linearized_approximation": False, "surrogate_detection": False,
            "post_construction_detection_gate_substitution": False,
            "source_host": "float64 train_anomalies preparation; no OISST/Test path opened",
            "v1_semantics": {"payload_construction": "retained in coded_sign metadata",
                             "pair_schedule": "retained from pair_weeks.npy",
                             "centering": "retained per keyed bit partition and pair",
                             "normalization": "retained as separate score metadata",
                             "count_handling": "retained per bit and per pair",
                             "sign_convention": "carrier PN * pair sign; payload sign applied at score"},
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "input_hashes": input_hashes,
        }
        diagnostics_path = OUTPUT / "affine_validation_diagnostics.json"
        write_json(diagnostics_path, diagnostics)
        files["affine_validation_diagnostics.json"] = {"sha256": sha256(diagnostics_path)}
        checkpoint.update(status="COMPLETE", files=files, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                          validation=validation, remaining_scope="Clarabel solve, candidate generation and scientific evaluation not performed")
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT), "rows": rows,
                          "columns": columns, "validation": validation}), flush=True)
    except BaseException as exc:
        for path in (partial_a, partial_r):
            _remove_if_exists(path)
        checkpoint.update(status="FAILED", error_type=type(exc).__name__, error=str(exc),
                          elapsed_seconds=time.monotonic() - started)
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
