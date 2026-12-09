"""Reduced-payload RP2 TASK_OFF feasibility demonstration.

This is a deliberately separate development-feasibility profile.  It keeps
the locked dictionary, RMS constraint, exact V1 bit SOC semantics, and the
original spectral condition as a mandatory acceptance gate.  The frozen
attempt terminated without an eligible primal solution; no spectral or
candidate gates were executed.  Only the payload feasibility scope is reduced
to the preregistered coded bits 0--15.  Full 240-bit recovery and downstream
evaluation remain outside this profile.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
SOURCE = BASE / "final_solve/taskoff_s70_first_v1"
SCALED = BASE / "scaled_resolve/taskoff_s70_scaled_v1"
PREP = BASE / "preparation/canonical_taskoff_s70"
DIC = BASE / "dictionary/taskoff_s70_v1"
DET = BASE / "detection_soc_compressed/taskoff_s70_v1"
CLOSURE = BASE / "dependency_closure/taskoff_s70_v1"
OUT = BASE / "reduced_payload_feasibility/taskoff_s70_first16_v2"
BITS = tuple(range(16))
DIM = 480
FULL_BITS = 240
SOC_DIM = 482
RMS_ROWS = 481
TOL = 1e-8
THRESHOLD_MARGIN = 0.1
CAP = 64 * 1024**3
WALL = 21600


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(Path(path).read_text())


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)
    path.chmod(0o600)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def cone_residual(vector, cones):
    import numpy as np
    cursor = 0
    absolute = 0.0
    relative = 0.0
    for cone in cones:
        block = vector[cursor:cursor + cone["dimension"]]
        if cone["type"] == "SecondOrderConeT":
            violation = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        else:
            violation = max(0.0, -float(np.min(block)))
        absolute = max(absolute, violation)
        relative = max(relative, violation / max(1.0, float(np.linalg.norm(block))))
        cursor += cone["dimension"]
    require(cursor == len(vector), "Cone dimension mismatch")
    return {"max_absolute_violation": absolute, "max_relative_violation": relative}


def certificate(A, b, cones, dual, scales):
    import numpy as np
    y = np.asarray(dual, dtype=np.float64) * scales
    b_original = b / scales
    bdot = float(b_original @ y)
    at = A.T @ (y / scales)
    membership = cone_residual(y, cones)
    residual = float(np.linalg.norm(at)) / max(-bdot, np.finfo(float).tiny)
    passed = bdot < -TOL and residual <= TOL and membership["max_relative_violation"] <= TOL
    return {
        "status": "PASS" if passed else "FAIL",
        "b_dot_dual": bdot,
        "A_transpose_dual_norm": float(np.linalg.norm(at)),
        "stationarity_over_negative_bdot": residual,
        "dual_cone": membership,
        "tolerance": TOL,
        "scope": "reduced FIRST16_CODED_BITS profile",
    }


def worker():
    start = time.monotonic()
    stage = "preflight"
    solver_calls = 0
    inputs = {}
    signatures = {}

    def verify(path: Path, expected: str | None = None) -> str:
        value = digest(path)
        if expected is not None:
            require(value == expected, f"Input digest mismatch: {path}")
        info = path.stat()
        inputs[str(path)] = value
        signatures[str(path)] = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return value

    def finish(state: str, reason: str, **extra) -> None:
        record = {
            "cell_id": CELL,
            "profile": "TASK_OFF_REDUCED_PAYLOAD",
            "payload_subset_id": "FIRST16_CODED_BITS",
            "coded_bit_ids": list(BITS),
            "seed": 70,
            "key_id": "embed_001",
            "final_feasibility_state": state,
            "reason": reason,
            "candidate_generated": False,
            "independent_hard_gates": {
                gate: {"status": "NOT_EXECUTED", "reason": "no independently eligible primal solution"}
                for gate in ("exact_detection_subset", "strict_nondegeneracy", "Dproj", "Dsv", "Dspec",
                             "original_dominant_order", "RMS", "max_abs", "CPQR_kernel", "float64_readback")
            },
            "scientific_effectiveness_claim": False,
            "full_payload_recovery_claim": False,
            "test_access": False,
            "validation_workflow": False,
            "confirmation_workflow": False,
            "final_lstm_evaluation": False,
            "full_rp2_da": False,
            **extra,
        }
        write(OUT / "feasibility_record.json", record)
        if state != "FEASIBLE_VERIFIED":
            write(OUT / "failure_record.json", record)
        print(json.dumps(clean(record)), flush=True)

    try:
        from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
        from src.watermark.rp2_da.phase2_guard import (
            CudaDeterministicPolicy,
            LockIdentity,
            Phase2Action,
            Phase2Guard,
        )
        limits = establish_resources()
        lock = LockIdentity()
        for name, sha in (
            (lock.scientific_lock_id, lock.scientific_lock_sha256),
            (lock.execution_lock_id, lock.execution_lock_sha256),
            (lock.runtime_record_id, lock.runtime_record_sha256),
        ):
            verify(ROOT / "docs" / (name + ".md"), sha)
        verify(Path(__file__))
        policy = CudaDeterministicPolicy()
        runtime, versions, torch = observe_runtime(policy)
        device = apply_policy_and_bind(
            torch, runtime, policy, 0,
            requested_uuid="0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c",
        )
        guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
        output_ref = str(OUT.relative_to(ROOT))
        guard.authorize(output_path=output_ref)
        guard.require(Phase2Action.SOLVER_EXECUTION, output_path=output_ref)
        guard.require(Phase2Action.CANDIDATE_ASSEMBLY, output_path=output_ref)
        guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=output_ref)
        import numpy as np
        from scipy import sparse
        import clarabel
        require(clarabel.__version__ == "0.11.1", "Clarabel version mismatch")
        write(OUT / "payload_subset_manifest.json", {
            "status": "FROZEN",
            "profile": "TASK_OFF_REDUCED_PAYLOAD",
            "payload_subset_id": "FIRST16_CODED_BITS",
            "coded_bit_ids": list(BITS),
            "selection_rule": "pre-registered lowest-index coded bits 0 through 15",
            "selection_before_solver": True,
            "detection_semantics": "exact V1 compressed SOC inherited unchanged",
            "full_240_bit_recovery": False,
            "scientific_effectiveness_claim": False,
            "cell_id": CELL,
            "support": {"M": 1670, "P": 832, "N": 44219},
            "dictionary_dimension": DIM,
            "key_id": "embed_001",
            "seed": 70,
            "test_access": False,
        })

        det_checkpoint = read(DET / "checkpoint_record.json")
        require(det_checkpoint["status"] == "COMPLETE", "Compressed detection incomplete")
        require(read(DET / "equivalence_validation.json")["status"] == "PASS", "Detection equivalence failed")
        rep = read(BASE / "representation_soc/taskoff_s70_v1/representation_validation.json")
        require(rep["status"] == "PASS" and rep["structural_factors"]["status"] == "PASS",
                "Representation structural validation failed")
        verify(CLOSURE / "key_binding.json", "d221340df93f757b7feca5599bf69e003c78f03f77248c4ac2157b20480ec86a")
        binding = read(CLOSURE / "key_binding.json")
        require(binding["status"] == "VERIFIED" and binding["key_id"] == "embed_001",
                "Key binding is not verified")
        verify(CLOSURE / "dominant_order_certificate.json", "9d21596717d67d9a743d80e8f88aafd562d68a5a67e6302cb2611dd28324b52a")
        certificate_record = read(CLOSURE / "dominant_order_certificate.json")
        require(certificate_record["status"] == "CERTIFIED", "Dominant-order certificate is not certified")
        verify(PREP / "preparation_manifest.json")
        prep = read(PREP / "preparation_manifest.json")
        require(prep["preparation_status"] == "COMPLETE" and not prep["test_access"], "Preparation contract failed")
        verify(SOURCE / "P.npz")
        verify(SOURCE / "q.npy")
        verify(SCALED / "A.npz")
        verify(SCALED / "b.npy")
        verify(SCALED / "scaling_manifest.json")

        A_full = sparse.load_npz(SCALED / "A.npz").tocsc()
        b_full = np.load(SCALED / "b.npy", allow_pickle=False).astype(np.float64, copy=False)
        scale_manifest = read(SCALED / "scaling_manifest.json")
        full_det_rows = FULL_BITS * SOC_DIM
        floor_start = full_det_rows
        rms_start = floor_start + FULL_BITS
        soc_rows = np.concatenate([
            np.arange(bit * SOC_DIM, (bit + 1) * SOC_DIM, dtype=np.int64) for bit in BITS
        ])
        floor_rows = floor_start + np.asarray(BITS, dtype=np.int64)
        rms_rows = rms_start + np.arange(RMS_ROWS, dtype=np.int64)
        selected_rows = np.concatenate((soc_rows, floor_rows, rms_rows))
        A = A_full[selected_rows, :].tocsc()
        b = b_full[selected_rows].copy()
        scales = np.concatenate((
            np.asarray([scale_manifest["detection"][bit]["scalar"] for bit in BITS for _ in range(SOC_DIM)]),
            np.asarray([scale_manifest["floors"][bit]["scalar"] for bit in BITS]),
            np.repeat(scale_manifest["other_cones"][0]["scalar"], RMS_ROWS),
        )).astype(np.float64)
        require(A.shape == (len(BITS) * SOC_DIM + len(BITS) + RMS_ROWS, DIM), "Reduced A shape mismatch")
        require(b.shape == (A.shape[0],) and scales.shape == b.shape, "Reduced b/scales mismatch")
        require(A.dtype == np.float64 and b.dtype == np.float64, "Reduced formulation must be float64")
        np.save(OUT / "b.npy", b, allow_pickle=False)
        sparse.save_npz(OUT / "A.npz", A, compressed=False)
        P = sparse.load_npz(SOURCE / "P.npz").tocsc()
        q = np.load(SOURCE / "q.npy", allow_pickle=False).astype(np.float64, copy=False)
        require(P.shape == (DIM, DIM) and q.shape == (DIM,), "Objective shape mismatch")
        sparse.save_npz(OUT / "P.npz", P, compressed=False)
        np.save(OUT / "q.npy", q, allow_pickle=False)
        write(OUT / "problem_manifest.json", {
            "status": "PRE_SOLVE_PASS",
            "cell_id": CELL,
            "profile": "TASK_OFF_REDUCED_PAYLOAD",
            "payload_subset_id": "FIRST16_CODED_BITS",
            "coded_bit_ids": list(BITS),
            "variable_dimension": DIM,
            "A_shape": list(A.shape),
            "A_nnz": int(A.nnz),
            "b_shape": list(b.shape),
            "cones_before_cuts": {
                "detection_soc": len(BITS), "floor": len(BITS), "rms_soc": 1, "dominant_trust_ball": 0
            },
            "representation_structural_parameterization": True,
            "original_dominant_order": "deterministic separation cuts and independent exact read-back",
            "trust_ball_used": False,
            "objective_source": str((SOURCE / "P.npz").relative_to(ROOT)),
            "dtype": "float64",
            "solver": {"backend": "Clarabel", "version": "0.11.1", "fallback": False},
            "test_access": False,
        })

        # Only the initial outer relaxation was needed by this frozen attempt:
        # the solve produced no eligible primal point.  A spectral residual at
        # one Ritz pair is NOT a global upper bound, and metadata declarations
        # are NOT read-back gates.  Never accept a candidate through either.
        settings = clarabel.DefaultSettings()
        for name, value in read(SOURCE / "solver_settings.json").items():
            if name != "time_limit":
                setattr(settings, name, value)
        cones = ([{"type": "SecondOrderConeT", "dimension": SOC_DIM, "role": "detection", "bit_id": bit}
                  for bit in BITS]
                 + [{"type": "NonnegativeConeT", "dimension": 1, "role": "nondegeneracy_floor", "bit_id": bit}
                    for bit in BITS]
                 + [{"type": "SecondOrderConeT", "dimension": RMS_ROWS, "role": "rms"}])
        cone_objects = [getattr(clarabel, c["type"])(c["dimension"]) for c in cones]
        require(sum(c["dimension"] for c in cones) == len(b), "Cone row sum mismatch")
        write(OUT / "cone_list.json", {"cones": cones})
        stage = "solver"
        solver = clarabel.DefaultSolver(P, q, A, b, cone_objects, settings)
        solver_calls += 1
        sol = solver.solve()
        info = solver.get_info()
        status = str(sol.status)
        x = np.asarray(sol.x, dtype=np.float64)
        dual = np.asarray(sol.z, dtype=np.float64)
        np.savez(OUT / "solver_returned_vectors.npz", x=x, dual=dual,
                 slack=np.asarray(sol.s, dtype=np.float64))
        record = {
            "iteration": 0, "clarabel_status": status, "iterations": int(sol.iterations),
            "solve_seconds": float(sol.solve_time), "res_primal": float(info.res_primal),
            "res_dual": float(info.res_dual), "gap_abs": float(info.gap_abs),
            "gap_rel": float(info.gap_rel), "row_count": int(A.shape[0]), "cut_count": 0,
            "formulation_scope": "reduced detection plus RMS outer relaxation of original spectral constraint",
        }
        if status in ("PrimalInfeasible", "AlmostPrimalInfeasible"):
            cert = certificate(A, b, cones, dual, scales)
            record["certificate"] = cert
            write(OUT / "iteration_records.json", {"records": [record]})
            finish("INFEASIBLE_CERTIFIED" if cert["status"] == "PASS" else "SOLVER_NOT_CONVERGED",
                   "independent reduced-profile infeasibility certificate" if cert["status"] == "PASS"
                   else "Clarabel termination/certificate inconclusive", solver=record, certificate=cert)
        else:
            write(OUT / "iteration_records.json", {"records": [record]})
            # Do not fabricate spectral, Dproj/Dsv/Dspec, detection, or
            # serialization PASS records.  This failure-reproduction entry
            # cannot certify future primal witnesses without real read-back.
            finish("SOLVER_NOT_CONVERGED",
                   "No completed independent hard-gate path in this frozen failure-reproduction entry",
                   solver=record, primal_returned=status in ("Solved", "AlmostSolved"))
    except BaseException as exc:
        finish("DATA_CONTRACT_MISMATCH" if stage == "preflight" else "SOLVER_NOT_CONVERGED",
               f"{stage}: {type(exc).__name__}: {exc}", solver_calls=solver_calls,
               candidate_generated=False)
        raise
    finally:
        signal.alarm(0)
        unchanged = {}
        for path, old in signatures.items():
            try:
                now = Path(path).stat()
                unchanged[path] = (now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns) == old
            except FileNotFoundError:
                unchanged[path] = False
        write(OUT / "checkpoint_record.json", {
            "status": "COMPLETE", "cell_id": CELL,
            "profile": "TASK_OFF_REDUCED_PAYLOAD", "payload_subset_id": "FIRST16_CODED_BITS",
            "solver_calls": solver_calls, "input_sha256": inputs,
            "protected_inputs_unchanged": unchanged,
            "elapsed_seconds": time.monotonic() - start,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "candidate_generated": (OUT / "candidate_delta.npy").exists(),
            "test_access": False, "full_rp2_da": False, "lock_modified": False,
        })


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--worker"]:
        worker()
        return
    require(not sys.argv[1:], "No alternate settings or retry is supported")
    require(not OUT.exists(), "Reduced profile output already exists; refusing overwrite")
    OUT.mkdir(parents=True, mode=0o700)
    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    begin = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker"],
                             env=env, start_new_session=True)
    peak = 0
    reason = None
    while child.poll() is None:
        try:
            lines = Path(f"/proc/{child.pid}/status").read_text().splitlines()
            memory = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in lines
                      if line.startswith(("VmRSS:", "VmHWM:"))}
            peak = max(peak, memory.get("VmRSS", 0), memory.get("VmHWM", 0))
            if peak > CAP or time.monotonic() - begin > WALL:
                reason = "64 GiB memory limit" if peak > CAP else "6 hour wall limit"
                os.killpg(child.pid, signal.SIGKILL)
                break
        except FileNotFoundError:
            pass
        time.sleep(0.2)
    code = child.wait()
    write(OUT / "resource_record.json", {
        "peak_rss_bytes": peak, "wall_seconds": time.monotonic() - begin,
        "rss_cap_bytes": CAP, "wall_cap_seconds": WALL, "exit_code": code,
        "limit_reason": reason, "solver_processes": 1,
    })
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
