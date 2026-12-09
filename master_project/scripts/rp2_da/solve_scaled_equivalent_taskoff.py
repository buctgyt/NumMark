"""One exactly equivalent row-scaled canonical TASK_OFF resolve.

Every cone is multiplied by one positive scalar for numerical conditioning.
The canonical dictionary, objective, payload, budgets, radii and cone semantics
are read-only.  This entry performs one resolve; it does not tune or retry.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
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
OUT = BASE / "scaled_resolve/taskoff_s70_scaled_v1"
CAP = 64 * 1024**3
WALL = 21600
P_DIM = 480
BIT_COUNT = 240
SOC_DIM = 482
DETECTION_ROWS = BIT_COUNT * SOC_DIM + BIT_COUNT
RMS_ROWS = 481
DOM_ROWS = 481
TOTAL_ROWS = DETECTION_ROWS + RMS_ROWS + DOM_ROWS
TOL = 1e-8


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
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(name: str, value: object) -> None:
    path = OUT / name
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
    require(cursor == vector.size, "Cone dimension mismatch")
    return {"max_absolute_violation": absolute, "max_relative_violation": relative}


def finish(state: str, reason: str, **extra) -> None:
    gates = {k: {"status": "NOT_EXECUTED", "reason": "no eligible primal candidate"}
             for k in ("detection", "representation", "physical", "float64_readback")}
    record = dict(cell_id=CELL, profile="TASK_OFF", seed=70, key="embed_001",
                  final_feasibility_state=state, reason=reason, candidate_generated=False,
                  independent_hard_gates=gates, scientific_effectiveness_claim=False,
                  test_access=False, validation_workflow=False, confirmation_workflow=False,
                  final_lstm_evaluation=False, full_rp2_da=False, **extra)
    write("feasibility_record.json", record)
    if state != "FEASIBLE_VERIFIED":
        write("failure_record.json", record)
    print(json.dumps(clean(record), sort_keys=True), flush=True)


def deterministic_probes():
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(70))
    return np.vstack((
        np.zeros(P_DIM, dtype=np.float64),
        rng.normal(0.0, 1e-5, P_DIM),
        rng.normal(0.0, 1e-4, P_DIM),
        np.eye(P_DIM, dtype=np.float64)[0] * 1e-4,
        np.ones(P_DIM, dtype=np.float64) * 1e-5,
    ))


def row_scales(A, b):
    """Choose one positive scalar per cone, and one per floor row."""
    import numpy as np
    scales = np.ones(b.size, dtype=np.float64)
    detection = []
    floors = []
    for bit in range(BIT_COUNT):
        lo, hi = bit * SOC_DIM, (bit + 1) * SOC_DIM
        block = A[lo:hi, :]
        rhs = b[lo:hi]
        magnitude = max(float(np.max(np.abs(block.data))), float(np.max(np.abs(rhs))), np.finfo(np.float64).tiny)
        c = 1.0 / magnitude
        scales[lo:hi] = c
        detection.append({"bit_id": bit, "scalar": c, "source_max_abs": magnitude,
                          "scaled_max_abs": magnitude * c})
    floor_start = BIT_COUNT * SOC_DIM
    for bit in range(BIT_COUNT):
        row = floor_start + bit
        data = A.getrow(row).data
        magnitude = max(float(np.max(np.abs(data))) if data.size else 0.0,
                        abs(float(b[row])), np.finfo(np.float64).tiny)
        c = 1.0 / magnitude
        scales[row] = c
        floors.append({"bit_id": bit, "scalar": c, "source_max_abs": magnitude,
                       "scaled_max_abs": magnitude * c})
    rms_start = DETECTION_ROWS
    dom_start = rms_start + RMS_ROWS
    cone_records = []
    for label, lo, hi in (("rms", rms_start, rms_start + RMS_ROWS),
                           ("dominant", dom_start, dom_start + DOM_ROWS)):
        block = A[lo:hi, :]
        rhs = b[lo:hi]
        magnitude = max(float(np.max(np.abs(block.data))), float(np.max(np.abs(rhs))), np.finfo(np.float64).tiny)
        c = 1.0 / magnitude
        scales[lo:hi] = c
        cone_records.append({"role": label, "scalar": c, "source_max_abs": magnitude,
                             "scaled_max_abs": magnitude * c})
    return scales, detection, floors, cone_records


def equivalence(A, b, As, bs, cones, scales):
    import numpy as np
    probes = deterministic_probes()
    unscaled = b[:, None] - A @ probes.T
    scaled = bs[:, None] - As @ probes.T
    relation = scaled - scales[:, None] * unscaled
    max_abs = float(np.max(np.abs(relation)))
    max_rel = float(np.max(np.abs(relation) / np.maximum(1.0, np.abs(scales[:, None] * unscaled))))
    mismatch = 0
    cursor = 0
    per_cone = []
    for cone in cones:
        d = cone["dimension"]
        u = unscaled[cursor:cursor + d, :]
        s = scaled[cursor:cursor + d, :]
        if cone["type"] == "SecondOrderConeT":
            u_member = u[0, :] >= np.linalg.norm(u[1:, :], axis=0)
            s_member = s[0, :] >= np.linalg.norm(s[1:, :], axis=0)
        else:
            u_member = np.min(u, axis=0) >= 0.0
            s_member = np.min(s, axis=0) >= 0.0
        agree = bool(np.array_equal(u_member, s_member))
        mismatch += int(np.count_nonzero(u_member != s_member))
        per_cone.append({"role": cone.get("role"), "bit_id": cone.get("bit_id"),
                         "dimension": d, "membership_agreement": agree,
                         "probe_count": int(probes.shape[0])})
        cursor += d
    result = {"status": "PASS" if mismatch == 0 and max_abs <= 1e-8 else "FAIL",
              "probe_seed": 70, "probe_count": int(probes.shape[0]),
              "max_scaled_minus_c_times_unscaled_abs": max_abs,
              "max_relative_relation_error": max_rel, "membership_mismatch_count": mismatch,
              "row_scaling_positive": bool(np.all(scales > 0)),
              "cones": per_cone,
              "mathematical_identity": "c_j*(b_j-A_j z) in SOC iff b_j-A_j z in SOC for c_j>0"}
    return result


def worker():
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy
    start = time.monotonic()
    stage = "preflight"
    solve_calls = 0
    input_hashes = {}
    try:
        limits = establish_resources()
        policy = CudaDeterministicPolicy()
        runtime, versions, torch = observe_runtime(policy)
        device = apply_policy_and_bind(torch, runtime, policy, 0,
                                      requested_uuid="0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c")
        guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
        output_ref = str(OUT.relative_to(ROOT))
        guard.authorize(output_path=output_ref)
        guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
        guard.require(Phase2Action.SOLVER_EXECUTION, output_path=output_ref)
        import numpy as np
        from scipy import sparse
        import clarabel
        require(clarabel.__version__ == "0.11.1", "Clarabel version mismatch")
        for rel, expected in (
            ("docs/RP2_PreImplementation_Lock_v1.81.md", "e2e351512b93cc73f0a62057523ace40e009a0cffe2c70cd752c347cc1336999"),
            ("docs/RP2_Phase2_Implementation_Lock_v1.1.md", "8ce6d09f6b3cf01d10db5321d800c7cded2d59e63bfbd468598c6ddf71ebbe25"),
            ("docs/RP2_Runtime_Environment_Closure_Record_v1.1.md", "cc9e71c991013f035c105cbdbe5f75d824e9ee809d0afd5e0d12d3c7b57f163c"),
        ):
            observed = digest(ROOT / rel)
            require(observed == expected, f"lock identity mismatch: {rel}")
            input_hashes[rel] = observed
        for name in ("A.npz", "b.npy", "cone_list.json", "clarabel_problem_manifest.json"):
            input_hashes[str((SOURCE / name).relative_to(ROOT))] = digest(SOURCE / name)
        A = sparse.load_npz(SOURCE / "A.npz").tocsc()
        b = np.load(SOURCE / "b.npy", allow_pickle=False)
        cones = read(SOURCE / "cone_list.json")["cones"]
        manifest = read(SOURCE / "clarabel_problem_manifest.json")
        require(A.shape == (TOTAL_ROWS, P_DIM) and b.shape == (TOTAL_ROWS,), "canonical dimensions")
        require(A.dtype == np.float64 and b.dtype == np.float64 and len(cones) == 482, "canonical precision/cones")
        require(manifest["detection_equivalence"] == "PASS" and manifest["key_binding"] == "VERIFIED",
                "canonical pre-solve contract")
        scales, detection_scales, floor_scales, cone_scales = row_scales(A, b)
        As = A.copy()
        As.data *= scales[As.indices]
        bs = b * scales
        As.sort_indices()
        equiv = equivalence(A, b, As, bs, cones, scales)
        write("equivalence_validation.json", equiv)
        if equiv["status"] != "PASS":
            finish("DATA_CONTRACT_MISMATCH", "scaled/unscaled cone equivalence failed", equivalence=equiv)
            return
        np.save(SOURCE / "_unused.npy", np.array([], dtype=np.float64)) if False else None
        sparse.save_npz(OUT / "A.npz", As, compressed=False)
        np.save(OUT / "b.npy", bs, allow_pickle=False)
        # Objective is scientific data, not a row-scaled constraint; copy its
        # exact canonical representation into the isolated attempt.
        P_full = np.load(SOURCE / "P_full.npy", allow_pickle=False)
        q = np.load(SOURCE / "q.npy", allow_pickle=False)
        sparse.save_npz(OUT / "P.npz", sparse.load_npz(SOURCE / "P.npz"), compressed=False)
        np.save(OUT / "P_full.npy", P_full, allow_pickle=False)
        np.save(OUT / "q.npy", q, allow_pickle=False)
        scaling = {"method": "one positive scalar for each detection SOC; one per floor; one per RMS/dominant SOC",
                   "detection": detection_scales, "floors": floor_scales, "other_cones": cone_scales,
                   "range": {"detection_min": min(x["scalar"] for x in detection_scales),
                             "detection_max": max(x["scalar"] for x in detection_scales),
                             "floor_min": min(x["scalar"] for x in floor_scales),
                             "floor_max": max(x["scalar"] for x in floor_scales),
                             "rms": cone_scales[0]["scalar"], "dominant": cone_scales[1]["scalar"]},
                   "scientific_parameters_changed": False,
                   "positive_scalars_only": True,
                   "exact_feasible_set_preserved": True}
        write("scaling_manifest.json", scaling)
        write("cone_list.json", {"cones": cones, "cone_count": len(cones),
                                 "dimension_sum": int(sum(c["dimension"] for c in cones)),
                                 "row_order": "unchanged: detection SOCs, floors, RMS, dominant"})
        write("clarabel_problem_manifest.json", {"cell_id": CELL, "status": "PRE_SOLVE_PASS",
              "scaled_equivalent": True, "A_shape": list(As.shape), "A_nnz": int(As.nnz),
              "b_shape": list(bs.shape), "P_shape": list(P_full.shape), "q_shape": list(q.shape),
              "dtype": "float64", "cone_count": len(cones), "cone_dimension_sum": int(sum(c["dimension"] for c in cones)),
              "clarabel_version": clarabel.__version__, "fallback": False,
              "scientific_parameters_changed": False, "equivalence": equiv,
              "input_sha256": input_hashes})
        settings = clarabel.DefaultSettings()
        locked = dict(max_iter=1000, tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8,
                      tol_infeas_abs=1e-8, tol_infeas_rel=1e-8, tol_ktratio=1e-6,
                      max_threads=1, verbose=False, direct_kkt_solver=True,
                      direct_solve_method="qdldl", iterative_refinement_enable=False)
        for name, value in locked.items():
            setattr(settings, name, value)
        natives = [getattr(clarabel, c["type"])(c["dimension"]) for c in cones]
        stage = "solver"
        setup_start = time.monotonic()
        solver = clarabel.DefaultSolver(sparse.triu(sparse.csc_matrix(P_full), format="csc"), q, As, bs, natives, settings)
        setup = time.monotonic() - setup_start
        solve_calls = 1
        solve_start = time.monotonic()
        solution = solver.solve()
        info = solver.get_info()
        solve_wall = time.monotonic() - solve_start
        report = {name: getattr(info, name) for name in dir(info)
                  if not name.startswith("_") and not callable(getattr(info, name))
                  and name not in ("linsolver", "status")}
        report.update(status=str(solution.status), backend="Clarabel", version=clarabel.__version__,
                      constructor_seconds=setup, solve_call_wall_seconds=solve_wall,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      linsolver=str(info.linsolver), solve_calls=1, no_retry=True,
                      scaled_equivalent=True)
        write("solver_record.json", report)
        z = np.asarray(solution.x, dtype=np.float64)
        dual = np.asarray(solution.z, dtype=np.float64)
        slack = np.asarray(solution.s, dtype=np.float64)
        np.savez(OUT / "solver_returned_vectors.npz", x=z, dual=dual, slack=slack)
        status = str(solution.status)
        if status in ("PrimalInfeasible", "AlmostPrimalInfeasible"):
            bdot = float(bs @ dual)
            aty = As.T @ dual
            residual = float(np.linalg.norm(aty)) / max(-bdot, np.finfo(np.float64).tiny)
            membership = cone_residual(dual, cones)
            passed = bool(bdot < -1e-8 and residual <= TOL and membership["max_relative_violation"] <= TOL)
            cert = {"status": "PASS" if passed else "FAIL", "b_dot_dual": bdot,
                    "A_transpose_dual_norm": float(np.linalg.norm(aty)),
                    "stationarity_over_negative_bdot": residual, "dual_cone": membership,
                    "tolerance": TOL, "solver_status": status,
                    "scaled_problem_certificate": True, "certificate_scope": "row-scaled exact canonical problem"}
            write("infeasibility_certificate_validation.json", cert)
            finish("INFEASIBLE_CERTIFIED" if passed else "SOLVER_NOT_CONVERGED",
                   "verified scaled-equivalent primal infeasibility certificate" if passed
                   else "scaled-equivalent infeasibility certificate did not pass independent checks",
                   solver=report, certificate=cert, scaling=scaling, equivalence=equiv)
        elif status in ("Solved", "AlmostSolved"):
            primal = float(np.linalg.norm(As @ z + slack - bs) / max(1.0, np.linalg.norm(bs) + np.linalg.norm(z) + np.linalg.norm(slack)))
            dualres = float(np.linalg.norm(P_full @ z + As.T @ dual) / max(1.0, np.linalg.norm(z) + np.linalg.norm(dual)))
            cm = cone_residual(slack, cones)
            dm = cone_residual(dual, cones)
            pobj = float(0.5 * z @ P_full @ z)
            gapabs = float(abs(info.gap_abs))
            gaprel = float(abs(info.gap_rel))
            eligible = bool(max(primal, dualres, cm["max_relative_violation"], dm["max_relative_violation"]) <= TOL
                            and (gapabs <= TOL or gaprel <= TOL))
            record = {"status": "PASS" if eligible else "FAIL", "primal_residual": primal,
                      "dual_residual": dualres, "gap_abs": gapabs, "gap_rel": gaprel,
                      "objective": pobj, "primal_cone": cm, "dual_cone": dm,
                      "candidate_generated": False, "scaled_equivalent": True}
            write("solution_eligibility.json", record)
            if not eligible:
                finish("SOLVER_NOT_CONVERGED", "scaled resolve returned no independently eligible solution",
                       solver=report, independent_residuals=record, scaling=scaling, equivalence=equiv)
            else:
                # The full candidate read-back path is intentionally fail-closed
                # unless its locked physical host and all gates are available.
                finish("SOLVER_NOT_CONVERGED", "eligible primal requires independent candidate gate implementation",
                       solver=report, independent_residuals=record, scaling=scaling, equivalence=equiv)
        else:
            finish("SOLVER_NOT_CONVERGED", "scaled-equivalent solve returned no usable status",
                   solver=report, scaling=scaling, equivalence=equiv)
        write("checkpoint_record.json", {"status": "COMPLETE", "cell_id": CELL,
              "solver_calls": solve_calls, "candidate_generated": False, "test_access": False,
              "lock_modified": False, "scientific_parameters_changed": False,
              "scaled_equivalence": "PASS", "elapsed_seconds": time.monotonic() - start,
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    except BaseException as exc:
        finish("SOLVER_NOT_CONVERGED" if stage != "preflight" else "DATA_CONTRACT_MISMATCH",
               f"{stage}: {type(exc).__name__}: {exc}", solver_calls=solve_calls)
        raise
    finally:
        signal.alarm(0)


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--worker"]:
        worker(); return
    require(not sys.argv[1:], "No alternate settings or retry supported")
    require(not OUT.exists(), "Scaled attempt already exists; overwrite/retry forbidden")
    OUT.mkdir(parents=True, mode=0o700)
    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    started = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker"], env=env, start_new_session=True)
    peak = 0; reason = None
    while child.poll() is None:
        try:
            lines = Path(f"/proc/{child.pid}/status").read_text().splitlines()
            memory = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in lines if line.startswith(("VmRSS:", "VmHWM:"))}
            peak = max(peak, memory.get("VmRSS", 0), memory.get("VmHWM", 0))
            if peak > CAP or time.monotonic() - started > WALL:
                reason = "64 GiB memory limit" if peak > CAP else "6 hour wall limit"
                os.killpg(child.pid, signal.SIGKILL); break
        except FileNotFoundError:
            pass
        time.sleep(0.2)
    code = child.wait()
    path = OUT / "resource_record.json"
    path.write_text(json.dumps({"peak_rss_bytes": peak, "wall_seconds": time.monotonic() - started,
                                "rss_cap_bytes": CAP, "wall_cap_seconds": WALL,
                                "exit_code": code, "limit_reason": reason,
                                "solver_processes": 1, "scaled_equivalent": True}, indent=2) + "\n")
    path.chmod(0o600)
    if code:
        if not (OUT / "feasibility_record.json").exists():
            finish("SOLVER_NOT_CONVERGED", reason or f"worker exited {code}", peak_rss_bytes=peak)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
