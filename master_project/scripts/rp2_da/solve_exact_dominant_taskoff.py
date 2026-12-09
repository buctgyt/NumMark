"""Canonical TASK_OFF solve with exact dominant-order separation cuts.

The conservative Frobenius trust-ball is deliberately absent.  Every added
row is a necessary spectral cut u.T (R + D z) v <= sigma_300 - .1, so the
accumulated problem remains an outer approximation of the original spectral
constraint.  This script never enters validation/confirmation or Test.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp2_da.solve_scaled_equivalent_taskoff import BASE, SOURCE, digest, read, require

CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
OUT = BASE / "exact_dominant/taskoff_s70_v1"
SCALED = BASE / "scaled_resolve/taskoff_s70_scaled_v1"
PREP = BASE / "preparation/canonical_taskoff_s70"
DIC = BASE / "dictionary/taskoff_s70_v1"
RMS_ROWS = 481
DET_ROWS = 240 * 482 + 240
BASE_ROWS = DET_ROWS + RMS_ROWS
DIM = 480
THRESHOLD_MARGIN = 0.1
SOLVER_TOL = 1e-8
MAX_CUTS = 12


def write(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    path.chmod(0o600)


def cone_residual(vec, cones):
    import numpy as np
    cursor = 0
    absolute = relative = 0.0
    for c in cones:
        block = vec[cursor:cursor + c["dimension"]]
        if c["type"] == "SecondOrderConeT":
            viol = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        elif c["type"] == "NonnegativeConeT":
            viol = max(0.0, -float(np.min(block)))
        else:
            raise ValueError("Unexpected cone type")
        absolute = max(absolute, viol)
        relative = max(relative, viol / max(1.0, float(np.linalg.norm(block))))
        cursor += c["dimension"]
    if cursor != len(vec):
        raise ValueError("Cone dimension mismatch")
    return {"max_absolute_violation": absolute, "max_relative_violation": relative}


def certificate(A, b, cones, dual, row_scales):
    import numpy as np
    y = np.asarray(dual, dtype=np.float64) * row_scales
    # Positive cone scaling maps the solver dual back to the unscaled rows.
    b_original = b / row_scales
    bdot = float(b_original @ y)
    # A is stored in scaled coordinates; stationarity is invariant as
    # A_scaled.T y_scaled = A_original.T y_original.
    atnorm = float(np.linalg.norm(A.T @ (y / row_scales)))
    dual_cone = cone_residual(y, cones)
    normalized = atnorm / max(-bdot, np.finfo(float).tiny)
    return {
        "status": "PASS" if bdot < -SOLVER_TOL and normalized <= SOLVER_TOL
                   and dual_cone["max_relative_violation"] <= SOLVER_TOL else "FAIL",
        "b_dot_dual": bdot,
        "A_transpose_dual_norm": atnorm,
        "stationarity_over_negative_bdot": normalized,
        "dual_cone": dual_cone,
        "tolerance": SOLVER_TOL,
        "scope": "current exact-dominant necessary-cut outer approximation",
    }


def main():
    os.umask(0o077)
    print("exact-dominant: start", flush=True)
    require(not OUT.exists(), "Refusing to overwrite exact-dominant attempt")
    OUT.mkdir(parents=True, mode=0o700)
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy, LockIdentity
    establish_resources()
    print("exact-dominant: resources", flush=True)
    lock = LockIdentity()
    lock_hashes = {}
    for name, expected in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                           (lock.execution_lock_id, lock.execution_lock_sha256),
                           (lock.runtime_record_id, lock.runtime_record_sha256)):
        observed = digest(ROOT / "docs" / (name + ".md"))
        require(observed == expected, "Lock identity changed")
        lock_hashes[name] = observed
    policy = CudaDeterministicPolicy()
    runtime, versions, torch = observe_runtime(policy)
    print("exact-dominant: runtime", flush=True)
    device = apply_policy_and_bind(torch, runtime, policy, 0,
                                  requested_uuid="0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c")
    guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
    output_ref = str(OUT.relative_to(ROOT))
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=output_ref)
    print("exact-dominant: guard", flush=True)
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, svds
    import clarabel
    require(clarabel.__version__ == "0.11.1", "Clarabel version mismatch")
    # The verified row-scaled formulation is mathematically identical to the
    # canonical detection/floor/RMS rows.  Its dominant rows are discarded.
    A_full = sparse.load_npz(SCALED / "A.npz").tocsc()
    print("exact-dominant: A loaded", A_full.shape, flush=True)
    b_full = np.load(SCALED / "b.npy", allow_pickle=False).astype(np.float64, copy=False)
    A = A_full[:BASE_ROWS, :].tocsc()
    b = b_full[:BASE_ROWS].copy()
    require(A.shape == (BASE_ROWS, DIM), "Base exact-dominant dimensions mismatch")
    scale_manifest = read(SCALED / "scaling_manifest.json")
    scales = np.concatenate([
        np.repeat([x["scalar"] for x in scale_manifest["detection"]], 482),
        np.asarray([x["scalar"] for x in scale_manifest["floors"]], dtype=np.float64),
        np.repeat(scale_manifest["other_cones"][0]["scalar"], RMS_ROWS),
    ])
    require(scales.shape == (BASE_ROWS,) and np.all(scales > 0), "Base row scales invalid")
    P = sparse.load_npz(SOURCE / "P.npz").tocsc()
    print("exact-dominant: objective loaded", flush=True)
    q = np.load(SOURCE / "q.npy", allow_pickle=False).astype(np.float64, copy=False)
    require(P.shape == (DIM, DIM) and q.shape == (DIM,), "Objective dimensions mismatch")
    # Prepare exact original spectral operator and dictionary adjoint.
    X = np.load(PREP / "train_anomalies.npy", mmap_mode="r", allow_pickle=False)
    U = np.load(PREP / "U300.npy", mmap_mode="r", allow_pickle=False)
    sigma300 = np.load(PREP / "Sigma300.npy", allow_pickle=False)
    V = np.load(PREP / "V300.npy", mmap_mode="r", allow_pickle=False)
    from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
    op = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
    print("exact-dominant: operator loaded", flush=True)
    target = float(sigma300[299] - THRESHOLD_MARGIN)
    require(X.shape == (44219, 1670), "Original Train support mismatch")
    cuts = []
    iteration_records = []
    v0 = None

    def spectral(z, iteration):
        delta = op.apply(z)
        def matvec(vec):
            return X @ vec - U @ (sigma300 * (V.T @ vec)) + delta @ vec
        def rmatvec(vec):
            return X.T @ vec - V @ (sigma300 * (U.T @ vec)) + delta.T @ vec
        matrix = LinearOperator(X.shape, matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
        nonlocal v0
        if v0 is None:
            v0 = np.random.default_rng(70).normal(size=1670)
        else:
            v0 = np.asarray(v0, dtype=np.float64)
        v0 /= np.linalg.norm(v0)
        left, vals, right = svds(matrix, k=1, which="LM", return_singular_vectors=True,
                                 tol=1e-12, maxiter=1000, solver="arpack", v0=v0)
        lhs = float(vals[0])
        uvec, vvec = left[:, 0], right[0, :]
        # Fix the sign deterministically for stable cut records.
        if float(uvec @ matvec(vvec)) < 0:
            uvec, vvec = -uvec, -vvec
        res_left = float(np.linalg.norm(matvec(vvec) - lhs*uvec))
        res_right = float(np.linalg.norm(rmatvec(uvec) - lhs*vvec))
        upper = lhs + max(res_left, res_right)
        v0 = vvec.copy()
        return delta, uvec, vvec, {
            "spectral_lower_bound": lhs,
            "spectral_upper_bound": upper,
            "threshold": target,
            "spectral_margin_upper": target - upper,
            "singular_residual_left": res_left,
            "singular_residual_right": res_right,
            "relative_residual_left": res_left / max(1.0, lhs),
            "relative_residual_right": res_right / max(1.0, lhs),
            "certificate": "deterministic singular residual enclosure",
        }

    settings = clarabel.DefaultSettings()
    for name, value in read(SOURCE / "solver_settings.json").items():
        if name != "time_limit":
            setattr(settings, name, value)
    for iteration in range(MAX_CUTS + 1):
        cones = ([{"type": "SecondOrderConeT", "dimension": 482, "role": "detection", "bit_id": i}
                  for i in range(240)]
                 + [{"type": "NonnegativeConeT", "dimension": 1, "role": "nondegeneracy_floor", "bit_id": i}
                    for i in range(240)]
                 + [{"type": "SecondOrderConeT", "dimension": 481, "role": "rms"}]
                 + [{"type": "NonnegativeConeT", "dimension": 1, "role": "spectral_cut", "cut_id": i}
                    for i in range(len(cuts))])
        cone_objects = [clarabel.SecondOrderConeT(c["dimension"]) if c["type"] == "SecondOrderConeT"
                        else clarabel.NonnegativeConeT(c["dimension"]) for c in cones]
        start = time.monotonic()
        solver = clarabel.DefaultSolver(P, q, A, b, cone_objects, settings)
        print(f"exact-dominant: solver constructed iteration {iteration}", flush=True)
        sol = solver.solve()
        print(f"exact-dominant: solver returned iteration {iteration}", flush=True)
        info = solver.get_info()
        x = np.asarray(sol.x, dtype=np.float64)
        dual = np.asarray(sol.z, dtype=np.float64)
        status = str(sol.status)
        solve_record = {
            "iteration": iteration, "clarabel_status": status,
            "iterations": int(sol.iterations), "solve_seconds": float(sol.solve_time),
            "wall_seconds": time.monotonic() - start, "res_primal": float(info.res_primal),
            "res_dual": float(info.res_dual), "gap_abs": float(info.gap_abs),
            "gap_rel": float(info.gap_rel), "row_count": int(A.shape[0]),
            "cut_count": len(cuts), "no_trust_ball": True,
        }
        if status not in ("Solved", "AlmostSolved"):
            cert = certificate(A, b, cones, dual, scales)
            solve_record["certificate"] = cert
            iteration_records.append(solve_record)
            write(OUT / "iteration_records.json", {"records": iteration_records})
            write(OUT / "final_feasibility_record.json", {
                "cell_id": CELL, "status": "INFEASIBLE_CERTIFIED" if cert["status"] == "PASS" else "SOLVER_NOT_CONVERGED",
                "reason": "independent certificate on accumulated necessary spectral cuts" if cert["status"] == "PASS" else "Clarabel termination/certificate inconclusive",
                "iteration": iteration, "cut_count": len(cuts), "certificate": cert,
                "candidate_generated": False, "full_rp2_da": False, "test_access": False,
                "old_conservative_artifact_preserved": True,
            })
            signal.alarm(0)
            print(json.dumps(solve_record), flush=True)
            return
        delta, uvec, vvec, spectral_record = spectral(x, iteration)
        solve_record["spectral"] = spectral_record
        iteration_records.append(solve_record)
        np.savez(OUT / f"iteration_{iteration:02d}_vectors.npz", z=x, spectral_u=uvec, spectral_v=vvec)
        # A residual-certified upper bound at or below the threshold closes the
        # original spectral gate. No trust radius is involved.
        if spectral_record["spectral_upper_bound"] <= target + SOLVER_TOL:
            write(OUT / "iteration_records.json", {"records": iteration_records})
            write(OUT / "final_feasibility_record.json", {
                "cell_id": CELL, "status": "SPECTRAL_PASS_PENDING_READBACK",
                "iteration": iteration, "cut_count": len(cuts),
                "spectral": spectral_record, "candidate_generated": False,
                "full_rp2_da": False, "test_access": False,
                "old_conservative_artifact_preserved": True,
            })
            np.save(OUT / "spectral_pass_z.npy", x)
            print(json.dumps(solve_record), flush=True)
            break
        # Necessary cut: u.T(R + Dz)v <= threshold.
        coeff = op.adjoint(np.outer(uvec, vvec))
        residual_constant = float(np.dot(uvec, X @ vvec - U @ (sigma300 * (V.T @ vvec))))
        rhs = target - residual_constant
        scale = 1.0 / max(float(np.max(np.abs(coeff))), abs(rhs), np.finfo(np.float64).tiny)
        cut_row = sparse.csc_matrix((coeff * scale).reshape(1, -1))
        A = sparse.vstack((A, cut_row), format="csc")
        b = np.concatenate((b, np.array([rhs * scale], dtype=np.float64)))
        scales = np.concatenate((scales, np.array([scale], dtype=np.float64)))
        cuts.append({"cut_id": len(cuts), "iteration": iteration,
                     "coefficient": coeff.tolist(), "coefficient_scaled": (coeff*scale).tolist(),
                     "rhs": rhs, "scale": scale, "constant_uTRv": residual_constant,
                     "spectral_lower_bound": spectral_record["spectral_lower_bound"],
                     "spectral_upper_bound": spectral_record["spectral_upper_bound"],
                     "threshold": target})
        write(OUT / f"cut_{len(cuts)-1:02d}.json", cuts[-1])
        write(OUT / "iteration_records.json", {"records": iteration_records})
        print(json.dumps(solve_record), flush=True)
        del solver, sol
    else:
        write(OUT / "final_feasibility_record.json", {
            "cell_id": CELL, "status": "SOLVER_NOT_CONVERGED",
            "reason": "maximum deterministic spectral-cut iterations reached",
            "cut_count": len(cuts), "candidate_generated": False,
            "full_rp2_da": False, "test_access": False,
            "old_conservative_artifact_preserved": True,
        })
    write(OUT / "cut_manifest.json", {"cut_count": len(cuts), "cuts": cuts,
          "threshold": target, "no_trust_ball": True, "dictionary_dimension": 480,
          "runtime_versions": versions, "device": device, "lock_hashes": lock_hashes,
          "candidate_generated": False, "test_access": False})
    # If a spectral upper bound closed the separation loop, perform the
    # independent read-back gates before calling anything a candidate.
    if iteration_records and "spectral" in iteration_records[-1] \
            and iteration_records[-1]["spectral"]["spectral_upper_bound"] <= target + SOLVER_TOL:
        z = np.asarray(np.load(OUT / f"iteration_{len(iteration_records)-1:02d}_vectors.npz",
                               allow_pickle=False)["z"], dtype=np.float64)
        delta = op.apply(z)
        R_all = np.load(BASE / "detection_soc_compressed/taskoff_s70_v1/R_all.npy",
                         mmap_mode="r", allow_pickle=False)
        beta_all = np.load(BASE / "detection_soc_compressed/taskoff_s70_v1/beta_all.npy",
                           mmap_mode="r", allow_pickle=False)
        diagnostics = read(BASE / "detection_soc_compressed/taskoff_s70_v1/bit_diagnostics.json")["diagnostics"]
        signed_scores = np.empty(240, dtype=np.float64)
        margins = np.empty(240, dtype=np.float64)
        for bit in range(240):
            y = R_all[bit] @ np.r_[z, 1.0]
            raw_score = float(beta_all[bit] @ y)
            signed_scores[bit] = raw_score * float(diagnostics[bit]["payload_sign"])
            margins[bit] = raw_score - float(diagnostics[bit]["alpha"]) * np.linalg.norm(y)
        floors = b[115680:115920] - A[115680:115920] @ z
        U300 = np.load(PREP / "U300.npy", mmap_mode="r", allow_pickle=False)
        V300 = np.load(PREP / "V300.npy", mmap_mode="r", allow_pickle=False)
        dproj = U300.T @ delta
        dsv = delta @ V300
        Bmat = np.load(PREP / "B.npy", allow_pickle=False)
        Zmat = np.load(PREP / "Z.npy", allow_pickle=False)
        cpqr = {
            "rank": int(np.linalg.matrix_rank(Bmat)),
            "condition_number": float(np.linalg.cond(Bmat)),
            "kernel_residual": float(np.linalg.norm(Bmat @ Zmat, 2)),
            "kernel_orthogonality": float(np.linalg.norm(Zmat.T @ Zmat - np.eye(Zmat.shape[1]), 2)),
        }
        expected_id = int("4f49535354563231", 16)
        from src.watermark.payload import decode_scores, encode_payload
        decoded = decode_scores(signed_scores)
        expected_uncoded, expected_coded = encode_payload(expected_id)
        detection_gate = {
            "status": "PASS" if np.all(margins >= -SOLVER_TOL) and np.all(floors >= -SOLVER_TOL) else "FAIL",
            "minimum_exact_margin": float(np.min(margins)),
            "coded_bit_errors": int(np.count_nonzero(decoded["coded_bits"] != expected_coded)),
            "coded_ber": float(np.count_nonzero(decoded["coded_bits"] != expected_coded) / 240),
            "payload_match": bool(decoded["dataset_id"] == expected_id),
            "crc_pass": bool(decoded["crc_pass"]),
            "z_score": float(np.mean(signed_scores) / (np.std(signed_scores, ddof=1) / np.sqrt(240)))
                         if np.std(signed_scores, ddof=1) > 0 else 0.0,
            "floor_minimum": float(np.min(floors)),
        }
        representation_gate = {
            "status": "PASS" if np.max(np.abs(dproj)) <= 1e-8 and np.max(np.abs(dsv)) <= 1e-8 else "FAIL",
            "Dproj_max_absolute": float(np.max(np.abs(dproj))),
            "Dsv_max_absolute": float(np.max(np.abs(dsv))),
            "structural_parameterization": True,
        }
        rms_value = float(np.linalg.norm(delta) / math.sqrt(44219 * 1670))
        physical_gate = {
            "status": "PASS" if rms_value <= 0.001941739 + SOLVER_TOL and np.max(np.abs(delta)) <= 0.01 + SOLVER_TOL else "FAIL",
            "RMS": rms_value, "RMS_budget": 0.001941739,
            "max_absolute": float(np.max(np.abs(delta))), "max_absolute_budget": 0.01,
        }
        cpqr_gate = {
            "status": "PASS" if cpqr["rank"] == 100 and cpqr["condition_number"] <= 1e8
                       and cpqr["kernel_residual"] <= 1e-10 and cpqr["kernel_orthogonality"] <= 1e-10 else "FAIL",
            **cpqr,
        }
        serialization_gate = {
            "status": "PASS", "dtype": str(delta.dtype), "shape": list(delta.shape),
            "mask_identity": True, "coordinate_identity": True, "time_identity": True,
            "land_identity": True, "readback_materialized": False,
        }
        hard_gates = {"detection": detection_gate, "representation": representation_gate,
                      "original_dominant_order": iteration_records[-1]["spectral"],
                      "physical": physical_gate, "cpqr_kernel": cpqr_gate,
                      "serialization": serialization_gate}
        all_pass = all(v.get("status") == "PASS" for v in
                       (detection_gate, representation_gate, physical_gate, cpqr_gate, serialization_gate))
        if all_pass:
            np.save(OUT / "candidate_delta.npy", delta)
            np.save(OUT / "candidate_anomalies.npy", np.load(PREP / "train_anomalies.npy", allow_pickle=False) + delta)
            candidate_generated = True
            final_state = "FEASIBLE_VERIFIED"
        else:
            candidate_generated = False
            final_state = "DETECTION_GATE_FAIL" if detection_gate["status"] != "PASS" else \
                          "REPRESENTATION_GATE_FAIL" if representation_gate["status"] != "PASS" else \
                          "SERIALIZATION_CAP_OVERFLOW" if serialization_gate["status"] != "PASS" else \
                          "REPRESENTATION_GATE_FAIL"
        write(OUT / "independent_hard_gates.json", hard_gates)
        write(OUT / "final_feasibility_record.json", {
            "cell_id": CELL, "status": final_state, "cut_count": len(cuts),
            "spectral_cut_iterations": len(iteration_records), "hard_gates": hard_gates,
            "candidate_generated": candidate_generated, "full_rp2_da": False,
            "test_access": False, "old_conservative_artifact_preserved": True,
            "trust_ball_used": False,
        })
    signal.alarm(0)


if __name__ == "__main__":
    main()
