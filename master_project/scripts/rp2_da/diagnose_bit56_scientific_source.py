"""Exact bit-56 diagnostics; never a canonical solve or watermark candidate.

The final canonical detection rows already include alpha and payload sign.
For s(z)=[a+c'z; v+Bz], maximize a+c'z-||v+Bz||. RMS-only
retains the original RMS cone; dictionary-only has no energy bound.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp2_da.solve_scaled_equivalent_taskoff import (
    BASE, SOURCE, digest, read, require, cone_residual,
)

OUT = BASE / "bit56_scientific_source/taskoff_s70_v1"
BIT = 56
RMS_CAP = 0.001941739
TOL = 1e-8


def write(name, record):
    path = OUT / name
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    path.chmod(0o600)


def main():
    os.umask(0o077)
    require(not OUT.exists(), "Do not overwrite an existing diagnostic")
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy, LockIdentity
    establish_resources()
    lock = LockIdentity()
    lock_hashes = {}
    for name, expected in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                           (lock.execution_lock_id, lock.execution_lock_sha256),
                           (lock.runtime_record_id, lock.runtime_record_sha256)):
        lock_hashes[name] = digest(ROOT / "docs" / (name + ".md"))
        require(lock_hashes[name] == expected, "Lock identity changed")
    policy = CudaDeterministicPolicy()
    runtime, versions, torch = observe_runtime(policy)
    device = apply_policy_and_bind(torch, runtime, policy, 0,
                                  requested_uuid="0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c")
    guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
    output_ref = str(OUT.relative_to(ROOT))
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=output_ref)
    OUT.mkdir(parents=True, mode=0o700)
    import numpy as np
    from scipy import sparse, linalg
    import clarabel
    require(clarabel.__version__ == "0.11.1", "Wrong Clarabel runtime")
    manifest = read(SOURCE / "clarabel_problem_manifest.json")
    input_hashes = {}
    for name in ("A.npz", "b.npy", "cone_list.json", "solver_settings.json"):
        input_hashes[name] = digest(SOURCE / name)
        require(input_hashes[name] == manifest["files_sha256"][name], "Canonical input changed")
    A = sparse.load_npz(SOURCE / "A.npz")
    b = np.load(SOURCE / "b.npy", allow_pickle=False)
    cones = read(SOURCE / "cone_list.json")["cones"]
    cursor, rows = 0, {}
    for cone in cones:
        if cone.get("role") in ("rms", "dominant") or cone.get("bit_id") == BIT:
            rows[(cone.get("role"), cone.get("bit_id"))] = (cursor, cursor + cone["dimension"])
        cursor += cone["dimension"]
    lo, hi = rows[("detection", BIT)]
    ab, bb = A[lo:hi].toarray(), b[lo:hi].copy()
    rlo, rhi = rows[("rms", None)]
    ar, br = A[rlo:rhi].toarray(), b[rlo:rhi].copy()
    dlo, dhi = rows[("dominant", None)]
    ad, bd = A[dlo:dhi].toarray(), b[dlo:dhi].copy()
    floor_entries = [(k, v) for k, v in rows.items() if k[0] != "detection" and k[1] == BIT]
    require(len(floor_entries) == 1, "Ambiguous non-degeneracy floor")
    flo, fhi = floor_entries[0][1]
    af, bf = A[flo:fhi].toarray(), b[flo:fhi].copy()
    del A, b
    a, c, v, B = float(bb[0]), -ab[0], bb[1:], -ab[1:]
    L = -ar[1:]
    require(ab.shape == (482, 480) and L.shape == (480, 480), "Wrong dimensions")
    require(np.array_equal(ar[0], np.zeros(480)) and br[0] == 1.0
            and np.array_equal(br[1:], np.zeros(480)), "RMS cone changed")
    require(np.array_equal(L, np.triu(L)) and np.all(np.diag(L) > 0), "Invalid RMS factor")
    np.savez(OUT / "bit56_original_rows.npz", detection_A=ab, detection_b=bb,
             rms_A=ar, rms_b=br, dominant_A=ad, dominant_b=bd, floor_A=af, floor_b=bf)
    # Independently compare canonical bit rows against the compressed affine map.
    detpath = BASE / "detection_soc_compressed/taskoff_s70_v1"
    R = np.load(detpath / "R_all.npy", mmap_mode="r", allow_pickle=False)[BIT]
    beta = np.load(detpath / "beta_all.npy", allow_pickle=False)[BIT]
    from src.watermark.rp2_da.solver.detection_soc import bit_specs
    spec = bit_specs(read(BASE / "detection_affine_map/taskoff_s70_v1/bit_metadata.json"))[BIT]
    probe_errors = []
    for z in (np.zeros(480), np.ones(480)*1e-4, np.arange(480, dtype=np.float64)*1e-7):
        y = R @ np.r_[z, 1.0]
        probe_errors.append(abs(float(beta @ y - spec.alpha*np.linalg.norm(y))
                                - float(a+c@z-np.linalg.norm(v+B@z))))
    require(max(probe_errors) < TOL, "Exact bit-margin equivalence failed")
    write("input_validation.json", dict(status="PASS", bit_id=BIT, dimension=480,
          dtype="float64", source_hashes=input_hashes, lock_hashes=lock_hashes,
          equivalence_max_abs_error=max(probe_errors), alpha_applied_once=True,
          runtime_versions=versions, deterministic_device=device,
          test_access=False, canonical_240_bit_solve=False, candidate_generated=False))

    # Step 1: one exact RMS-only SOCP with the same canonical solver settings.
    ext = np.zeros((963, 481), dtype=np.float64)
    ext[:482, :480], ext[482:, :480] = ab, ar
    ext[0, -1] = 1.0  # slack scalar is original scalar minus t
    rhs = np.r_[bb, br]
    scales = [1.0/max(np.max(np.abs(ext[lo:hi])), np.max(np.abs(rhs[lo:hi])))
              for lo, hi in ((0, 482), (482, 963))]
    scale_rows = np.repeat(scales, [482, 481])
    ae, be = sparse.csc_matrix(ext*scale_rows[:, None]), rhs*scale_rows
    q = np.zeros(481, dtype=np.float64)
    q[-1] = -scales[0]
    settings = clarabel.DefaultSettings()
    for name, value in read(SOURCE / "solver_settings.json").items():
        if name != "time_limit":
            setattr(settings, name, value)
    solver = clarabel.DefaultSolver(sparse.csc_matrix((481, 481)), q, ae, be,
                                   [clarabel.SecondOrderConeT(482), clarabel.SecondOrderConeT(481)], settings)
    started = time.monotonic()
    solution = solver.solve()
    info = solver.get_info()
    x, dual, slack = [np.asarray(w, dtype=np.float64) for w in (solution.x, solution.z, solution.s)]
    z = x[:480]
    raw_vector = v + B@z
    margin = float(a+c@z-np.linalg.norm(raw_vector))
    rms_ratio = float(np.linalg.norm(L@z))
    # Support function gives a global upper bound independent of solver status:
    # f(z)<=a-w'v+(c-B'w)'z<=a-w'v+||L^-T(c-B'w)||.
    w = raw_vector/(np.linalg.norm(raw_vector)*(1+32*np.finfo(float).eps))
    g = c-B.T@w
    u = linalg.solve_triangular(L.T, g, lower=True)
    upper_norm = float(np.linalg.norm(u)*(1+32*np.finfo(float).eps))
    ray = np.r_[1.0, -w, upper_norm, -u]
    stationarity = float(np.linalg.norm(ext[:, :480].T@ray))
    upper = float(rhs@ray)
    cone_spec = [dict(type="SecondOrderConeT", dimension=d) for d in (482, 481)]
    cone_check = cone_residual(ray, cone_spec)
    cert_residual = stationarity/max(1.0, abs(upper))
    rms_cert = dict(status="PASS" if cert_residual <= TOL and cone_check["max_relative_violation"] <= TOL else "FAIL",
                    upper_bound_on_margin=upper, stationarity_norm=stationarity,
                    normalized_stationarity=cert_residual, dual_cone=cone_check,
                    tolerance=TOL, witness_norm=float(np.linalg.norm(w)),
                    bound="a-w'v+||L_rms^-T(c-B'w)||", roundoff="float64 certificate; not interval arithmetic")
    primal_res = float(np.linalg.norm(ae@x+slack-be)/max(1.0, np.linalg.norm(be)+np.linalg.norm(slack)))
    dual_res = float(np.linalg.norm(ae.T@dual+q)/max(1.0, np.linalg.norm(q)))
    rms = dict(bit_id=BIT, optimizer_status=str(solution.status), iterations=int(solution.iterations),
               maximum_margin_estimate=margin, returned_t=float(x[-1]), maximum_margin_upper_bound=upper,
               optimality_interval_width=upper-margin, RMS=RMS_CAP*rms_ratio, RMS_ratio=rms_ratio,
               current_RMS_budget=RMS_CAP, non_degeneracy_floor_margin=float((bf-af@z)[0]),
               primal_residual=primal_res, dual_stationarity_residual=dual_res,
               solver_res_primal=float(info.res_primal), solver_res_dual=float(info.res_dual),
               gap_abs=float(info.gap_abs), gap_rel=float(info.gap_rel),
               actual_cone_residual=cone_residual(be-ae@x, cone_spec),
               solve_seconds=float(solution.solve_time), wall_seconds=time.monotonic()-started,
               certificate=rms_cert, dominant_trust_ball_included=False,
               scientific_parameters_changed=False, formal_candidate_generated=False)
    np.savez(OUT / "rms_only_vectors.npz", z=z, x=x, dual=dual, slack=slack, support_ray=ray)
    write("rms_only.json", rms)
    print("RMS_ONLY " + json.dumps(rms), flush=True)
    del solver, solution

    # Step 2: full SVD is an exact coordinate change, not truncation/pruning.
    U, s, Vt = linalg.svd(B, full_matrices=False, lapack_driver="gesvd")
    rank_tol = max(B.shape)*np.finfo(float).eps*s[0]
    require(s[-1] > rank_tol, "Rank-deficient affine map needs a nullspace certificate; do not truncate")
    beta_c = (Vt@c)/s
    w0 = U@beta_c
    k = float(np.linalg.norm(beta_c))
    projected_v = U.T@v
    perpendicular_v = v-U@projected_v
    pnorm = float(np.linalg.norm(perpendicular_v))
    ortho_res = float(np.linalg.norm(U.T@U-np.eye(480)))
    reconstruction = float(np.linalg.norm((U*s)@Vt-B)/np.linalg.norm(B))
    base = dict(bit_id=BIT, dimension=480, rank=480, sigma_min=float(s[-1]), sigma_max=float(s[0]),
                condition=float(s[0]/s[-1]), svd_reconstruction_relative_residual=reconstruction,
                orthogonality_residual=ortho_res, dual_minimum_norm=k, perpendicular_offset_norm=pnorm,
                method="full deterministic SVD; no rank truncation, sampling or dictionary change",
                RMS_constraint=False, dominant_trust_ball_constraint=False,
                test_access=False, formal_candidate_generated=False)
    require(reconstruction <= TOL and ortho_res <= TOL, "SVD verification failed")
    if k > 1.0 + TOL:
        direction = Vt.T@(beta_c/s)
        gain = float(c@direction-np.linalg.norm(B@direction))
        require(gain > TOL, "Unbounded direction did not pass exact recession check")
        ray_res = float(np.linalg.norm(B@direction-w0)/max(1.0, np.linalg.norm(w0)))
        # Triangle inequality: f(t*d)>=a-||v||+t*gain.
        t_feasible = max(1.0, (np.linalg.norm(v)-a+1.0)/gain)
        z_feasible = direction*t_feasible
        witness_margin = float(a+c@z_feasible-np.linalg.norm(v+B@z_feasible))
        require(witness_margin > 0.0 and ray_res <= TOL, "Dictionary witness invalid")
        dictionary = dict(**base, optimizer_status="UNBOUNDED_CERTIFIED", finite_optimum=False,
                          maximum_margin="+infinity", detection_attainable=True,
                          unbounded_direction_file="dictionary_only_vectors.npz:direction",
                          recession_margin=gain, direction_equation_residual=ray_res,
                          feasible_witness_margin=witness_margin,
                          feasible_witness_floor_margin=float((bf-af@z_feasible)[0]),
                          feasible_ray_parameter=float(t_feasible), certificate_status="PASS", tolerance=TOL)
        np.savez(OUT / "dictionary_only_vectors.npz", direction=direction, feasible_z=z_feasible, w0=w0)
    elif k < 1.0 - TOL:
        root = float(np.sqrt((1-k)*(1+k)))
        z_opt = Vt.T@((pnorm/root*beta_c-projected_v)/s)
        opt_margin = float(a+c@z_opt-np.linalg.norm(v+B@z_opt))
        require(pnorm > 0, "Zero affine residual requires separate nonsmooth treatment")
        w_opt = w0 + root*perpendicular_v/pnorm
        dstat = float(np.linalg.norm(B.T@w_opt-c)/max(1.0, np.linalg.norm(c)))
        bound = float(a-w_opt@v)
        norm_w = float(np.linalg.norm(w_opt))
        rel_gap = abs(bound-opt_margin)/max(1.0, abs(bound), abs(opt_margin))
        certificate_pass = dstat <= TOL and norm_w <= 1+TOL and rel_gap <= TOL
        dictionary = dict(**base, optimizer_status="ANALYTIC_OPTIMUM_VERIFIED" if certificate_pass else "INCONCLUSIVE",
                          finite_optimum=True, maximum_margin=opt_margin, upper_bound_on_margin=bound,
                          optimality_gap_abs=abs(bound-opt_margin), optimality_gap_relative=rel_gap,
                          detection_attainable=bool(opt_margin >= 0) if certificate_pass else None,
                          certificate_status="PASS" if certificate_pass else "FAIL",
                          dual_stationarity_relative_residual=dstat, dual_norm=norm_w, tolerance=TOL)
        np.savez(OUT / "dictionary_only_vectors.npz", z=z_opt, dual_w=w_opt, singular_values=s)
    else:
        dictionary = dict(**base, optimizer_status="BOUNDARY_CASE_INCONCLUSIVE", finite_optimum=None,
                          maximum_margin=None, detection_attainable=None, certificate_status="FAIL")
    write("dictionary_only.json", dictionary)
    print("DICTIONARY_ONLY " + json.dumps(dictionary), flush=True)
    if dictionary["certificate_status"] == "PASS" and dictionary["detection_attainable"] is False:
        branch = "DICTIONARY_CAPACITY_FAILURE"
    elif dictionary["detection_attainable"] and rms_cert["status"] == "PASS" and upper < -TOL:
        branch = "MINIMUM_RMS_DIAGNOSTIC_REQUIRED"
    elif margin >= 0 and rms_ratio <= 1+TOL and str(rms["optimizer_status"]) == "Solved":
        branch = "ORIGINAL_DOMINANT_ORDER_CHECK_REQUIRED"
    else:
        branch = "DIAGNOSTIC_INCONCLUSIVE"
    write("branch_record.json", dict(status=branch, bit_id=BIT, solve_calls=1,
          canonical_240_bit_solve=False, full_rp2_da=False, formal_candidate_generated=False,
          test_access=False, lock_modified=False, scientific_parameters_changed=False,
          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print("BRANCH " + branch, flush=True)
    signal.alarm(0)


if __name__ == "__main__":
    main()
