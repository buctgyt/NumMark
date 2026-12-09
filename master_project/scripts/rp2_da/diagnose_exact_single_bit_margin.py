"""Maximize the exact final bit margin; certify on original canonical rows.

Add t only to the original detection SOC scalar row, giving slack
[original_scalar(z)-t; original_vector(z)]. Thus alpha is never reapplied.
An independently constructed dual ray proves any reported infeasibility.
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
from scripts.rp2_da.solve_scaled_equivalent_taskoff import BASE, SOURCE, digest, read, require, cone_residual
OUT = BASE / 'single_bit_margin_diagnostic/taskoff_s70_exact_v2'
DOM_START = 116401
TOL = 1e-8


def write(name, record):
    path = OUT / name
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n')
    path.chmod(0o600)


def main():
    os.umask(0o077)
    require(not OUT.exists(), 'No overwrite or blind retry')
    OUT.mkdir(parents=True, mode=0o700)
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy, LockIdentity
    establish_resources()
    lock = LockIdentity()
    for name, expected in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                            (lock.execution_lock_id, lock.execution_lock_sha256),
                            (lock.runtime_record_id, lock.runtime_record_sha256)):
        require(digest(ROOT / 'docs' / (name + '.md')) == expected, 'Lock identity changed')
    policy = CudaDeterministicPolicy()
    runtime, versions, torch = observe_runtime(policy)
    device = apply_policy_and_bind(torch, runtime, policy, 0,
                                  requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
    guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
    guard.authorize(output_path=str(OUT.relative_to(ROOT)))
    guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=str(OUT.relative_to(ROOT)))
    import numpy as np
    from scipy import sparse
    from scipy.linalg import solve_triangular
    import clarabel
    require(clarabel.__version__ == '0.11.1', 'Wrong backend version')
    manifest = read(SOURCE / 'clarabel_problem_manifest.json')
    for name in ('A.npz', 'b.npy', 'cone_list.json', 'solver_settings.json'):
        require(digest(SOURCE / name) == manifest['files_sha256'][name], 'Canonical input changed')
    A = sparse.load_npz(SOURCE / 'A.npz').tocsc()
    b = np.load(SOURCE / 'b.npy', allow_pickle=False)
    cones = read(SOURCE / 'cone_list.json')['cones']
    require(read(BASE / 'scaled_resolve/taskoff_s70_scaled_v1/original_coordinates_certificate_validation.json')['status'] == 'FAIL',
            'Diagnostic continuation is only for an inconclusive canonical resolve')
    worst = [int(item['bit_id']) for item in read(BASE / 'diagnosis/taskoff_diagnosis_v1/detection_feasibility_diagnostics.json')['z0']['worst_20_bits']]
    detpath = BASE / 'detection_soc_compressed/taskoff_s70_v1'
    R = np.load(detpath / 'R_all.npy', mmap_mode='r', allow_pickle=False)
    beta = np.load(detpath / 'beta_all.npy', allow_pickle=False)
    from src.watermark.rp2_da.solver.detection_soc import bit_specs
    specs = bit_specs(read(BASE / 'detection_affine_map/taskoff_s70_v1/bit_metadata.json'))
    ar, ad = A[115920:DOM_START].toarray(), A[DOM_START:].toarray()
    br, bd = b[115920:DOM_START], b[DOM_START:]
    L = -ad[1:]
    require(np.array_equal(ad[0], np.zeros(480)) and np.array_equal(bd[1:], np.zeros(480)), 'Trust ball reference must be zero')
    require(np.array_equal(L, np.triu(L)) and np.all(np.diag(L) > 0), 'Invalid energy factor')
    reports = []
    for bit in worst:
        ab = A[bit*482:(bit+1)*482].toarray()
        bb = b[bit*482:(bit+1)*482]
        extended = np.zeros((1444, 481), dtype=np.float64)
        extended[:482, :480], extended[482:963, :480], extended[963:, :480] = ab, ar, ad
        extended[0, 480] = 1.0  # original scalar - t; no extra alpha
        rhs = np.concatenate((bb, br, bd))
        scales = [1.0/max(float(np.max(np.abs(extended[lo:hi]))), float(np.max(np.abs(rhs[lo:hi]))))
                  for lo,hi in ((0,482),(482,963),(963,1444))]
        C = np.repeat(scales, [482,481,481])
        ae, be = sparse.csc_matrix(extended*C[:,None]), rhs*C
        objective_scale = scales[0]
        q = np.zeros(481, dtype=np.float64)
        q[-1] = -objective_scale  # positive rescaling of diagnostic min(-t)
        p = sparse.csc_matrix((481,481), dtype=np.float64)
        rng = np.random.Generator(np.random.PCG64(70))
        probes = [np.zeros(480)] + [rng.normal(0, scale, 480) for scale in (1e-5,1e-4)]
        maxerr, membership = 0.0, True
        for z in probes:
            y = R[bit] @ np.r_[z, 1.0]
            direct = float(beta[bit]@y-specs[bit].alpha*np.linalg.norm(y))
            original = bb-ab@z
            maxerr = max(maxerr, abs(direct-float(original[0]-np.linalg.norm(original[1:]))))
            for offset in (-1.0,1.0):
                t = direct+offset
                s = be[:482]-ae[:482]@np.r_[z,t]
                membership &= bool((s[0]>=np.linalg.norm(s[1:])) == (direct>=t))
                maxerr = max(maxerr, abs((s[0]-np.linalg.norm(s[1:]))/scales[0]-(direct-t)))
        require(maxerr<=2e-8 and membership, 'Exact margin equivalence failed')
        write(f'bit_{bit:03d}_equivalence.json', dict(status='PASS', max_abs_error=maxerr,
              membership_agreement=membership, alpha_applied_once=True,
              formula='maximize t; [canonical_scalar(z)-t;canonical_vector(z)] in SOC'))
        settings = clarabel.DefaultSettings()
        for name, value in read(SOURCE/'solver_settings.json').items():
            if name != 'time_limit': setattr(settings, name, value)
        cc = [dict(type='SecondOrderConeT', dimension=d) for d in (482,481,481)]
        solver = clarabel.DefaultSolver(p,q,ae,be,[clarabel.SecondOrderConeT(c['dimension']) for c in cc],settings)
        started = time.monotonic()
        sol = solver.solve()
        info = solver.get_info()
        x, dual, slack = (np.asarray(v,dtype=np.float64) for v in (sol.x,sol.z,sol.s))
        np.savez(OUT/f'bit_{bit:03d}_returned_vectors.npz',x=x,dual=dual,slack=slack)
        sparse.save_npz(OUT/f'bit_{bit:03d}_A.npz',ae)
        np.save(OUT/f'bit_{bit:03d}_b.npy',be)
        np.save(OUT/f'bit_{bit:03d}_q.npy',q)
        raw = bb-ab@x[:480]
        margin = float(raw[0]-np.linalg.norm(raw[1:]))
        primal = float(np.linalg.norm(ae@x+slack-be)/max(1.,np.linalg.norm(be)+np.linalg.norm(slack)))
        stationarity = float(np.linalg.norm(ae.T@dual+q)/max(1.,np.linalg.norm(q)))
        # Independent norm-support ray, verified on the complete original A,b.
        # f(z)<=bb0-w.bbv+g.z, g=abv.T w-ab0, ||w||<=1.
        # The unchanged ||Lz||<=rho gives g.z<=rho||L^-T g||.
        w = raw[1:]/(np.linalg.norm(raw[1:])*(1+32*np.finfo(float).eps))
        g = ab[1:].T@w-ab[0]
        u = solve_triangular(L.T,g,lower=True)
        upper_norm = float(np.linalg.norm(u)*(1+32*np.finfo(float).eps))
        ray = np.zeros(b.size,dtype=np.float64)
        ray[bit*482:(bit+1)*482] = np.r_[1.,-w]
        ray[DOM_START:] = np.r_[upper_norm,-u]
        bdot = float(b@ray)
        atnorm = float(np.linalg.norm(A.T@ray))
        residual = atnorm/max(-bdot,np.finfo(float).tiny)
        membership_ray = cone_residual(ray,cones)
        certified = bool(bdot < -TOL and residual<=TOL and membership_ray['max_relative_violation']<=TOL)
        np.save(OUT/f'bit_{bit:03d}_canonical_infeasibility_ray.npy',ray)
        cert = dict(status='PASS' if certified else 'FAIL', b_dot_dual=bdot,
                    stationarity_over_negative_bdot=residual, A_transpose_dual_norm=atnorm,
                    dual_cone=membership_ray, tolerance=TOL, upper_bound_on_margin=bdot,
                    witness_norm=float(np.linalg.norm(w)),
                    proof='norm support inequality and unchanged trust ball; explicit ray checked on original full canonical A,b',
                    scope='fixed canonical dictionary with unchanged sufficient dominant-order trust ball',
                    rounding='independent float64 certificate at locked tolerance; not interval arithmetic')
        write(f'bit_{bit:03d}_certificate.json',cert)
        report = dict(bit_id=bit,solver_status=str(sol.status),iterations=int(sol.iterations),
                      objective_scale=objective_scale,cone_scales=scales,
                      margin_at_returned_z=margin,returned_t=float(x[-1]),
                      primal_residual=primal,stationarity_residual=stationarity,
                      solver_res_primal=float(info.res_primal),solver_res_dual=float(info.res_dual),
                      gap_abs=float(info.gap_abs),gap_rel=float(info.gap_rel),
                      margin_units_gap_abs=float(info.gap_abs)/objective_scale,
                      solve_seconds=float(sol.solve_time),wall_seconds=time.monotonic()-started,
                      actual_primal_cone=cone_residual(be-ae@x,cc),certificate=cert,
                      candidate_generated=False,test_access=False)
        reports.append(report)
        write(f'bit_{bit:03d}_diagnostic.json',report)
        print(json.dumps(report),flush=True)
        del solver,sol
        if certified: break  # One certified impossible bit suffices.
    write('single_bit_margin_diagnostics.json',dict(status='COMPLETE',records=reports,
          diagnostic_solver_calls=len(reports),invalid_previous_diagnostic_calls=22,
          canonical_scaled_resolve_calls=1,
          final_feasibility_state='INFEASIBLE_CERTIFIED' if any(r['certificate']['status']=='PASS' for r in reports) else 'SOLVER_NOT_CONVERGED',
          candidate_generated=False,test_access=False,full_rp2_da=False,lock_modified=False,
          runtime_versions=versions,deterministic_device=device,
          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    signal.alarm(0)


if __name__ == '__main__': main()
