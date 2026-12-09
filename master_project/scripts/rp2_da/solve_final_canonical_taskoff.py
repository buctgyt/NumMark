"""One canonical TASK_OFF assembly and solve; no retries or alternate backend.

Only verified compressed detection rows are read. A valid primal solution is
retained for independent candidate gates; infeasibility is accepted only after
checking the returned dual certificate against the saved, unscaled problem.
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
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CELL = 'RP2_P2_CANONICAL_EMBED001_S70_TASKOFF'
BASE = ROOT / 'artifacts/rp2_da/development/feasibility' / CELL
OUT = BASE / 'final_solve/taskoff_s70_first_v1'
DET = BASE / 'detection_soc_compressed/taskoff_s70_v1'
REP = BASE / 'representation_soc/taskoff_s70_v1'
PREP = BASE / 'preparation/canonical_taskoff_s70'
CLOSURE = BASE / 'dependency_closure/taskoff_s70_v1'
CAP = 64 * 1024**3
WALL = 21600


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def finish(state, reason, **extra):
    gates = {k: {'status': 'NOT_EXECUTED', 'reason': 'no eligible primal candidate'}
             for k in ('detection', 'representation', 'physical', 'float64_readback')}
    record = dict(cell_id=CELL, profile='TASK_OFF', seed=70, key='embed_001',
                  final_feasibility_state=state, reason=reason, candidate_generated=False,
                  independent_hard_gates=gates, scientific_effectiveness_claim=False,
                  test_access=False, validation_workflow=False, confirmation_workflow=False,
                  final_lstm_evaluation=False, full_rp2_da=False, **extra)
    write('feasibility_record.json', record)
    if state != 'FEASIBLE_VERIFIED':
        write('failure_record.json', record)
    print(json.dumps(clean(record)), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cone_residual(vector, cones):
    import numpy as np
    cursor = 0
    largest = 0.0
    largest_relative = 0.0
    for c in cones:
        block = vector[cursor:cursor + c['dimension']]
        if c['type'] == 'SecondOrderConeT':
            violation = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        else:
            violation = max(0.0, -float(np.min(block)))
        largest = max(largest, violation)
        largest_relative = max(largest_relative, violation / max(1.0, float(np.linalg.norm(block))))
        cursor += c['dimension']
    require(cursor == vector.size, 'Cone dimension sum mismatch')
    return {'max_absolute_violation': largest, 'max_relative_violation': largest_relative}


def worker():
    start = time.monotonic()
    stage = 'preflight'
    solve_calls = 0
    inputs = {}
    signatures = {}

    def verify(path, expected=None):
        path = Path(path)
        require(not any(p.is_symlink() for p in (path, *path.parents)), 'Symlinked input forbidden')
        value = digest(path)
        require(expected is None or value == expected, f'Input digest mismatch: {path.name}')
        info = path.stat()
        inputs[str(path)] = value
        signatures[str(path)] = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return value

    try:
        from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
        from src.watermark.rp2_da.phase2_guard import LockIdentity, Phase2Guard, Phase2Action, CudaDeterministicPolicy
        limits = establish_resources()
        lock = LockIdentity()
        for name, sha in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                          (lock.execution_lock_id, lock.execution_lock_sha256),
                          (lock.runtime_record_id, lock.runtime_record_sha256)):
            verify(ROOT / 'docs' / (name + '.md'), sha)
        verify(Path(__file__))
        policy = CudaDeterministicPolicy()
        runtime, versions, torch = observe_runtime(policy)
        device = apply_policy_and_bind(torch, runtime, policy, 0,
                                      requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
        guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
        output_ref = str(OUT.relative_to(ROOT))
        guard.authorize(output_path=output_ref)
        guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
        wheel = Path('/tmp/rp2_clarabel_wheel_verification/clarabel-0.11.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl')
        wheel_sha = verify(wheel, 'c8c41aaa6f3f8c0f3bd9d86c3e568dcaee079562c075bd2ec9fb3a80287380ef')
        binary = Path(importlib.metadata.distribution('clarabel').locate_file('clarabel/clarabel.abi3.so'))
        binary_sha = verify(binary, 'b84b62df13711e2c45d7a8f58072c2d812c79480ff4b2dba9b98dc94036db44f')
        with zipfile.ZipFile(wheel) as archive:
            require(hashlib.sha256(archive.read('clarabel/clarabel.abi3.so')).hexdigest() == binary_sha,
                    'Installed solver binary differs from verified wheel member')
        write('runtime.json', dict(packages=versions, device=device, limits=limits,
                                  wheel_sha256=wheel_sha, installed_binary_sha256=binary_sha,
                                  binary_matches_verified_wheel=True, fallback=False))
        print('Runtime identity and deterministic device policy: PASS', flush=True)

        import numpy as np
        from scipy import sparse
        import clarabel
        require(clarabel.__version__ == '0.11.1', 'Wrong solver version')
        det_ck = read(DET / 'checkpoint_record.json')
        require(det_ck['status'] == 'COMPLETE', 'Compressed detection incomplete')
        verify(DET / 'checkpoint_record.json')
        for name, entry in det_ck['files'].items():
            verify(DET / name, entry['sha256'])
        require(read(DET / 'equivalence_validation.json')['status'] == 'PASS', 'Detection equivalence failed')
        dm = read(DET / 'compressed_detection_soc_manifest.json')
        require(dm['cell_id'] == CELL and dm['coefficient_dimension'] == 480
                and dm['dtype'] == 'float64' and not dm['test_access'], 'Detection identity mismatch')
        verify(REP / 'representation_validation.json')
        rv = read(REP / 'representation_validation.json')
        require(rv['status'] == 'PASS' and rv['structural_factors']['status'] == 'PASS',
                'Representation structural validation failed')
        require(rv['support_identity']['M'] == 1670 and rv['support_identity']['P'] == 832
                and rv['support_identity']['N'] == 44219, 'Support mismatch')
        verify(CLOSURE / 'key_binding.json', 'd221340df93f757b7feca5599bf69e003c78f03f77248c4ac2157b20480ec86a')
        binding = read(CLOSURE / 'key_binding.json')
        require(binding['status'] == 'VERIFIED' and binding['key_id'] == 'embed_001'
                and binding['role_identity']['status'] == 'VERIFIED'
                and binding['digest_scopes']['scope_status'] == 'RECONCILED', 'Unverified key binding')
        verify(CLOSURE / 'dominant_order_certificate.json', '9d21596717d67d9a743d80e8f88aafd562d68a5a67e6302cb2611dd28324b52a')
        certificate = read(CLOSURE / 'dominant_order_certificate.json')
        require(certificate['status'] == 'CERTIFIED' and certificate['trust_radius'] > 0,
                'No positive certified dominant-order radius')
        verify(PREP / 'preparation_manifest.json')
        prep = read(PREP / 'preparation_manifest.json')
        require(prep['preparation_status'] == 'COMPLETE' and not prep['test_access']
                and prep['source_role'] == 'original_train_full_preparation', 'Invalid preparation')

        gram_path = BASE / 'objective/taskoff_s70_exact_gram_v1/gram_matrix.npy'
        verify(gram_path, '8b1565dad7c09dfd7cac66ed39c7fb04674bba9a8324a2856cffb5671966c072')
        K = np.load(gram_path, allow_pickle=False)
        require(K.shape == (480, 480) and K.dtype == np.float64 and np.isfinite(K).all(), 'Gram contract failed')
        require(np.array_equal(K, K.T), 'Gram is not symmetric')
        denominator = 44219 * 1670 * 0.001941739**2
        P = 2 * 1e-2 * K / denominator
        eigen = np.linalg.eigvalsh(P)
        require(np.array_equal(P, P.T) and eigen[0] > 0, 'Objective symmetry/PSD failed')
        probes = [np.ones(480), np.arange(480, dtype=np.float64) / 480]
        parity = max(abs(0.5 * z @ P @ z - 1e-2 * (z @ K @ z) / denominator)
                     / max(1.0, abs(0.5 * z @ P @ z)) for z in probes)
        require(parity < 1e-12, 'Clarabel half-quadratic convention mismatch')
        np.save(OUT / 'P_full.npy', P, allow_pickle=False)
        Pu = sparse.triu(sparse.csc_matrix(P), format='csc')
        q = np.zeros(480, dtype=np.float64)
        sparse.save_npz(OUT / 'P.npz', Pu, compressed=False)
        np.save(OUT / 'q.npy', q, allow_pickle=False)
        write('objective_validation.json', dict(status='PASS', formula='2*0.01*(D.T D)/(N*M*0.001941739**2)',
              denominator=denominator, lambda_E=0.01, N=44219, M=1670, shape=[480,480],
              dtype='float64', symmetry_residual=float(np.max(np.abs(P-P.T))),
              min_eigenvalue=float(eigen[0]), max_eigenvalue=float(eigen[-1]),
              half_quadratic_relative_parity_error=float(parity), clipping=False, jitter=False))

        source_a = sparse.load_npz(DET / 'A_detection_compressed.npz')
        source_b = np.load(DET / 'b_detection_compressed.npy', allow_pickle=False)
        require(source_a.shape == (115920,480) and source_a.dtype == np.float64
                and source_b.shape == (115920,) and source_b.dtype == np.float64, 'Compressed A/b mismatch')
        soc_rows = np.concatenate([np.arange(j*483, j*483+482) for j in range(240)])
        floors = np.arange(482,115920,483)
        order = np.r_[soc_rows, floors]
        require(np.array_equal(np.sort(order), np.arange(115920)), 'Row permutation not bijective')
        detection_a = source_a[order,:].tocsc()
        detection_b = source_b[order]
        # No changes to matrix values, including explicitly stored zeros.
        zcheck = np.arange(480, dtype=np.float64) / 480
        require(np.array_equal(detection_a @ zcheck, (source_a @ zcheck)[order]), 'Row reorder changed affine map')
        del source_a, source_b
        matrices, vectors = [detection_a], [detection_b]
        cones = [dict(type='SecondOrderConeT', dimension=482, bit_id=j, role='detection') for j in range(240)]
        cones += [dict(type='NonnegativeConeT', dimension=1, bit_id=j, role='nondegeneracy_floor') for j in range(240)]
        for role in ('rms', 'dominant'):
            path = REP / f'{role}_soc_manifest.json'
            verify(path)
            m = read(path)
            require(m['status'] == 'READY' and m['cell_id'] == CELL, 'SOC component not ready')
            for name in (m['A_file'],m['b_file']):
                verify(REP / name, m['files'][name]['sha256'])
            component_a = sparse.load_npz(REP / m['A_file'])
            component_b = np.load(REP / m['b_file'], allow_pickle=False)
            require(component_a.shape == (481,480) and component_a.dtype == np.float64
                    and component_b.shape == (481,) and component_b.dtype == np.float64, 'SOC component dimensions')
            if role == 'dominant':
                require(m['radius'] == certificate['trust_radius'] and not m['Dspec_replaced'], 'Trust-ball contract mismatch')
            matrices.append(component_a)
            vectors.append(component_b)
            cones.append(dict(type='SecondOrderConeT',dimension=481,role=role))
        A = sparse.vstack(matrices, format='csc')
        b = np.concatenate(vectors)
        del detection_a, detection_b, matrices, vectors
        A.sort_indices()
        A.check_format(full_check=True)
        require(A.shape == (116882,480) and b.shape == (116882,) and len(cones) == 482
                and sum(c['dimension'] for c in cones) == len(b), 'Final cone dimensions failed')
        require(A.dtype == np.float64 and b.dtype == np.float64
                and np.isfinite(A.data).all() and np.isfinite(b).all(), 'Final precision/finiteness failed')
        sparse.save_npz(OUT / 'A.npz', A, compressed=False)
        np.save(OUT / 'b.npy', b, allow_pickle=False)
        write('cone_list.json', dict(cones=cones, cone_count=len(cones), dimension_sum=len(b),
                                    row_order='240 bit SOCs; 240 floors; RMS; dominant'))
        settings = clarabel.DefaultSettings()
        locked = dict(max_iter=1000,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,
                      tol_infeas_abs=1e-8,tol_infeas_rel=1e-8,tol_ktratio=1e-6,
                      max_threads=1,verbose=False,direct_kkt_solver=True,
                      direct_solve_method='qdldl',iterative_refinement_enable=False)
        for name,value in locked.items():
            setattr(settings,name,value)
        settings_record = {name:getattr(settings,name) for name in dir(settings)
                           if not name.startswith('_') and not callable(getattr(settings,name))}
        # Infinity is recorded as a string; wall limit is enforced externally.
        settings_record['time_limit'] = 'infinity (distribution default); external 21600s limit'
        write('solver_settings.json', settings_record)
        artifacts = {name:digest(OUT/name) for name in ('P_full.npy','P.npz','q.npy','A.npz','b.npy','cone_list.json','solver_settings.json')}
        manifest = dict(cell_id=CELL,profile='TASK_OFF',status='PRE_SOLVE_PASS',
                        N=44219,M=1670,P_pairs=832,key_id='embed_001',seed=70,
                        P_shape=[480,480],q_shape=[480],A_shape=list(A.shape),A_nnz=int(A.nnz),
                        b_shape=list(b.shape),cone_count=len(cones),cone_dimension_sum=len(b),
                        dtype='float64',format='csc',objective_denominator=denominator,
                        csc_storage_bytes=A.data.nbytes+A.indices.nbytes+A.indptr.nbytes,
                        no_test_access=True,representation_structural='PASS',detection_equivalence='PASS',
                        key_binding='VERIFIED',certificate='CERTIFIED',trust_radius=certificate['trust_radius'],
                        Dproj_Dsv_solver_rows=0,Dspec_solver_rows=0,max_absolute_solver_rows=0,
                        input_sha256=inputs,files_sha256=artifacts,clarabel_version=clarabel.__version__,
                        fallback=False,solver_calls=0)
        write('clarabel_problem_manifest.json',manifest)
        write('presolve_validation.json',dict(status='PASS',**{k:v for k,v in manifest.items() if k!='status'}))
        require(all(digest(OUT/name)==value for name,value in artifacts.items()), 'Saved problem digest mismatch')
        guard.require(Phase2Action.SOLVER_EXECUTION, output_path=output_ref)
        native_cones = [getattr(clarabel,c['type'])(c['dimension']) for c in cones]
        print(json.dumps(dict(stage='constructor',A_shape=list(A.shape),nnz=A.nnz,cones=len(cones))),flush=True)
        stage = 'solver_constructor'
        setup_start = time.monotonic()
        solver = clarabel.DefaultSolver(Pu,q,A,b,native_cones,settings)
        setup_seconds = time.monotonic()-setup_start
        stage = 'solve'
        write('solve_invocation.json',dict(calls=1,backend='Clarabel',version='0.11.1',fallback=False,
                                         problem_manifest_sha256=digest(OUT/'clarabel_problem_manifest.json')))
        solve_calls = 1
        print('Pre-solve PASS. Calling Clarabel.solve once.',flush=True)
        solve_start = time.monotonic()
        solution = solver.solve()
        info = solver.get_info()
        solve_wall = time.monotonic()-solve_start
        report = {name:getattr(info,name) for name in dir(info)
                  if not name.startswith('_') and not callable(getattr(info,name)) and name not in ('linsolver','status')}
        report.update(status=str(solution.status),backend='Clarabel',version=clarabel.__version__,
                      solution_obj_val=solution.obj_val,solution_obj_val_dual=solution.obj_val_dual,
                      constructor_seconds=setup_seconds,solve_call_wall_seconds=solve_wall,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      linsolver=str(info.linsolver),solve_calls=1,no_retry=True)
        write('solver_record.json',report)
        z = np.asarray(solution.x,dtype=np.float64)
        dual = np.asarray(solution.z,dtype=np.float64)
        slack = np.asarray(solution.s,dtype=np.float64)
        require(z.shape==(480,) and dual.shape==b.shape and slack.shape==b.shape,'Solver vector dimensions')
        np.savez(OUT/'solver_returned_vectors.npz',x=z,dual=dual,slack=slack)
        status = str(solution.status)
        del solver,solution
        stage = 'independent_solver_validation'
        if status in ('PrimalInfeasible','AlmostPrimalInfeasible'):
            require(np.isfinite(dual).all(),'Nonfinite certificate')
            b_dot = float(b@dual)
            at = A.T@dual
            residual = float(np.linalg.norm(at)) / max(-b_dot,np.finfo(np.float64).tiny)
            membership = cone_residual(dual,cones)
            passed = b_dot < -1e-8 and residual <= 1e-8 and membership['max_relative_violation'] <= 1e-8
            cert = dict(status='PASS' if passed else 'FAIL', b_dot_dual=b_dot,
                        A_transpose_dual_norm=float(np.linalg.norm(at)),stationarity_over_negative_bdot=residual,
                        dual_cone=membership,tolerance=1e-8,scope='compiled fixed dictionary with certified conservative trust ball only',
                        certificate_file='solver_returned_vectors.npz:dual',solver_status=status,
                        rounding='independent float64 residual verification; not interval arithmetic')
            write('infeasibility_certificate_validation.json',cert)
            finish('INFEASIBLE_CERTIFIED' if passed else 'SOLVER_NOT_CONVERGED',
                   'verified primal infeasibility certificate' if passed else 'infeasibility certificate did not pass independent checks',
                   solver=report,certificate=cert)
        elif status in ('Solved','AlmostSolved'):
            require(np.isfinite(z).all() and np.isfinite(dual).all() and np.isfinite(slack).all(),'Nonfinite solution')
            primal = float(np.linalg.norm(A@z+slack-b)/max(1.0,np.linalg.norm(b)+np.linalg.norm(z)+np.linalg.norm(slack)))
            dualres = float(np.linalg.norm(P@z+A.T@dual)/max(1.0,np.linalg.norm(z)+np.linalg.norm(dual)))
            pobj = float(0.5*z@P@z)
            dobj = float(-b@dual-0.5*z@P@z)
            gap = abs(pobj-dobj)
            gaprel = gap/max(1.0,min(abs(pobj),abs(dobj)))
            cm = cone_residual(b-A@z,cones)
            dm = cone_residual(dual,cones)
            passed = (max(primal,dualres,cm['max_relative_violation'],dm['max_relative_violation'])<=1e-8
                      and (gap<=1e-8 or gaprel<=1e-8))
            record = dict(status='PASS' if passed else 'FAIL',primal_residual=primal,dual_residual=dualres,
                          gap_abs=gap,gap_rel=gaprel,objective=pobj,primal_cone=cm,dual_cone=dm,
                          complementarity=float(slack@dual),candidate_generated=False)
            write('solution_eligibility.json',record)
            if passed:
                np.save(OUT/'eligible_coefficients.npy',z,allow_pickle=False)
                print('Eligible coefficients saved; candidate and independent read-back gates required.',flush=True)
            else:
                finish('SOLVER_NOT_CONVERGED','Independent solution residual checks failed',solver=report,independent_residuals=record)
        else:
            finish('SOLVER_NOT_CONVERGED','Solver did not return an eligible solution or verified infeasibility certificate',solver=report)
        unchanged = {}
        for path,old in signatures.items():
            s=Path(path).stat()
            unchanged[path]=(s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==old
        require(all(unchanged.values()),'Protected input changed')
        write('checkpoint_record.json',dict(status='COMPLETE',cell_id=CELL,solver_calls=solve_calls,
              input_sha256=inputs,protected_inputs_unchanged=unchanged,elapsed_seconds=time.monotonic()-start,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              candidate_generated=False,test_access=False,final_lstm_evaluation=False,lock_modified=False))
    except BaseException as exc:
        state = 'DATA_CONTRACT_MISMATCH' if stage=='preflight' else 'SOLVER_NOT_CONVERGED'
        finish(state, f'{stage}: {type(exc).__name__}: {exc}',solver_calls=solve_calls,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        raise
    finally:
        signal.alarm(0)


def main():
    os.umask(0o077)
    if sys.argv[1:]==['--worker']:
        worker()
        return
    require(not sys.argv[1:],'No alternate settings or attempt ID supported')
    require(not OUT.exists(),'Attempt exists; automatic retries/overwrite forbidden')
    require(not any(p.is_symlink() for p in (OUT,*OUT.parents)),'Output symlink forbidden')
    OUT.mkdir(parents=True,mode=0o700)
    env=dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[name]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    begin=time.monotonic()
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker'],env=env,start_new_session=True)
    peak=0
    limit_reason=None
    while child.poll() is None:
        try:
            lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
            memory={line.split(':')[0]:int(line.split()[1])*1024 for line in lines if line.startswith(('VmRSS:','VmHWM:'))}
            peak=max(peak,memory.get('VmHWM',0),memory.get('VmRSS',0))
            if peak>CAP or time.monotonic()-begin>WALL:
                limit_reason='64 GiB memory limit' if peak>CAP else '6 hour wall limit'
                os.killpg(child.pid,signal.SIGKILL)
                break
        except FileNotFoundError:
            pass
        time.sleep(0.2)
    code=child.wait()
    write('resource_record.json',dict(peak_rss_bytes=peak,wall_seconds=time.monotonic()-begin,
              rss_cap_bytes=CAP,wall_cap_seconds=WALL,exit_code=code,limit_reason=limit_reason,
              enforcement='worker hard RLIMIT_AS plus parent process RSS/wall watchdog',solver_processes=1))
    if code and not (OUT/'feasibility_record.json').exists():
        finish('SOLVER_NOT_CONVERGED',limit_reason or f'Worker exited {code}',peak_rss_bytes=peak)
    if code:
        raise SystemExit(code)


if __name__=='__main__':
    main()
