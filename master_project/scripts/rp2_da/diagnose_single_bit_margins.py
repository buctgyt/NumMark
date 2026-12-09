"""Targeted single-bit maximum detection-margin diagnostics.

For selected worst z=0 bits, maximize the exact detection margin under the
unchanged RMS and certified dominant-order SOCs. This is a diagnostic problem;
it never builds a candidate or enters Validation/Confirmation/Test.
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
CELL = 'RP2_P2_CANONICAL_EMBED001_S70_TASKOFF'
BASE = ROOT / 'artifacts/rp2_da/development/feasibility' / CELL
SOURCE = BASE / 'final_solve/taskoff_s70_first_v1'
DET = BASE / 'detection_soc_compressed/taskoff_s70_v1'
DIAG = BASE / 'diagnosis/taskoff_diagnosis_v1'
OUT = BASE / 'single_bit_margin_diagnostic/taskoff_s70_worst20_v1'
P_DIM = 480
BIT_COUNT = 240
SOC_DIM = 482
DETECTION_ROWS = BIT_COUNT * SOC_DIM + BIT_COUNT
RMS_ROWS = 481
DOM_ROWS = 481
TOL = 1e-8


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def write(name: str, value: object) -> None:
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path); path.chmod(0o600)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def cone_residual(vector, cones):
    import numpy as np
    cursor = 0; absolute = 0.0; relative = 0.0
    for cone in cones:
        block = vector[cursor:cursor + cone['dimension']]
        if cone['type'] == 'SecondOrderConeT':
            violation = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        else:
            violation = max(0.0, -float(np.min(block)))
        absolute = max(absolute, violation)
        relative = max(relative, violation / max(1.0, float(np.linalg.norm(block))))
        cursor += cone['dimension']
    require(cursor == vector.size, 'cone dimensions mismatch')
    return {'max_absolute_violation': absolute, 'max_relative_violation': relative}


def worker():
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy
    start = time.monotonic()
    try:
        limits = establish_resources()
        policy = CudaDeterministicPolicy()
        runtime, versions, torch = observe_runtime(policy)
        device = apply_policy_and_bind(torch, runtime, policy, 0,
                                      requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
        guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
        output_ref = str(OUT.relative_to(ROOT))
        guard.authorize(output_path=output_ref)
        guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=output_ref)
        import numpy as np
        from scipy import sparse
        import clarabel
        require(clarabel.__version__ == '0.11.1', 'Clarabel version mismatch')
        for rel, expected in (
            ('docs/RP2_PreImplementation_Lock_v1.81.md', 'e2e351512b93cc73f0a62057523ace40e009a0cffe2c70cd752c347cc1336999'),
            ('docs/RP2_Phase2_Implementation_Lock_v1.1.md', '8ce6d09f6b3cf01d10db5321d800c7cded2d59e63bfbd468598c6ddf71ebbe25'),
            ('docs/RP2_Runtime_Environment_Closure_Record_v1.1.md', 'cc9e71c991013f035c105cbdbe5f75d824e9ee809d0afd5e0d12d3c7b57f163c'),
        ):
            require(sha(ROOT / rel) == expected, 'lock identity mismatch: ' + rel)
        z0 = read(DIAG / 'detection_feasibility_diagnostics.json')
        bits = [int(item['bit_id']) for item in z0['z0']['worst_20_bits']]
        require(len(bits) == 20 and len(set(bits)) == 20, 'worst-bit diagnostic list malformed')
        bit_meta = read(BASE / 'detection_affine_map/taskoff_s70_v1/bit_metadata.json')
        from src.watermark.rp2_da.solver.detection_soc import bit_specs
        specs = bit_specs(bit_meta)
        R = np.load(DET / 'R_all.npy', mmap_mode='r', allow_pickle=False)
        beta = np.load(DET / 'beta_all.npy', mmap_mode='r', allow_pickle=False)
        require(R.shape == (240, 481, 481) and R.dtype == np.float64, 'R compressed map mismatch')
        require(beta.shape == (240, 481) and beta.dtype == np.float64, 'beta compressed map mismatch')
        Aall = sparse.load_npz(SOURCE / 'A.npz').tocsc()
        ball = np.load(SOURCE / 'b.npy', allow_pickle=False)
        require(Aall.shape == (116882,480) and ball.shape == (116882,), 'canonical matrix shape mismatch')
        rms_lo = DETECTION_ROWS; rms_hi = rms_lo + RMS_ROWS
        dom_lo = rms_hi; dom_hi = dom_lo + DOM_ROWS
        Arms = sparse.hstack((Aall[rms_lo:rms_hi, :], sparse.csc_matrix((RMS_ROWS, 1))), format='csc')
        Adom = sparse.hstack((Aall[dom_lo:dom_hi, :], sparse.csc_matrix((DOM_ROWS, 1))), format='csc')
        brms = ball[rms_lo:rms_hi]; bdom = ball[dom_lo:dom_hi]
        results = []
        for bit in bits:
            spec = specs[bit]
            Ri = np.asarray(R[bit], dtype=np.float64)
            betai = np.asarray(beta[bit], dtype=np.float64)
            Rz = Ri[:, :P_DIM]; Rc = Ri[:, P_DIM]
            # x=[z,t]. Slack [t; alpha*(Rz+Rc)] is SOC.
            A_det = sparse.vstack((
                sparse.csc_matrix((1, P_DIM + 1), dtype=np.float64),
                sparse.hstack((sparse.csc_matrix(-spec.alpha * Rz), sparse.csc_matrix((481, 1))), format='csc'),
            ), format='csc')
            A_det = A_det.tolil(); A_det[0, P_DIM] = -1.0; A_det = A_det.tocsc()
            b_det = np.concatenate((np.zeros(1, dtype=np.float64), spec.alpha * Rc))
            A = sparse.vstack((A_det, Arms, Adom), format='csc')
            b = np.concatenate((b_det, brms, bdom))
            q = np.concatenate((-betai @ Rz, np.array([spec.alpha], dtype=np.float64)))
            P = sparse.csc_matrix((P_DIM + 1, P_DIM + 1), dtype=np.float64)
            cones = [
                {'type': 'SecondOrderConeT', 'dimension': 482, 'role': 'single_bit_detection', 'bit_id': bit},
                {'type': 'SecondOrderConeT', 'dimension': 481, 'role': 'rms'},
                {'type': 'SecondOrderConeT', 'dimension': 481, 'role': 'dominant'},
            ]
            require(A.shape == (1444, 481) and b.shape == (1444,), 'single-bit dimensions')
            native = [clarabel.SecondOrderConeT(482), clarabel.SecondOrderConeT(481), clarabel.SecondOrderConeT(481)]
            settings = clarabel.DefaultSettings()
            for name, value in {'max_iter': 1000, 'tol_gap_abs': 1e-8, 'tol_gap_rel': 1e-8,
                                'tol_feas': 1e-8, 'tol_infeas_abs': 1e-8, 'tol_infeas_rel': 1e-8,
                                'tol_ktratio': 1e-6, 'max_threads': 1, 'verbose': False,
                                'direct_kkt_solver': True, 'direct_solve_method': 'qdldl',
                                'iterative_refinement_enable': False}.items():
                setattr(settings, name, value)
            solver = clarabel.DefaultSolver(P, q, A, b, native, settings)
            solve_start = time.monotonic(); solution = solver.solve(); info = solver.get_info(); elapsed = time.monotonic() - solve_start
            x = np.asarray(solution.x, dtype=np.float64); dual = np.asarray(solution.z, dtype=np.float64); slack = np.asarray(solution.s, dtype=np.float64)
            primal = float(np.linalg.norm(A @ x + slack - b) / max(1.0, np.linalg.norm(b) + np.linalg.norm(x) + np.linalg.norm(slack)))
            dualres = float(np.linalg.norm(A.T @ dual + q) / max(1.0, np.linalg.norm(x) + np.linalg.norm(dual)))
            pc = cone_residual(slack, cones); dc = cone_residual(dual, cones)
            qobj = float(q @ x)
            max_margin = float(betai @ Rc - qobj)
            z_margin = float(betai @ (Rz @ np.zeros(P_DIM) + Rc) - spec.alpha * np.linalg.norm(Rc))
            gap_abs = float(info.gap_abs); gap_rel = float(info.gap_rel)
            high_precision = bool(str(solution.status) == 'Solved' and
                                  max(primal, dualres, pc['max_relative_violation'], dc['max_relative_violation']) <= TOL and
                                  (gap_abs <= TOL or gap_rel <= TOL))
            results.append({'bit_id': bit, 'z0_margin': z_margin, 'alpha': spec.alpha,
                            'floor': spec.floor, 'status': str(solution.status), 'max_margin': max_margin,
                            'iterations': int(solution.iterations), 'solve_time': float(solution.solve_time),
                            'wall_seconds': elapsed, 'primal_residual': primal, 'dual_residual': dualres,
                            'gap_abs': gap_abs, 'gap_rel': gap_rel, 'primal_cone': pc, 'dual_cone': dc,
                            'high_precision_optimality': high_precision, 'A_nnz': int(A.nnz),
                            'x_norm': float(np.linalg.norm(x)), 'candidate_generated': False})
            del solver, solution, A, b, q, x, dual, slack
        proven = [r for r in results if r['high_precision_optimality'] and r['max_margin'] < -1e-8]
        report = {'record_type': 'rp2_single_bit_maximum_detection_margin', 'cell_id': CELL,
                  'profile': 'TASK_OFF', 'candidate_generated': False, 'test_access': False,
                  'constraints': 'exact single-bit detection margin; unchanged RMS SOC and dominant-order trust-ball SOC',
                  'objective': 'maximize beta_j.T R_j[z;1] - alpha_j*||R_j[z;1]||_2',
                  'bits_requested': bits, 'results': results,
                  'proven_infeasible_bits': [r['bit_id'] for r in proven],
                  'diagnostic_conclusion': 'SINGLE_BIT_DETECTION_CONFLICT_SUPPORTED' if proven else 'NO_SINGLE_BIT_PROOF',
                  'solver_calls': len(results), 'elapsed_seconds': time.monotonic() - start,
                  'runtime': {'packages': versions, 'device': device, 'clarabel': '0.11.1'},
                  'no_parameter_changes': True}
        write('single_bit_margin_diagnostics.json', report)
        write('checkpoint_record.json', {'status': 'COMPLETE', 'cell_id': CELL, 'solver_calls': len(results),
              'candidate_generated': False, 'test_access': False, 'no_parameter_changes': True,
              'diagnostic_conclusion': report['diagnostic_conclusion'], 'elapsed_seconds': time.monotonic() - start})
        print(json.dumps({'diagnostic_conclusion': report['diagnostic_conclusion'],
                          'proven_infeasible_bits': report['proven_infeasible_bits'],
                          'results': results}, indent=2), flush=True)
    except BaseException as exc:
        write('failure_record.json', {'status': 'FAILED', 'stage': 'single_bit_margin',
              'error_type': type(exc).__name__, 'error': str(exc), 'candidate_generated': False,
              'test_access': False})
        raise
    finally:
        signal.alarm(0)


def main():
    raise RuntimeError('INVALID_DIAGNOSTIC_FORMULATION: duplicate alpha. Use diagnose_exact_single_bit_margin.py; old outputs are excluded from evidence.')
    os.umask(0o077)
    if sys.argv[1:] == ['--worker']:
        worker(); return
    require(not sys.argv[1:], 'no alternate settings or retries')
    require(not OUT.exists(), 'single-bit diagnostic output already exists')
    OUT.mkdir(parents=True, mode=0o700)
    env = dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'; env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    begin = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], env=env, start_new_session=True)
    code = child.wait()
    (OUT / 'resource_record.json').write_text(json.dumps({'exit_code': code, 'wall_seconds': time.monotonic() - begin}, indent=2) + '\n')
    (OUT / 'resource_record.json').chmod(0o600)
    if code: raise SystemExit(code)


if __name__ == '__main__': main()
