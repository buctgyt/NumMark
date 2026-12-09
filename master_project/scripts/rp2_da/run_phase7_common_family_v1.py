#!/usr/bin/env python3
"""One symmetric penalty pilot: two attempts, frozen inputs, no Test access.

Imports are inert. The registered config binds this file's hash. GPU identity
is checked before scientific work. Each arm uses the same worker and cached
Original-only task Grams, with only their three objective weights changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'configs/rp2_da/phase7_penalty_v1.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def progress(stage, **kwargs):
    print(json.dumps({'stage': stage, **kwargs}, ensure_ascii=False), flush=True)


def safe_path(relative):
    path = ROOT / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('Only repository-relative paths are accepted')
    if 'test' in path.name.lower() and path.suffix in ('.nc', '.npy', '.npz', '.mat'):
        raise ValueError('Test data is excluded')
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('Symlinked input/output is excluded')
    return path


def validate_config(cfg):
    if cfg['profile_id'] != 'RP2-DA-PENALTY-v1' or cfg['test_access'] is not False:
        raise ValueError('Profile or Test policy mismatch')
    if cfg['arms'] != {'full': {'Y': 1.0, 'Q': 1.0, 'J': 1.0},
                       'taskoff': {'Y': 0.0, 'Q': 0.0, 'J': 0.0}}:
        raise ValueError('Only the frozen task-weight contrast is allowed')
    if cfg['optimizer'] != {'name': 'SLSQP', 'maxiter': 500, 'ftol': 1e-12,
                            'initialization': 'zeros(480)', 'attempts_per_arm': 1,
                            'lambda_E': 0.01, 'lambda_D': 1.0, 'eta': 0.05}:
        raise ValueError('Optimizer changed')
    if cfg['gates']['rms_cap'] != 0.001941739 or cfg['gates']['max_abs_cap'] != 0.01:
        raise ValueError('Scientific physical budget changed')
    if cfg['gates']['rms_readback_tolerance'] != 1e-8:
        raise ValueError('Readback tolerance changed')
    if cfg['fallback'] or cfg['retuning'] or cfg['rescale'] or cfg['new_training']:
        raise ValueError('Fallback/retuning/rescale/training forbidden')
    if cfg['endpoint']['score_indices'] != [1618, 1669] or cfg['endpoint']['independent_confirmation']:
        raise ValueError('Endpoint scope changed')
    if cfg['runtime']['gpu_uuid'] != '0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c':
        raise ValueError('GPU binding changed')
    if not cfg['output'].startswith('results/rp2_da/phase7_common_family_v1/'):
        raise ValueError('Output is outside new campaign namespace')
    safe_path(cfg['output'])


def verify_inputs(cfg):
    checked = {}
    for relative, expected in cfg['input_sha256'].items():
        actual = sha(safe_path(relative))
        if actual != expected:
            raise ValueError('Locked input changed: ' + relative)
        checked[relative] = actual
    if cfg['input_sha256'].get(str(Path(__file__).relative_to(ROOT))) != sha(__file__):
        raise ValueError('Runner is not bound to config')
    return checked


def runtime():
    from src.watermark.rp2_da.preparation import observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import CudaDeterministicPolicy
    policy = CudaDeterministicPolicy()
    identity, versions, torch = observe_runtime(policy)
    binding = apply_policy_and_bind(torch, identity, policy, 0,
                                   requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
    return torch, {'versions': versions, 'binding': binding}


def physical_acceptance(raw, cfg):
    """Keep strict failures visible; apply the predeclared historical tolerance."""
    import math
    rms, maximum = raw['RMS'], raw['max_absolute']
    limits = cfg['gates']
    okay = (math.isfinite(rms) and math.isfinite(maximum) and rms >= 0 and maximum >= 0
            and rms <= limits['rms_cap'] + limits['rms_readback_tolerance']
            and maximum <= limits['max_abs_cap'])
    return {**raw, 'status': 'PASS' if okay else 'FAIL',
            'strict_status': raw['status'], 'raw_budget_overrun': rms - limits['rms_cap'],
            'numerical_acceptance_tolerance': limits['rms_readback_tolerance'],
            'rule': 'RMS <= cap + registered tolerance; max_absolute <= cap',
            'tolerance_fixed_before_optimization': True}


def load_shared(cfg):
    import numpy as np
    from scipy import linalg
    paths = {key: safe_path(value) for key, value in cfg['sources'].items()}
    load = lambda name: np.load(paths[name], allow_pickle=False)
    inverse = load('inverse')
    gram = load('energy_gram')
    factor = linalg.cholesky(gram / (44219 * 1670 * cfg['gates']['rms_cap']**2), lower=False)
    if np.linalg.norm(factor @ inverse - np.eye(480)) > 1e-10:
        raise ValueError('Cached inverse does not match physical Gram')
    grams = {name: load('gram_' + name) for name in ('Y', 'Q', 'J')}
    for matrix in grams.values():
        if matrix.dtype != np.float64 or matrix.shape != (480, 480) or not np.isfinite(matrix).all():
            raise ValueError('Task Gram contract mismatch')
        if not np.allclose(matrix, matrix.T, atol=1e-14, rtol=0):
            raise ValueError('Asymmetric Gram')
        if np.linalg.eigvalsh(matrix)[0] < -1e-12 * max(1., np.linalg.norm(matrix, 2)):
            raise ValueError('Indefinite task Gram')
    if read(paths['gram_validation'])['status'] != 'PASS':
        raise ValueError('Cached task Gram validation failed')
    if read(paths['affine_validation'])['status'] != 'PASS':
        raise ValueError('Affine equivalence validation failed')
    counts = np.array([v['total_count'] for v in read(paths['bit_metadata'])['bit_slices']], dtype=np.float64)
    return paths, inverse, grams, load('R'), load('beta'), counts


def branch_worker(cfg, arm):
    import resource
    from src.watermark.rp2_da.preparation import establish_resources
    establish_resources()
    torch, rt = runtime()
    import numpy as np
    from scipy import optimize
    from src.watermark.rp2_da.detection_penalty import NormalizedPenaltyObjective
    from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
    from src.watermark.rp2_da.penalty_candidate_gates import serialize_candidate, representation_gates, physical_gates
    out = safe_path(cfg['output']) / arm
    out.mkdir(exist_ok=False)
    cfg_hash = sha(CONFIG)
    checked = verify_inputs(cfg)
    write(out / 'execution_binding.json', {'profile': cfg['profile_id'], 'arm': arm,
          'config_sha256': cfg_hash, 'common_inputs': checked, 'task_weights': cfg['arms'][arm],
          'runtime': rt, 'test_access': False, 'selection': 'single returned solver point'})
    paths, inverse, grams, R, beta, counts = load_shared(cfg)
    device = torch.device('cuda:0')
    torch.manual_seed(70)
    np.random.seed(70)
    objective = NormalizedPenaltyObjective(R, beta, counts, inverse,
        {k: v * cfg['arms'][arm][k] for k, v in grams.items()}, torch, device,
        lambda_D=cfg['optimizer']['lambda_D'], eta=cfg['optimizer']['eta'])
    check_x = np.where(np.arange(480) % 2, 1., -1.) * .01 / np.sqrt(480)
    direction = (np.arange(480) % 7 - 3).astype(np.float64)
    direction /= np.linalg.norm(direction)
    _, gradient = objective(check_x)
    numerical = (objective(check_x + 1e-5 * direction)[0] - objective(check_x - 1e-5 * direction)[0]) / 2e-5
    analytic = float(gradient @ direction)
    error = abs(numerical - analytic) / max(abs(numerical), abs(analytic), 1e-10)
    if error > 1e-5:
        raise ValueError('Objective gradient validation failed')
    write(out / 'gradient_check.json', {'status': 'PASS', 'analytic': analytic,
                                      'numerical': numerical, 'relative_error': error})
    if sha(CONFIG) != cfg_hash:
        raise ValueError('Config changed before optimization')
    write(out / 'optimizer_invocation.json', {'calls': 1, 'automatic_retry': False, 'config_sha256': cfg_hash})
    trace = []
    def callback(w):
        value, _ = objective(w)
        trace.append({'iteration': len(trace) + 1, 'objective': value, **objective.last})
    progress('optimization', arm=arm)
    result = optimize.minimize(objective, np.zeros(480), method='SLSQP', jac=True,
        constraints=[{'type': 'ineq', 'fun': lambda w: 1. - float(w @ w), 'jac': lambda w: -2 * w}],
        callback=callback, options={'maxiter': 500, 'ftol': 1e-12, 'disp': False})
    value, gradient = objective(result.x)
    w = result.x
    norm2 = float(w @ w)
    multiplier = max(0., -float(gradient @ w) / (2 * norm2)) if norm2 else 0.
    raw_terms = {name: float(w @ matrix @ w) for name, matrix in grams.items()}
    optimization = {'success': bool(result.success), 'status': int(result.status), 'message': str(result.message),
        'iterations': int(result.nit), 'objective': value, 'weighted_terms': objective.last,
        'unweighted_task_terms': raw_terms, 'RMS_constraint_slack': 1 - norm2,
        'gradient_norm': float(np.linalg.norm(gradient)), 'active_rms_multiplier_estimate': multiplier,
        'stationarity_residual': float(np.linalg.norm(gradient + 2 * multiplier * w)),
        'solver_calls': 1, 'fallback': False, 'global_optimality_claim': False, 'trace': trace}
    write(out / 'optimization_results.json', optimization)
    np.save(out / 'coefficients_z.npy', inverse @ w, allow_pickle=False)
    np.save(out / 'energy_coordinates_w.npy', w, allow_pickle=False)
    if not result.success:
        write(out / 'status.json', {'status': 'SOLVER_NOT_CONVERGED', 'downstream_eligible': False})
        return
    operator = CanonicalDictionaryOperator.from_table(paths['prep'], paths['operator'])
    delta = operator.apply(inverse @ w)
    progress('serialization', arm=arm)
    original, tw, read_delta, serialization = serialize_candidate(paths['train'], delta, paths['prep'], out)
    del delta, operator, objective, R, beta
    # The legacy serializer stamps its historical identity; replace that metadata
    # on this new file before any gate/hash. No historical file is modified.
    import netCDF4
    with netCDF4.Dataset(out / 'Tw.nc', 'r+') as dataset:
        dataset.setncattr('rp2_profile', cfg['profile_id'])
        dataset.setncattr('rp2_campaign', cfg['campaign_id'])
        dataset.setncattr('rp2_role', arm)
    serialization['status'] = 'PASS' if (serialization['status'] == 'PASS'
        and serialization['mask_identity'] and serialization['max_serialization_delta_error'] <= 1e-12) else 'FAIL'
    write(out / 'serialization_results.json', serialization)
    strict = physical_gates(read_delta)
    physical = physical_acceptance(strict, cfg)
    write(out / 'physical_strict.json', strict)
    write(out / 'physical_results.json', physical)
    gates = {'serialization': serialization['status'], 'physical': physical['status']}
    if all(status == 'PASS' for status in gates.values()):
        progress('independent_blind_detection', arm=arm)
        subprocess.run([sys.executable, '-B', str(Path(__file__)), '--blind', arm], check=True)
        gates['detection'] = read(out / 'detection_results.json')['status']
        if gates['detection'] == 'PASS':
            progress('representation_gates', arm=arm)
            representation = representation_gates(original, tw, read_delta, paths['prep'], torch, device,
                                                   progress=lambda row: progress('representation', arm=arm, record=row))
            write(out / 'representation_results.json', representation)
            gates['representation'] = representation['status']
    for name in ('detection', 'representation'):
        gates.setdefault(name, 'NOT_RUN_PREVIOUS_GATE_FAILED')
    eligible = all(v == 'PASS' for v in gates.values())
    write(out / 'status.json', {'status': 'FEASIBLE_VERIFIED' if eligible else 'GATE_FAILED',
          'gates': gates, 'downstream_eligible': eligible, 'test_access': False,
          'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    if not eligible:
        write(out / 'failure_record.json', read(out / 'status.json'))
    verify_inputs(cfg)
    progress('arm_complete', arm=arm, gates=gates)


def reconstruction_metrics(prediction, truth):
    """Both are Original-centered physical-Celsius arrays, cells x weeks."""
    import numpy as np
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError('Invalid reconstruction arrays')
    denominator = np.linalg.norm(truth, axis=0)
    if np.any(denominator <= 0):
        raise ValueError('Zero truth denominator; no epsilon substitution')
    error = prediction - truth
    numerator = np.linalg.norm(error, axis=0)
    return {'mean_RE': float(np.mean(numerator / denominator)),
            'weekly_RE': (numerator / denominator).tolist(),
            'weekly_numerator': numerator.tolist(), 'weekly_denominator': denominator.tolist(),
            'RMSE_C': float(np.sqrt(np.mean(error**2))), 'MAE_C': float(np.mean(np.abs(error)))}


def endpoint_worker(cfg):
    from src.watermark.rp2_da.preparation import establish_resources
    establish_resources()
    torch, rt = runtime()
    import numpy as np
    from downstream.sdeim_python.src.sdeim.lstm import KernelLSTM
    root = safe_path(cfg['output'])
    eligible = [arm for arm in cfg['arms'] if read(root / arm / 'status.json')['downstream_eligible']]
    out = root / 'frozen_diagnostic'
    out.mkdir(exist_ok=False)
    verify_inputs(cfg)
    prep = safe_path(cfg['sources']['prep'])
    load = lambda name: np.load(prep / (name + '.npy'), allow_pickle=False)
    U, bp, Z = load('U300'), load('B_pseudoinverse'), load('Z')
    spatial_metric = U.T @ U
    mean, std, target_mean, target_std = [load(k) for k in ('input_mean', 'input_std', 'target_mean', 'target_std')]
    sensors, train_mean = load('sensor_indices'), load('train_mean')
    X = load('train_anomalies')
    lo, hi = cfg['endpoint']['score_indices']
    truth = X[:, lo:hi+1].copy()
    energy = float(np.sum(X * X, dtype=np.float64))
    del X
    observations = {'original': load('train_sensor_observations')}
    for arm in eligible:
        data = np.load(root / arm / 'Tw_ocean.npy', mmap_mode='r', allow_pickle=False)
        observations[arm] = data[sensors, :] - train_mean[sensors, None]
    np.save(out / 'common_truth_weekly_denominator.npy', np.linalg.norm(truth, axis=0), allow_pickle=False)
    rows, drifts = [], {arm: [] for arm in eligible}
    for seed in cfg['endpoint']['teacher_seeds']:
        torch.manual_seed(seed)
        saved = torch.load(prep / f'teacher_{seed}.pt', map_location='cpu', weights_only=True)
        meta = saved['metadata']
        if not (meta['frozen'] and meta['seed'] == seed and meta['scope'] == [0,1669]
                and not meta['test_access'] and not meta['watermarked_retraining']):
            raise ValueError('Frozen teacher identity mismatch')
        model = KernelLSTM(100, 300, 200).to(device='cuda:0', dtype=torch.float64)
        model.load_state_dict(saved['frozen_float64_state_dict'])
        model.eval().requires_grad_(False)
        coefficients = {}
        for arm, Y in observations.items():
            normalized = (Y.T - mean) / std
            tensor = torch.as_tensor(normalized[None], dtype=torch.float64, device='cuda:0')
            with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
                output = model(tensor)[0][0].cpu().numpy().T
            q = output * target_std[:, None] + target_mean[:, None]
            coefficients[arm] = bp @ Y + Z @ q
            np.save(out / f'{arm}_teacher_{seed}_score_coefficients.npy', coefficients[arm][:,lo:hi+1], allow_pickle=False)
            metrics = reconstruction_metrics(U @ coefficients[arm][:,lo:hi+1], truth)
            rows.append({'role': arm, 'teacher_seed': seed, 'candidate_seed': 70,
                'source_role': 'full_Train_in_sample_diagnostic', 'score_indices': [lo, hi],
                'truth_role': 'common_original_train_centered_T', 'metrics': metrics,
                'independent_confirmation': False, 'test_access': False})
        for arm in eligible:
            difference = coefficients[arm] - coefficients['original']
            drifts[arm].append(float(np.sum(difference * (spatial_metric @ difference)) / energy))
        progress('fixed_teacher_diagnostic', seed=seed, arms=eligible)
    lookup = {(r['role'], r['teacher_seed']): r for r in rows}
    contrasts = []
    if set(eligible) == {'full', 'taskoff'}:
        for seed in cfg['endpoint']['teacher_seeds']:
            re = {a: lookup[a, seed]['metrics']['mean_RE'] for a in observations}
            contrasts.append({'teacher_seed': seed, 'RE': re,
                'full_minus_original': re['full'] - re['original'],
                'taskoff_minus_original': re['taskoff'] - re['original'],
                'full_minus_taskoff': re['full'] - re['taskoff']})
    proxy = {}
    for arm in eligible:
        value = read(root / arm / 'optimization_results.json')['unweighted_task_terms']['J']
        actual = float(np.mean(drifts[arm]))
        proxy[arm] = {'linearized_L_J': value, 'actual_full_sequence_functional_drift': actual,
            'actual_per_teacher': drifts[arm], 'actual_minus_proxy': actual - value,
            'scope': 'matched full Train; same five construction teachers; local diagnostic only'}
    write(out / 'metrics.json', {'status': 'DESCRIPTIVE_IN_SAMPLE', 'rows': rows,
          'paired_contrasts': contrasts, 'runtime': rt, 'test_access': False})
    write(out / 'proxy_fidelity.json', proxy)
    write(out / 'statistical_boundary.json', {'CI': None, 'TOST': None, 'MID': None, 'power': None,
          'reason': 'One key/host/construction seed; five construction teachers are not independent confirmation replicates; no domain margin.',
          'task_incremental_benefit': 'UNPROVEN', 'branch_refit_own_target': 'NOT_RUN_NO_NEW_TEST_SCOPE'})
    verify_inputs(cfg)


def process_group_rss(pid):
    total = 0
    for path in Path('/proc').glob('[0-9]*'):
        try:
            if os.getpgid(int(path.name)) != pid:
                continue
            status = (path / 'status').read_text()
            total += next(int(row.split()[1]) * 1024 for row in status.splitlines() if row.startswith('VmRSS:'))
        except (OSError, ProcessLookupError, StopIteration):
            continue
    return total


def supervised(cfg, args, name):
    root = safe_path(cfg['output'])
    started = time.monotonic()
    peak, reason = 0, None
    with (root / f'{name}.log').open('x') as log:
        child = subprocess.Popen([sys.executable, '-B', str(Path(__file__)), *args],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            peak = max(peak, process_group_rss(child.pid))
            if peak > cfg['resources']['rss_bytes'] or time.monotonic() - started > cfg['resources']['wall_seconds_per_stage']:
                reason = 'RESOURCE_LIMIT'
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(1)
        code = child.wait()
    write(root / f'{name}_resource.json', {'exit_code': code, 'peak_process_group_rss_bytes': peak,
          'wall_seconds': time.monotonic() - started, 'limit_reason': reason})
    return code == 0


def finalize(cfg, status, inputs):
    root = safe_path(cfg['output'])
    after = {p: sha(safe_path(p)) == h for p, h in inputs.items()}
    if not all(after.values()):
        status = 'INPUT_CHANGED'
    write(root / 'input_integrity.json', {'status': 'PASS' if all(after.values()) else 'FAIL', 'unchanged': after})
    arm_records = {arm: read(root / arm / 'status.json') if (root / arm / 'status.json').exists()
                   else {'status': 'NOT_RUN_OR_CRASHED', 'downstream_eligible': False} for arm in cfg['arms']}
    write(root / 'summary.json', {'campaign_id': cfg['campaign_id'], 'status': status,
          'arms': arm_records, 'test_access': False, 'new_training': False,
          'independent_confirmation': False, 'task_incremental_benefit': 'UNPROVEN',
          'historical_artifacts_overwritten': False, 'composite_score': None})
    files = [{'path': str(p.relative_to(root)), 'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifact_manifest.json']
    write(root / 'artifact_manifest.json', {'campaign_id': cfg['campaign_id'], 'status': status, 'files': files})
    progress('campaign_complete', status=status, output=str(root))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--run', action='store_true')
    action.add_argument('--arm', choices=['full', 'taskoff'])
    action.add_argument('--blind', choices=['full', 'taskoff'])
    action.add_argument('--endpoint', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    cfg = read(CONFIG)
    validate_config(cfg)
    if args.blind:
        from src.watermark.rp2_da.penalty_candidate_gates import blind_detection
        out = safe_path(cfg['output']) / args.blind
        blind_detection(out / 'Tw.nc', out / 'public_support_schedule.npz',
                        ROOT / 'keys/watermark_v1.key', out / 'detection_results.json')
        return
    if args.arm:
        branch_worker(cfg, args.arm)
        return
    if args.endpoint:
        endpoint_worker(cfg)
        return
    inputs = verify_inputs(cfg)
    # A fresh subprocess is necessary for the locked numerical import policy.
    if args.preflight:
        _, record = runtime()
        progress('preflight_pass', input_count=len(inputs), config_sha256=sha(CONFIG), runtime=record)
        return
    subprocess.run([sys.executable, '-B', str(Path(__file__)), '--preflight'], check=True)
    root = safe_path(cfg['output'])
    root.mkdir(parents=True, exist_ok=False)
    write(root / 'campaign_manifest.json', {'config': cfg, 'config_sha256': sha(CONFIG),
          'state': 'FROZEN_BEFORE_OPTIMIZATION', 'test_access': False})
    status = 'PILOT_COMPLETE_WITH_EVIDENCE_LIMITS'
    for arm in cfg['arms']:
        if not supervised(cfg, ['--arm', arm], arm):
            status = 'EXECUTION_FAILED_NO_RETRY'
            break
    if status != 'EXECUTION_FAILED_NO_RETRY':
        if any(read(root / arm / 'status.json')['downstream_eligible'] for arm in cfg['arms']):
            if not supervised(cfg, ['--endpoint'], 'endpoint'):
                status = 'ENDPOINT_FAILED_NO_RETRY'
        if not all(read(root / arm / 'status.json')['downstream_eligible'] for arm in cfg['arms']):
            status = 'PILOT_RETAINED_GATE_FAILURE'
    finalize(cfg, status, inputs)


if __name__ == '__main__':
    main()
