"""CP-P2-RUNNER-02: full Original Train dependencies, never a watermark.

Only the runner calls ``prepare`` after resource/runtime/guard authorization.
Imports are inert. Numerical dependencies are imported inside authorized
functions. Input files are fixed by exact path and digest; no discovery of
Test, historical results, keys, or watermarked data is needed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import resource
import signal
import sys
import time
from dataclasses import asdict

from .errors import ContractError, PhaseBoundaryViolation
from .phase2_guard import (
    CANONICAL_CELL_ID, CANONICAL_PREPARATION_ROLE, CanonicalCell,
    CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
    RuntimeEnvironmentIdentity,
)

ROOT = Path('/home/gaoyutao/OISSTv2')
TRAIN = ROOT / 'data/processed/oisst_train_original.nc'
MASK = ROOT / 'data/lsmask.nc'
SOURCE_HASHES = {
    TRAIN: 'e7fb6850e2e8ca4d71b6be289636eef2f3aed4af1dc6797b055ca133837e3ea5',
    MASK: '7f5a9e7459a42c29ec5658e1458f71205034de1a01fc30f8225d5905a8fe2078',
}
OUTPUT = ROOT / 'artifacts/rp2_da/development/feasibility' / CANONICAL_CELL_ID / 'preparation'
SEEDS = (90, 91, 92, 93, 94)
N, M, P, K, R = 44219, 1670, 832, 300, 100
RSS_CAP = 64 * 1024**3
WALL_SECONDS = 21600
CHECKPOINT = 'CP-P2-RUNNER-02'


def sha256(path: Path) -> str:
    """Hash an already allowlisted source, code file, or owned output."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def output_for(attempt_id: str) -> Path:
    if type(attempt_id) is not str or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', attempt_id):
        raise ContractError('A safe, explicit attempt ID is required.')
    path = OUTPUT / attempt_id
    # Reject symlinks before constructing any writer; never redirect old results.
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise PhaseBoundaryViolation('Symlinked preparation output is forbidden.')
    return path


def establish_resources() -> dict:
    """A hard address-space ceiling conservatively bounds process RSS.

    Linux RLIMIT_RSS alone is ineffective. RLIMIT_AS also counts mappings and
    GPU host address reservations, so it can abort earlier than an RSS-only
    limit. That stricter allocation failure is retained, never worked around.
    The entry additionally runs under a process-group wall-time wrapper.
    """
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = RSS_CAP if hard == resource.RLIM_INFINITY else min(RSS_CAP, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    if resource.getrlimit(resource.RLIMIT_AS) != (cap, cap):
        raise ContractError('Address-space hard limit was not applied.')
    def timeout_handler(signum, frame):
        raise TimeoutError('Preparation reached the six-hour wall limit.')
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(WALL_SECONDS)
    return {'rss_cap_bytes': RSS_CAP, 'address_space_hard_cap_bytes': cap,
            'enforcement': 'RLIMIT_AS (stronger allocation ceiling than RSS)',
            'wall_seconds': WALL_SECONDS, 'alarm_active': True,
            'process_group_wrapper': 'GNU timeout TERM at 21600s, KILL after 30s',
            'solver_instances': 0}


def verify_records() -> dict:
    lock = LockIdentity()
    records = {}
    for name, expected in (
        (lock.scientific_lock_id, lock.scientific_lock_sha256),
        (lock.execution_lock_id, lock.execution_lock_sha256),
        (lock.runtime_record_id, lock.runtime_record_sha256),
    ):
        path = ROOT / 'docs' / (name + '.md')
        actual = sha256(path)
        if actual != expected:
            raise ContractError('Authority record changed: ' + name)
        records[name] = actual
    # Reuse the native architecture/normalizer without changing their code.
    model_path = ROOT / 'downstream/sdeim_python/src/sdeim/lstm.py'
    if sha256(model_path) != '0eac1137a272e72f068ae39a4b8ac229ad58d4b33384f95a9953204beea5d3cc':
        raise ContractError('Locked native teacher implementation changed.')
    records[str(model_path.relative_to(ROOT))] = sha256(model_path)
    for relative in ('scripts/rp2_da/run_canonical_taskoff.py',
                     'src/watermark/rp2_da/preparation.py',
                     'src/watermark/rp2_da/phase2_guard.py'):
        records[relative] = sha256(ROOT / relative)
    return records


def observe_runtime(policy: CudaDeterministicPolicy):
    """Inspect the actual interpreter/packages; no Clarabel import."""
    policy.validate()
    if platform.python_implementation() != 'CPython' or sys.prefix != str(ROOT / '.venv'):
        raise ContractError('Run inside the locked CPython .venv.')
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'scipy', 'torch', 'clarabel', 'netCDF4')}
    if versions['torch'] != '2.5.1':
        raise ContractError('PyTorch distribution identity differs from closure.')
    if any(name in sys.modules for name in ('numpy', 'scipy', 'torch')):
        raise PhaseBoundaryViolation('Numerical runtime must start in a fresh worker.')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = policy.cublas_workspace_config
    import torch
    if torch.cuda.is_initialized():
        raise PhaseBoundaryViolation('CUDA context initialized before deterministic policy.')
    runtime = RuntimeEnvironmentIdentity(
        python_version=platform.python_version(), environment_root=sys.prefix,
        numpy_version=versions['numpy'], scipy_version=versions['scipy'],
        clarabel_version=versions['clarabel'], torch_runtime_version=str(torch.__version__),
        torch_cuda_version=torch.version.cuda, cuda_available=bool(torch.cuda.is_available()),
        cuda_device_count=int(torch.cuda.device_count()),
        # Use NVML properties to enumerate names only after policy application.
        device_names=RuntimeEnvironmentIdentity().device_names,
    )
    runtime.validate()
    return runtime, versions, torch


def apply_policy_and_bind(torch, runtime, policy, index: int, requested_name=None, requested_uuid=None):
    if type(index) is not int or not 0 <= index < runtime.cuda_device_count:
        raise ContractError('An explicit available CUDA index is required.')
    if torch.cuda.is_initialized():
        raise PhaseBoundaryViolation('Deterministic policy must precede CUDA context initialization.')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(32)  # Native teacher CPU-side setting; BLAS stays one thread.
    observed = CudaDeterministicPolicy(
        torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        torch_deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
    )
    observed.validate()
    torch.cuda.set_device(index)
    names = tuple(torch.cuda.get_device_name(i) for i in range(runtime.cuda_device_count))
    if names != runtime.device_names:
        raise ContractError('Observed GPU inventory differs from closure v1.1.')
    props = torch.cuda.get_device_properties(index)
    uuid = str(getattr(props, 'uuid', 'unavailable'))
    if requested_name is not None and names[index] != requested_name:
        raise ContractError('Requested CUDA device name mismatch.')
    if requested_uuid is not None and uuid != requested_uuid:
        raise ContractError('Requested CUDA UUID is not verified.')
    return {'applied': True, 'read_back_verified': True, 'settings': asdict(observed),
            'device_index': index, 'device_name': names[index], 'device_uuid': uuid,
            'device_names_observed': list(names), 'cudnn_version': torch.backends.cudnn.version(),
            'cpu_fallback': False, 'multi_gpu': False}


def decoded_ocean(variable, indices):
    """One explicit packed -> float64 decode; reject both missing attributes."""
    import numpy as np
    variable.set_auto_maskandscale(False)
    scale = np.float64(getattr(variable, 'scale_factor', 1))
    offset = np.float64(getattr(variable, 'add_offset', 0))
    if not np.isfinite(scale) or not np.isfinite(offset):
        raise ContractError('Nonfinite packing metadata.')
    out = np.empty((len(indices), variable.shape[0]), dtype=np.float64)
    for t in range(variable.shape[0]):
        raw = np.asarray(variable[t]).reshape(-1, order='C')[indices]
        for name in ('_FillValue', 'missing_value'):
            for invalid in np.atleast_1d(getattr(variable, name, [])):
                if np.any(raw == invalid):
                    raise ContractError('Missing ocean value; no fill/clipping permitted.')
        out[:, t] = raw.astype(np.float64) * scale + offset
    if not np.isfinite(out).all():
        raise ContractError('Nonfinite ocean values.')
    return out


def load_support():
    import netCDF4
    import numpy as np
    access = []
    for path, expected in SOURCE_HASHES.items():
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise PhaseBoundaryViolation('Source symlinks forbidden.')
        actual = sha256(path)
        access.append({'path': str(path), 'mode': 'read_only', 'sha256': actual,
                       'purpose': 'full_Original_Train_preparation'})
        if actual != expected:
            raise ContractError('Source hash mismatch: ' + path.name)
    with netCDF4.Dataset(MASK, 'r') as nc:
        mask_variable = nc['mask']
        mask_variable.set_auto_maskandscale(False)
        mask = np.asarray(mask_variable[0]) == 1
        lat, lon = np.asarray(nc['lat'][:]), np.asarray(nc['lon'][:])
    if mask.shape != (180, 360) or mask.sum() != N:
        raise ContractError('Canonical grid/ocean support mismatch.')
    if not (np.diff(lat) < 0).all() or not (np.diff(lon) > 0).all():
        raise ContractError('Canonical coordinate ordering mismatch.')
    indices = np.flatnonzero(mask.reshape(-1, order='C')).astype(np.int64)
    with netCDF4.Dataset(TRAIN, 'r') as nc:
        sst_variable = nc['sst']
        sst_variable.set_auto_maskandscale(False)
        if tuple(sst_variable.shape) != (M, 180, 360):
            raise ContractError('Canonical Train shape mismatch.')
        if not np.array_equal(nc['lat'][:], lat) or not np.array_equal(nc['lon'][:], lon):
            raise ContractError('Source/mask coordinates disagree.')
        times, bounds = np.asarray(nc['time'][:]), np.asarray(nc['time_bnds'][:])
        if not (np.diff(times) > 0).all():
            raise ContractError('Time ordering mismatch.')
        physical = decoded_ocean(sst_variable, indices)
        packing = {key: np.asarray(getattr(nc['sst'], key)).tolist()
                   for key in ('scale_factor', 'add_offset', 'missing_value', '_FillValue')
                   if hasattr(nc['sst'], key)}
        time_meta = {key: str(getattr(nc['time'], key)) for key in ('units', 'calendar')
                     if hasattr(nc['time'], key)}
    mean, std = physical.mean(axis=1), physical.std(axis=1, ddof=1)
    physical -= mean[:, None]
    arrays = {'train_anomalies': physical, 'train_mean': mean, 'train_std': std,
              'ocean_indices': indices, 'ocean_mask': mask, 'lat': lat, 'lon': lon,
              'time': times, 'time_bounds': bounds}
    record = {'source_access': access, 'shape': [N, M], 'grid': [180, 360],
              'ocean_cells': N, 'land_cells': 180*360-N, 'dtype': 'float64',
              'orientation': 'ocean_point_by_time', 'flattening': 'C lat_lon',
              'scope': [0, 1669], 'packing': packing, 'time_metadata': time_meta,
              'validation_confirmation_source_values': 'included solely in full Train preparation',
              'validation_workflow': False, 'confirmation_workflow': False, 'test_access': False}
    return arrays, record


def pair_schedule():
    import numpy as np
    starts = [52*b for b in range(30)] + [1566, 1618]
    weeks = np.array([(start+2*p, start+2*p+1) for start in starts for p in range(26)], dtype=np.int64)
    j = np.zeros((M, P), dtype=np.float64)
    j[weeks[:, 0], np.arange(P)] = 1/np.sqrt(2.)
    j[weeks[:, 1], np.arange(P)] = -1/np.sqrt(2.)
    return {'pair_weeks': weeks, 'pair_global_ids': np.arange(P),
            'pair_block_ids': np.repeat(np.arange(32), 26),
            'pair_local_ids': np.tile(np.arange(26), 32), 'J': j}


def prepare_basis(support):
    import numpy as np
    import scipy.linalg as la
    x = support['train_anomalies']
    # Fresh full-scope economy GESDD produces one coherent U/Sigma/V triplet.
    u, sigma, vt = la.svd(x, full_matrices=False, check_finite=True, lapack_driver='gesdd')
    uk, sk, vk = u[:, :K].copy(), sigma[:K].copy(), vt[:K].T.copy()
    del u, vt
    # Fix paired signs deterministically, preserving the triplet product.
    signs = np.sign(uk[np.argmax(np.abs(uk), axis=0), np.arange(K)])
    signs[signs == 0] = 1
    uk *= signs
    vk *= signs
    u_error = float(la.norm(uk.T @ uk - np.eye(K), 2))
    v_error = float(la.norm(vk.T @ vk - np.eye(K), 2))
    coefficients = uk.T @ x
    triplet_error = float(la.norm(coefficients.T - vk*sk, 'fro') / la.norm(sk))
    if max(u_error, v_error, triplet_error) > 1e-10:
        raise ContractError('POD triplet dependency check failed.')
    schedule = pair_schedule()
    area = np.cos(np.deg2rad(support['lat'].astype(np.float64)[support['ocean_indices']//360]))
    area /= la.norm(area)
    qs = la.orth(np.column_stack((uk, area)))
    w = schedule['J'].T @ vk
    qt = la.orth(w)
    _, _, pivot = la.qr(uk[:, :R].T, mode='economic', pivoting=True, check_finite=True)
    sensors = np.asarray(pivot[:R], dtype=np.int64)
    b = uk[sensors]
    bp, z = la.pinv(b), la.null_space(b)
    rank, cond = int(np.linalg.matrix_rank(b)), float(np.linalg.cond(b))
    bz = float(la.norm(b@z, 2))
    zz = float(la.norm(z.T@z-np.eye(K-R), 2))
    if rank != R or cond > 1e8 or z.shape != (K, K-R) or max(bz, zz) > 1e-10:
        raise ContractError('CPQR/kernel dependency check failed.')
    arrays = {'U300': uk, 'Sigma300': sk, 'V300': vk, 'singular_values': sigma,
              'area_weights': area, 'Q_s': qs, 'Q_tau': qt, 'JtV300': w,
              'sensor_indices': sensors, 'B': b, 'B_pseudoinverse': bp, 'Z': z,
              'train_sensor_observations': x[sensors],
              'train_kernel_targets': z.T @ coefficients, **schedule}
    record = {'recipe': 'full Original Train exact float64 economy gesdd; coupled max-abs U sign',
              'scope': [0, M-1], 'k': K, 'r': R, 'N': N, 'M': M, 'P': P,
              'U_orthogonality': u_error, 'V_orthogonality': v_error,
              'triplet_relative_residual': triplet_error,
              'Q_s_shape': list(qs.shape), 'Q_tau_shape': list(qt.shape),
              'orth_recipe': 'scipy.linalg.orth default SVD rank tolerance',
              'CPQR_rule': 'pivoted QR of U[:, :100].T', 'B_rank': rank,
              'B_condition': cond, 'BZ_residual': bz, 'Z_orthogonality': zz,
              'six_week_remainder': list(range(1560, 1566)),
              'dominant_order_certificate': None, 'reason': 'no solver/candidate in CP-02',
              'BLAS_threads': 1, 'dictionary_generated': False}
    return arrays, record


def normalize(support, basis):
    import numpy as np
    x, y = basis['train_sensor_observations'], basis['train_kernel_targets']
    def fit(values):
        mean = values.mean(axis=1)
        std = values.std(axis=1, ddof=1)
        replace = (~np.isfinite(std)) | (std <= np.finfo(np.float64).eps)
        std = std.copy()
        std[replace] = 1.0
        return mean, std, int(replace.sum())
    input_mean, input_std, input_replaced = fit(x)
    target_mean, target_std, target_replaced = fit(y)
    norm = {'input_mean': input_mean, 'input_std': input_std,
            'target_mean': target_mean, 'target_std': target_std}
    x_energy = float(np.sum(np.square(support['train_anomalies']), dtype=np.float64))
    if not np.isfinite(x_energy) or x_energy <= 0:
        raise ContractError('Full Train energy denominator invalid.')
    record = {'scope': [0, M-1], 'dtype': 'float64', 'ddof': 1,
              'includes_six_week_remainder': True,
              'std_fallback': 'nonfinite or <= eps_float64 -> 1',
              'input_fallback_count': input_replaced, 'target_fallback_count': target_replaced,
              'denominators': {'L_Y': R*M, 'L_Q': x_energy, 'L_J_per_teacher': x_energy,
                               'teacher_average_count': 5, 'L_E': N*M*(0.001941739**2)},
              'task_weights': [0, 0, 0], 'energy_weight': 1e-2,
              'raw_L_Y': None, 'raw_L_Q': None, 'raw_L_J': None,
              'raw_term_reason': 'not computed; preparation only', 'test_denominator': None}
    return norm, record


def train_teacher(seed, torch, index, basis, norm, output):
    import numpy as np
    from downstream.sdeim_python.src.sdeim.lstm import KernelLSTM
    if seed not in SEEDS:
        raise ContractError('Unregistered teacher seed.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(f'cuda:{index}')
    model = KernelLSTM(R, K, K-R).to(device=device, dtype=torch.float32)
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (biases if 'bias' in name else weights).append(parameter)
    optimizer = torch.optim.Adam([
        {'params': weights, 'weight_decay': 1e-4},
        {'params': biases, 'weight_decay': 0.0},
    ], lr=.01, betas=(.9, .999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.1)
    xn = (basis['train_sensor_observations']-norm['input_mean'][:, None])/norm['input_std'][:, None]
    yn = (basis['train_kernel_targets']-norm['target_mean'][:, None])/norm['target_std'][:, None]
    x = torch.from_numpy(xn.T.astype(np.float32))[None].to(device)
    y = torch.from_numpy(yn.T.astype(np.float32))[None].to(device)
    model.train()
    losses, rates = [], []
    started = time.monotonic()
    for epoch in range(300):
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(x, None)  # Zero recurrent state each full sequence.
        loss = torch.nn.functional.mse_loss(prediction, y, reduction='mean')
        if not torch.isfinite(loss).item():
            raise RuntimeError('Nonfinite teacher training loss.')
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        rates.append(optimizer.param_groups[0]['lr'])
        scheduler.step()
        if epoch == 0 or (epoch+1) % 50 == 0:
            print(f'teacher={seed} epoch={epoch+1}/300 training_loss={losses[-1]:.8g}', flush=True)
    model.eval()
    model.requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Teacher freezing failed.')
    native = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    double = {name: value.to(dtype=torch.float64) for name, value in native.items()}
    if not all(torch.equal(double[name].float(), value) for name, value in native.items()):
        raise RuntimeError('Frozen float64 state conversion failed.')
    record = {'teacher_id': f'teacher_{seed}', 'seed': seed, 'seed_role': 'fixed_teacher',
              'scope': [0, M-1], 'epochs': 300, 'architecture': [100, 300, 200],
              'layers': 1, 'dropout': 0, 'optimizer': 'Adam', 'lr': .01,
              'weight_decay_weights_only': 1e-4, 'bias_weight_decay': 0,
              'betas': [.9, .999], 'eps': 1e-8, 'drop_period': 50, 'drop_factor': .1,
              'early_stopping': False, 'recurrent_initialization': 'zeros_each_full_sequence',
              'training_dtype': 'float32', 'frozen_analysis_dtype': 'float64',
              'frozen': True, 'requires_grad': False, 'training_mode_after_fit': False,
              'watermarked_retraining': False, 'test_access': False,
              'device_index': index, 'seconds': time.monotonic()-started,
              'training_losses': losses, 'learning_rates': rates, 'JVP_computed': False}
    path = output / f'teacher_{seed}.pt'
    with path.open('xb') as stream:
        torch.save({'native_state_dict': native, 'frozen_float64_state_dict': double,
                    'metadata': record}, stream)
    record['checkpoint'] = path.name
    record['checkpoint_sha256'] = sha256(path)
    # Parameters/state digest does not depend on torch.save container framing.
    for label, state in (('native', native), ('float64', double)):
        digest = hashlib.sha256()
        for name in sorted(state):
            digest.update(name.encode()+b'\0')
            digest.update(state[name].numpy().tobytes(order='C'))
        record[label+'_state_sha256'] = digest.hexdigest()
    return record


def prepare(*, output: Path, attempt_id: str, guard: Phase2Guard, runtime_record: dict,
            torch, device_index: int) -> dict:
    """Prepare only; callers cannot dispatch solver or candidate stages here."""
    if output != output_for(attempt_id):
        raise ContractError('Output/attempt mismatch.')
    relative = str((output/'preparation_manifest.json').relative_to(ROOT))
    def permit(action):
        guard.require(action, output_path=relative, source_role=CANONICAL_PREPARATION_ROLE)
    permit(Phase2Action.ORIGINAL_TRAIN_PREPARATION)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)  # Never overwrite or auto-retry.
    files = {}
    common = {'state': 'FEASIBILITY_ATTEMPT', 'checkpoint': CHECKPOINT,
              'attempt_id': attempt_id, 'cell': asdict(CanonicalCell()),
              'source_role': CANONICAL_PREPARATION_ROLE, 'scientific_claim': 'none',
              'denominator_eligible': False, 'visibility': 'private_preparation',
              'dictionary_generated': False, 'solver_imported': False, 'solver_executed': False,
              'candidate_generated': False, 'embedding': False, 'detection': False,
              'evaluation': False, 'test_access': False}
    def write(name, value):
        path = output / name
        temp = path.with_suffix(path.suffix+'.tmp')
        temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
        temp.replace(path)
        files[name] = {'sha256': sha256(path), 'kind': 'metadata'}
    def save_arrays(arrays):
        import numpy as np
        for name, array in arrays.items():
            path = output / (name+'.npy')
            with path.open('xb') as stream:
                np.save(stream, array, allow_pickle=False)
            files[path.name] = {'sha256': sha256(path), 'shape': list(array.shape), 'dtype': str(array.dtype)}
    stage = 'runtime'
    started = time.monotonic()
    try:
        write('runtime_provenance.json', {**common, **runtime_record})
        stage = 'support'
        print('Preparing canonical Original Train support', flush=True)
        support, provenance = load_support()
        save_arrays(support)
        write('support_provenance.json', {**common, **provenance})
        stage = 'basis'
        permit(Phase2Action.BASIS_PREPARATION)
        print('Preparing full Train float64 POD/CPQR/temporal dependencies', flush=True)
        basis, provenance = prepare_basis(support)
        save_arrays(basis)
        write('basis_provenance.json', {**common, **provenance})
        stage = 'normalization'
        permit(Phase2Action.NORMALIZATION_PREPARATION)
        norm, provenance = normalize(support, basis)
        save_arrays(norm)
        write('normalization_provenance.json', {**common, **provenance})
        # Retain full support provenance, but release large arrays before CUDA fit.
        del support
        basis = {key: basis[key] for key in ('train_sensor_observations', 'train_kernel_targets')}
        stage = 'teachers'
        permit(Phase2Action.TEACHER_PREPARATION)
        teachers = []
        write('teacher_provenance.json', {**common, 'status': 'IN_PROGRESS', 'scheduled_seeds': list(SEEDS), 'teachers': teachers})
        for seed in SEEDS:
            stage = f'teacher_{seed}'
            rec = train_teacher(seed, torch, device_index, basis, norm, output)
            files[rec['checkpoint']] = {'sha256': rec['checkpoint_sha256'], 'kind': 'frozen_teacher'}
            teachers.append(rec)
            write('teacher_provenance.json', {**common, 'status': 'IN_PROGRESS', 'scheduled_seeds': list(SEEDS), 'teachers': teachers})
        write('teacher_provenance.json', {**common, 'status': 'COMPLETE', 'scheduled_seeds': list(SEEDS), 'teachers': teachers})
        if 'clarabel' in sys.modules:
            raise PhaseBoundaryViolation('Forbidden solver import detected.')
        result = {**common, 'preparation_status': 'COMPLETE', 'teacher_count': len(teachers),
                  'seconds': time.monotonic()-started,
                  'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  'files': dict(files), 'next_step': 'STOP_AFTER_PREPARATION'}
        write('preparation_manifest.json', result)
        return result
    except BaseException as exc:
        failure = {**common, 'preparation_status': 'FAILED', 'stage': stage,
                   'failure_kind': type(exc).__name__, 'reason': str(exc),
                   'scientific_failure_status': 'DATA_CONTRACT_MISMATCH' if isinstance(exc, ContractError) else None,
                   'completed_files': dict(files), 'seconds': time.monotonic()-started}
        write('failure_record.json', failure)
        raise
