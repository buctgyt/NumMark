"""Diagnose the one canonical TASK_OFF solve without changing its formulation.

The first stage compares the final CSC rows with the original expanded V1
affine map. The second stage reports zero-coefficient margins and conditioning.
Only after both pass is one diagnostic Phase-I solve run. No candidate is
constructed and no downstream or Test workflow is entered.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CELL = 'RP2_P2_CANONICAL_EMBED001_S70_TASKOFF'
BASE = ROOT / 'artifacts/rp2_da/development/feasibility' / CELL
FINAL = BASE / 'final_solve/taskoff_s70_first_v1'
OUT = BASE / 'diagnosis/taskoff_diagnosis_v1'
DET = BASE / 'detection_soc_compressed/taskoff_s70_v1'
AFFINE = BASE / 'detection_affine_map/taskoff_s70_v1'
REP = BASE / 'representation_soc/taskoff_s70_v1'
CLOSURE = BASE / 'dependency_closure/taskoff_s70_v1'
P_DIM = 480
BIT_COUNT = 240
SOC_DIM = 482
FLOOR_OFFSET = BIT_COUNT * SOC_DIM
DETECTION_ROWS = FLOOR_OFFSET + BIT_COUNT
TOTAL_ROWS = DETECTION_ROWS + 481 + 481
TOL = 1e-8


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)
    path.chmod(0o600)


def npy_memmap_slice(path: Path, start: int, stop: int) -> np.ndarray:
    """Map only a row slice of a large .npy array.

    The expanded V1 affine map is ~141 GiB.  Mapping the complete array is
    unnecessary for the bit-by-bit audit and can exceed a process address-space
    limit even though each audit block is small.  The header is read first so
    the returned view remains an exact view of the original on-disk array.
    """
    with path.open('rb') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10_000)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=10_000)
        elif version == (3, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=10_000)
        else:
            raise ValueError(f'unsupported .npy version: {version}')
        header_bytes = stream.tell()
    require(0 <= start <= stop <= shape[0], f'invalid row slice {start}:{stop} for {shape}')
    require(len(shape) in (1, 2), f'unsupported array rank for {path}: {shape}')
    row_width = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) == 2 else 1
    item_bytes = int(np.dtype(dtype).itemsize)
    if fortran_order and len(shape) == 2:
        # A row interval is strided in a Fortran-order file.  Map each column
        # separately and assemble only this bit-sized block.
        columns = []
        for column in range(shape[1]):
            offset = header_bytes + (column * shape[0] + start) * item_bytes
            columns.append(np.memmap(path, mode='r', dtype=dtype, offset=offset,
                                     shape=(stop - start,), order='C'))
        return np.column_stack(columns)
    offset = header_bytes + start * row_width * item_bytes
    view_shape = (stop - start, *shape[1:]) if len(shape) == 2 else (stop - start,)
    return np.memmap(path, mode='r', dtype=dtype, offset=offset, shape=view_shape, order='C')


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def cone_residual(vector: np.ndarray, cones: list[dict]) -> dict:
    cursor = 0
    absolute = 0.0
    relative = 0.0
    for cone in cones:
        block = vector[cursor:cursor + cone['dimension']]
        if cone['type'] == 'SecondOrderConeT':
            violation = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        else:
            violation = max(0.0, -float(np.min(block)))
        absolute = max(absolute, violation)
        relative = max(relative, violation / max(1.0, float(np.linalg.norm(block))))
        cursor += cone['dimension']
    if cursor != vector.size:
        raise ValueError('Cone dimensions do not cover the vector')
    return {'max_absolute_violation': absolute, 'max_relative_violation': relative}


def runtime_and_guard(output_ref: str):
    import importlib.metadata
    import platform
    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
        RuntimeEnvironmentIdentity,
    )
    from src.watermark.rp2_da.preparation import apply_policy_and_bind
    policy = CudaDeterministicPolicy()
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'scipy', 'torch', 'clarabel')}
    import torch
    runtime = RuntimeEnvironmentIdentity(
        python_version=platform.python_version(), environment_root=sys.prefix,
        numpy_version=versions['numpy'], scipy_version=versions['scipy'],
        clarabel_version=versions['clarabel'], torch_runtime_version=str(torch.__version__),
        torch_cuda_version=torch.version.cuda, cuda_available=bool(torch.cuda.is_available()),
        cuda_device_count=int(torch.cuda.device_count()),
        device_names=RuntimeEnvironmentIdentity().device_names,
    )
    runtime.validate()
    policy.validate()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = policy.cublas_workspace_config
    device = apply_policy_and_bind(torch, runtime, policy, 0,
                                   requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
    guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    guard.require(Phase2Action.SOLVER_EXECUTION, output_path=output_ref)
    return runtime, versions, device


def main() -> None:
    started = time.monotonic()
    if OUT.exists():
        raise RuntimeError('Diagnosis output already exists; no overwrite is allowed')
    OUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_AS, (64 * 1024**3, 64 * 1024**3))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('diagnosis reached six-hour limit')))
    signal.alarm(21600)
    input_hashes = {}
    try:
        from scipy import sparse
        from src.watermark.rp2_da.solver.detection_soc import bit_specs

        # Immutable identity checks. The scientific lock and all prior numerical
        # artifacts remain read-only inputs to this diagnosis.
        for path, expected in (
            (ROOT / 'docs/RP2_PreImplementation_Lock_v1.81.md', 'e2e351512b93cc73f0a62057523ace40e009a0cffe2c70cd752c347cc1336999'),
            (ROOT / 'docs/RP2_Phase2_Implementation_Lock_v1.1.md', '8ce6d09f6b3cf01d10db5321d800c7cded2d59e63bfbd468598c6ddf71ebbe25'),
            (ROOT / 'docs/RP2_Runtime_Environment_Closure_Record_v1.1.md', 'cc9e71c991013f035c105cbdbe5f75d824e9ee809d0afd5e0d12d3c7b57f163c'),
        ):
            observed = sha256(path)
            if observed != expected:
                raise ValueError(f'lock identity mismatch: {path.name}')
            input_hashes[str(path.relative_to(ROOT))] = observed
        for relative, expected in (
            ('final_solve/taskoff_s70_first_v1/A.npz', '785de8ef4a8ad31e04f285e0fb06d51fa57d73f99880d5b92c03d13ab989accf'),
            ('final_solve/taskoff_s70_first_v1/b.npy', 'db563bbc5bc02e4df9e81ad013c7067ed9c7717eea4b3a6632664fbf4e6ed4dc'),
            ('final_solve/taskoff_s70_first_v1/cone_list.json', '4cb55025fe89dcbf5a4a0b661352613a715d828f693ccf39f9554ce272247836'),
            ('detection_affine_map/taskoff_s70_v1/A_detection.npy', '7ce4c619b7325437105f08e846b19b8c3e4c86f2ff89f22ae53d2ba559bfece1'),
            ('detection_affine_map/taskoff_s70_v1/r_detection.npy', '3641d12c4460bbc9fa224e973776df9383601c1c6e283c7d3289a8dc8d5ccb5a'),
            ('detection_affine_map/taskoff_s70_v1/bit_metadata.json', 'c8a3e1c2fc4181565a1798af1f48ff1cb9840a1ae086463ea8599b31d115706c'),
            ('detection_soc_compressed/taskoff_s70_v1/equivalence_validation.json', 'b31d9cf6dd9f8dfc47a914cb2e2573e6e0ddb02eb4ac42bea8391b2499aa07db'),
            ('representation_soc/taskoff_s70_v1/representation_validation.json', '1739bd00c9778f5f378cee2d9e7ce3d1d8a7e0fa35e846532de812021fc63f8a'),
        ):
            path = BASE / relative
            observed = sha256(path)
            if observed != expected:
                raise ValueError(f'input artifact identity mismatch: {relative}')
            input_hashes[str(path.relative_to(ROOT))] = observed

        runtime, versions, device = runtime_and_guard(str(OUT.relative_to(ROOT)))
        import clarabel
        if clarabel.__version__ != '0.11.1':
            raise ValueError('Clarabel version mismatch')
        import numpy as np

        # Load the exact saved final matrix and locked row order.
        final_A = sparse.load_npz(FINAL / 'A.npz').tocsc()
        final_b = np.load(FINAL / 'b.npy', allow_pickle=False)
        final_cones = json.loads((FINAL / 'cone_list.json').read_text())['cones']
        if final_A.shape != (TOTAL_ROWS, P_DIM) or final_b.shape != (TOTAL_ROWS,):
            raise ValueError('Final solver dimensions are not canonical')
        if sum(item['dimension'] for item in final_cones) != TOTAL_ROWS or len(final_cones) != 482:
            raise ValueError('Final cone offsets are inconsistent')
        if final_A.dtype != np.float64 or final_b.dtype != np.float64:
            raise TypeError('Final solver data is not float64')
        bit_meta = json.loads((AFFINE / 'bit_metadata.json').read_text())
        specs = bit_specs(bit_meta)
        a_path = AFFINE / 'A_detection.npy'
        r_path = AFFINE / 'r_detection.npy'
        # Validate headers without mapping the 141 GiB expanded matrix.  Each
        # bit is mapped only for the duration of its exact equivalence check.
        with a_path.open('rb') as stream:
            a_version = np.lib.format.read_magic(stream)
            if a_version == (1, 0):
                a_shape, a_fortran, a_dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10_000)
            elif a_version in ((2, 0), (3, 0)):
                a_header = np.lib.format.read_array_header_2_0
                a_shape, a_fortran, a_dtype = a_header(stream, max_header_size=10_000)
            else:
                raise ValueError(f'unsupported affine .npy version: {a_version}')
        with r_path.open('rb') as stream:
            r_version = np.lib.format.read_magic(stream)
            if r_version == (1, 0):
                r_shape, r_fortran, r_dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10_000)
            elif r_version in ((2, 0), (3, 0)):
                r_header = np.lib.format.read_array_header_2_0
                r_shape, r_fortran, r_dtype = r_header(stream, max_header_size=10_000)
            else:
                raise ValueError(f'unsupported affine .npy version: {r_version}')
        if a_shape != (36_790_208, 480) or r_shape != (36_790_208,):
            raise ValueError('Expanded detection affine dimensions are wrong')
        if a_dtype != np.dtype(np.float64) or r_dtype != np.dtype(np.float64) or not a_fortran or r_fortran:
            raise TypeError('Expanded detection affine precision/order is wrong')

        rng = np.random.Generator(np.random.PCG64(70))
        probes = np.vstack((
            np.zeros(P_DIM, dtype=np.float64),
            rng.normal(0.0, 1e-5, P_DIM),
            rng.normal(0.0, 1e-4, P_DIM),
            np.eye(P_DIM, dtype=np.float64)[0] * 1e-4,
            np.ones(P_DIM, dtype=np.float64) * 1e-5,
        ))
        solver_projection = final_b[:, None] - final_A @ probes.T
        max_margin_error = 0.0
        max_floor_error = 0.0
        max_soc_error = 0.0
        max_scalar_error = 0.0
        max_vector_error = 0.0
        max_alpha_error = 0.0
        per_bit = []
        margin_matrix = np.zeros((BIT_COUNT, probes.shape[0]), dtype=np.float64)
        for spec in specs:
            a_slice = npy_memmap_slice(a_path, spec.start, spec.stop)
            r_slice = npy_memmap_slice(r_path, spec.start, spec.stop)
            direct = np.asarray(a_slice @ probes.T + r_slice[:, None], dtype=np.float64)
            direct_margin = spec.payload_sign * np.sum(direct, axis=0, dtype=np.float64) - spec.alpha * np.linalg.norm(direct, axis=0)
            margin_matrix[spec.bit_id, :] = direct_margin
            solver_soc = solver_projection[spec.bit_id * SOC_DIM:(spec.bit_id + 1) * SOC_DIM, :]
            solver_floor = solver_projection[FLOOR_OFFSET + spec.bit_id, :]
            solver_margin = solver_soc[0, :] - np.linalg.norm(solver_soc[1:, :], axis=0)
            direct_floor = spec.payload_sign * np.sum(direct, axis=0, dtype=np.float64) - spec.floor
            margin_error = np.max(np.abs(solver_margin - direct_margin))
            floor_error = np.max(np.abs(solver_floor - direct_floor))
            scalar_error = np.max(np.abs(solver_soc[0, :] - spec.payload_sign * np.sum(direct, axis=0, dtype=np.float64)))
            vector_error = np.max(np.abs(np.linalg.norm(solver_soc[1:, :], axis=0) - spec.alpha * np.linalg.norm(direct, axis=0)))
            alpha_error = np.max(np.abs(np.linalg.norm(solver_soc[1:, :], axis=0) - spec.alpha * np.linalg.norm(direct, axis=0)))
            soc_error = np.max(np.abs((solver_soc[0, :] - np.linalg.norm(solver_soc[1:, :], axis=0)) - direct_margin))
            max_margin_error = max(max_margin_error, float(margin_error))
            max_floor_error = max(max_floor_error, float(floor_error))
            max_scalar_error = max(max_scalar_error, float(scalar_error))
            max_vector_error = max(max_vector_error, float(vector_error))
            max_alpha_error = max(max_alpha_error, float(alpha_error))
            max_soc_error = max(max_soc_error, float(soc_error))
            solver_soc_membership = solver_soc[0, :] + TOL >= np.linalg.norm(solver_soc[1:, :], axis=0)
            direct_soc_membership = direct_margin >= -TOL
            solver_floor_membership = solver_floor + TOL >= 0.0
            direct_floor_membership = direct_floor >= -TOL
            per_bit.append({'bit_id': spec.bit_id, 'count': spec.count, 'payload_sign': spec.payload_sign,
                            'alpha': spec.alpha, 'floor': spec.floor,
                            'max_margin_abs_error': float(margin_error), 'max_floor_abs_error': float(floor_error),
                            'max_scalar_abs_error': float(scalar_error), 'max_vector_norm_abs_error': float(vector_error),
                            'max_soc_residual_abs_error': float(soc_error),
                            'all_solver_soc_membership': bool(np.all(solver_soc_membership)),
                            'all_floor_nonnegative': bool(np.all(solver_floor_membership)),
                            'soc_membership_agreement': bool(np.all(solver_soc_membership == direct_soc_membership)),
                            'floor_membership_agreement': bool(np.all(solver_floor_membership == direct_floor_membership))})
        eq_pass = bool(max_margin_error <= 2e-8 and max_floor_error <= 2e-8
                       and max_scalar_error <= 2e-8 and max_vector_error <= 2e-8
                       and max_soc_error <= 2e-8 and max_alpha_error <= 2e-8
                       and all(item['soc_membership_agreement'] and item['floor_membership_agreement'] for item in per_bit))
        equivalence = {
            'record_type': 'rp2_final_solver_detection_equivalence', 'cell_id': CELL,
            'status': 'PASS' if eq_pass else 'FAIL', 'probe_count': int(probes.shape[0]),
            'probe_seed': 70, 'tolerance': TOL,
            'source_formula': 'gamma_j=m_j*1.T*(A_j z+r_j)-alpha_j*||A_j z+r_j||_2',
            'solver_formula': 's_soc=b_soc-A_soc z; s_soc[0]-||s_soc[1:]||_2',
            'floor_formula': 'm_j*1.T*(A_j z+r_j)-alpha_j*epsilon_j',
            'row_order': '240 SOC blocks, 240 floor rows; each SOC [scalar, alpha-vector]',
            'duplicate_checks': {'alpha_applied_once': max_alpha_error <= 2e-8,
                                 'payload_sign_applied_once': max_scalar_error <= 2e-8,
                                 'floor_sign_correct': max_floor_error <= 2e-8,
                                 'row_offsets_correct': all(item['soc_membership_agreement'] and item['floor_membership_agreement'] for item in per_bit)},
            'max_margin_abs_error': max_margin_error, 'max_floor_abs_error': max_floor_error,
            'max_scalar_abs_error': max_scalar_error, 'max_vector_norm_abs_error': max_vector_error,
            'max_alpha_abs_error': max_alpha_error, 'max_soc_residual_abs_error': max_soc_error,
            'per_bit': per_bit, 'input_sha256': input_hashes,
        }
        write_json(OUT / 'final_solver_equivalence.json', clean(equivalence))
        if not eq_pass:
            write_json(OUT / 'diagnostic_checkpoint.json', {'status': 'BLOCKED', 'reason': 'final solver-row equivalence failed', 'solver_executed': False})
            return

        # z=0 detection margins and all compressed SOC conditioning diagnostics.
        zero_margins = margin_matrix[:, 0]
        floor_zero = np.zeros(BIT_COUNT, dtype=np.float64)
        conditioning = []
        A_soc = final_A[:FLOOR_OFFSET, :]
        b_soc = final_b[:FLOOR_OFFSET]
        for bit in range(BIT_COUNT):
            dense = A_soc[bit * SOC_DIM:(bit + 1) * SOC_DIM, :].toarray()
            singular = np.linalg.svd(dense, compute_uv=False)
            values = np.abs(dense[np.nonzero(dense)])
            b_block = b_soc[bit * SOC_DIM:(bit + 1) * SOC_DIM]
            b_values = np.abs(b_block[np.nonzero(b_block)])
            spec = specs[bit]
            direct_zero = npy_memmap_slice(r_path, spec.start, spec.stop)
            floor_zero[bit] = spec.payload_sign * np.sum(direct_zero, dtype=np.float64) - spec.floor
            conditioning.append({
                'bit_id': bit, 'A_2_norm': float(singular[0]), 'A_sigma_min': float(singular[-1]),
                'A_condition_number': float(singular[0] / singular[-1]),
                'A_frobenius_norm': float(np.linalg.norm(dense, 'fro')),
                'A_nonzero_min_abs': float(values.min()), 'A_nonzero_max_abs': float(values.max()),
                'A_value_dynamic_range': float(values.max() / values.min()),
                'b_nonzero_min_abs': float(b_values.min()) if b_values.size else 0.0,
                'b_nonzero_max_abs': float(b_values.max()) if b_values.size else 0.0,
                'b_value_dynamic_range': float(b_values.max() / b_values.min()) if b_values.size else None,
                'z0_soc_scalar': float(solver_projection[bit * SOC_DIM, 0]),
                'z0_soc_vector_norm': float(np.linalg.norm(solver_projection[bit * SOC_DIM + 1:(bit + 1) * SOC_DIM, 0])),
                'z0_soc_margin': float(solver_projection[bit * SOC_DIM, 0] - np.linalg.norm(solver_projection[bit * SOC_DIM + 1:(bit + 1) * SOC_DIM, 0])),
            })
        worst = np.argsort(zero_margins)[:20]
        detection_diag = {
            'record_type': 'rp2_detection_feasibility_diagnostics', 'cell_id': CELL, 'status': 'PASS',
            'z0': {
                'feasible_bit_count': int(np.count_nonzero(zero_margins >= 0.0)),
                'violated_bit_count': int(np.count_nonzero(zero_margins < 0.0)),
                'minimum_margin': float(zero_margins.min()), 'median_margin': float(np.median(zero_margins)),
                'maximum_margin': float(zero_margins.max()),
                'worst_20_bits': [{'bit_id': int(i), 'margin': float(zero_margins[i]),
                                   'floor_margin': float(floor_zero[i])} for i in worst],
                'nondegeneracy_floor': {'minimum': float(floor_zero.min()), 'median': float(np.median(floor_zero)),
                                        'maximum': float(floor_zero.max()),
                                        'violated_count': int(np.count_nonzero(floor_zero < 0.0))},
            },
            'conditioning': conditioning,
            'conditioning_summary': {
                'max_A_condition_number': max(item['A_condition_number'] for item in conditioning),
                'min_A_sigma_min': min(item['A_sigma_min'] for item in conditioning),
                'max_A_2_norm': max(item['A_2_norm'] for item in conditioning),
                'max_A_value_dynamic_range': max(item['A_value_dynamic_range'] for item in conditioning),
                'max_b_value_dynamic_range': max(item['b_value_dynamic_range'] or 0.0 for item in conditioning),
            },
            'interpretation': 'z=0 margins and compressed block scaling are diagnostics only; no feasibility/effectiveness claim',
        }
        write_json(OUT / 'detection_feasibility_diagnostics.json', clean(detection_diag))

        # Phase-I uses the exact same RMS and dominant cones and the same
        # dictionary. Only detection top/floor slacks gain one common tau.
        import clarabel
        tau_rows = np.zeros(DETECTION_ROWS + 962, dtype=np.float64)
        tau_rows[np.arange(0, FLOOR_OFFSET, SOC_DIM)] = -1.0
        tau_rows[FLOOR_OFFSET:FLOOR_OFFSET + BIT_COUNT] = -1.0
        tau_col = sparse.csc_matrix(tau_rows[:, None])
        A_phase_base = sparse.hstack((final_A, tau_col), format='csc')
        tau_nonnegative = sparse.csc_matrix(([-1.0], ([0], [P_DIM])),
                                             shape=(1, P_DIM + 1))
        A_phase = sparse.vstack((A_phase_base, tau_nonnegative), format='csc')
        P_phase = sparse.csc_matrix((P_DIM + 1, P_DIM + 1), dtype=np.float64)
        q_phase = np.zeros(P_DIM + 1, dtype=np.float64)
        q_phase[-1] = 1.0
        b_phase = np.concatenate((final_b, np.zeros(1, dtype=np.float64)))
        cones_phase = [{'type': 'SecondOrderConeT', 'dimension': SOC_DIM, 'role': 'detection_phase1', 'bit_id': j} for j in range(BIT_COUNT)]
        cones_phase += [{'type': 'NonnegativeConeT', 'dimension': 1, 'role': 'floor_phase1', 'bit_id': j} for j in range(BIT_COUNT)]
        cones_phase += [{'type': 'SecondOrderConeT', 'dimension': 481, 'role': 'rms'},
                        {'type': 'SecondOrderConeT', 'dimension': 481, 'role': 'dominant'},
                        {'type': 'NonnegativeConeT', 'dimension': 1, 'role': 'tau'}]
        require(sum(c['dimension'] for c in cones_phase) == b_phase.size + 1 - 1, 'Phase-I cone dimensions')
        native = [getattr(clarabel, c['type'])(c['dimension']) for c in cones_phase]
        settings = clarabel.DefaultSettings()
        for name, value in {'max_iter': 1000, 'tol_gap_abs': 1e-8, 'tol_gap_rel': 1e-8,
                             'tol_feas': 1e-8, 'tol_infeas_abs': 1e-8, 'tol_infeas_rel': 1e-8,
                             'tol_ktratio': 1e-6, 'max_threads': 1, 'verbose': False,
                             'direct_kkt_solver': True, 'direct_solve_method': 'qdldl',
                             'iterative_refinement_enable': False}.items():
            setattr(settings, name, value)
        phase_start = time.monotonic()
        solver = clarabel.DefaultSolver(P_phase, q_phase, A_phase, b_phase, native, settings)
        solution = solver.solve()
        info = solver.get_info()
        x = np.asarray(solution.x, dtype=np.float64)
        dual = np.asarray(solution.z, dtype=np.float64)
        slack = np.asarray(solution.s, dtype=np.float64)
        primal_residual = float(np.linalg.norm(A_phase @ x + slack - b_phase) / max(1.0, np.linalg.norm(b_phase) + np.linalg.norm(x) + np.linalg.norm(slack)))
        dual_residual = float(np.linalg.norm(P_phase @ x + A_phase.T @ dual + q_phase) / max(1.0, np.linalg.norm(x) + np.linalg.norm(dual)))
        phase_cones = cone_residual(slack, cones_phase)
        phase_dual_cones = cone_residual(dual, cones_phase)
        tau_star = float(x[-1]) if x.shape == (481,) else None
        phase_status = str(solution.status)
        phase_report = {
            'record_type': 'rp2_detection_phase1_diagnostic', 'cell_id': CELL,
            'status': phase_status, 'tau_star': tau_star,
            'objective': float(solution.obj_val) if math.isfinite(float(solution.obj_val)) else None,
            'iterations': int(solution.iterations), 'solve_time': float(solution.solve_time),
            'wall_seconds': time.monotonic() - phase_start,
            'primal_residual': primal_residual, 'dual_residual': dual_residual,
            'solver_gap_abs': float(info.gap_abs), 'solver_gap_rel': float(info.gap_rel),
            'primal_cone': phase_cones, 'dual_cone': phase_dual_cones,
            'z_diagnostic_solution': x[:-1].tolist() if x.shape == (481,) else None,
            'tau_variable': 'last variable; tau >= 0',
            'temporary_relaxation': 'detection SOC top and floor rows each receive +tau; RMS/dominant unchanged',
            'solver_calls': 1, 'fallback': False, 'test_access': False,
        }
        if phase_status == 'Solved' and tau_star is not None and max(primal_residual, dual_residual, phase_cones['max_relative_violation'], phase_dual_cones['max_relative_violation']) <= TOL and (float(info.gap_abs) <= TOL or float(info.gap_rel) <= TOL):
            phase_report['diagnostic_conclusion'] = 'CANONICAL_FEASIBILITY_NUMERICALLY_SUPPORTED' if tau_star <= TOL else 'DETECTION_CONSTRAINT_CONFLICT_SUPPORTED'
        else:
            phase_report['diagnostic_conclusion'] = 'PHASE1_DIAGNOSTIC_INCONCLUSIVE'
        np.savez(OUT / 'phase1_returned_vectors.npz', x=x, dual=dual, slack=slack)
        write_json(OUT / 'phase1_diagnostic.json', clean(phase_report))
        write_json(OUT / 'diagnostic_checkpoint.json', {
            'status': 'COMPLETE', 'cell_id': CELL, 'equivalence': 'PASS',
            'phase1_conclusion': phase_report['diagnostic_conclusion'],
            'solver_calls': 1, 'candidate_generated': False, 'test_access': False,
            'final_lstm_evaluation': False, 'full_rp2_da': False,
            'input_sha256': input_hashes, 'elapsed_seconds': time.monotonic() - started,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        })
    except BaseException as exc:
        write_json(OUT / 'diagnostic_checkpoint.json', {'status': 'FAILED', 'stage': 'diagnosis',
                   'error_type': type(exc).__name__, 'error': str(exc), 'solver_calls': 0,
                   'candidate_generated': False, 'test_access': False})
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
