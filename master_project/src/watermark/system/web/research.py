"""Repeat/perturbation protocol. Randomness here never changes the task split."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numpy as np

from .service import InputError

PROTOCOL = 'fixed-clean-model-paired-perturbations-v1'
MAX_TRIALS = 60
MAX_EVALUATIONS = 300
MAX_CONDITIONS = 9  # clean + at most eight perturbations


def validate(spec, integer, variants):
    if not isinstance(spec, dict) or set(spec) != {'repeats', 'seed', 'noise', 'rounding'}:
        raise InputError('重复实验需包含 repeats、seed、noise、rounding')
    repeats, seed = spec['repeats'], spec['seed']
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise InputError('独立实验次数需为 1–20 的整数')
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise InputError('扰动种子需为 0–4294967295 的整数')
    conditions = [{'id': 'clean', 'kind': 'clean', 'value': 0, 'name': '无扰动'}]
    for kind in ('noise', 'rounding'):
        values = spec[kind]
        if not isinstance(values, list) or len(values) > 4:
            raise InputError('每种扰动最多设置 4 个强度')
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 1e-6 <= v <= 1e6 for v in values):
            raise InputError('扰动强度需为 0.000001–1000000 的有限数值')
        if len(set(values)) != len(values):
            raise InputError('同种扰动的强度不能重复')
        if kind == 'rounding' and integer and any(v != int(v) for v in values):
            raise InputError('保持整数时，舍入步长需为整数')
        for i, value in enumerate(values):
            conditions.append({'id': f'{kind}-{i+1}', 'kind': kind, 'value': float(value),
                               'name': f'高斯噪声 σ={value:g}' if kind == 'noise' else f'舍入步长 {value:g}'})
    if variants * repeats > MAX_TRIALS or variants * repeats * len(conditions) > MAX_EVALUATIONS:
        raise InputError(f'每批最多 {MAX_TRIALS} 次嵌入、{MAX_EVALUATIONS} 次联合评价，请减少参数、重复次数或扰动强度')
    return {**spec, 'conditions': conditions, 'trial_count': variants * repeats,
            'evaluation_count': variants * repeats * len(conditions),
            'key_policy': 'independent_saved_random_key_per_parameter_and_repeat',
            'noise_policy': 'PCG64 shared standard normal vector per repeat; same vector across methods, strengths and noise levels',
            'numeric_policy': 'integer: round noise before addition; rounding: ties-to-even; then clip to configured bounds',
            'scope': 'watermark column only; fixed row alignment and unchanged targets; inference on saved clean-trained model',
            'uncertainty_scope': 'watermark keys and noise realizations conditional on this dataset, model and split; sample SD, not CI'}


def noise_seed(seed, repeat):
    return int.from_bytes(hashlib.sha256(f'DataMark/noise/v1/{seed}/{repeat}'.encode()).digest()[:8], 'big')


def perturb(values, condition, seed, integer, bounds):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    result = values.copy()
    if condition['kind'] == 'noise':
        # Generate over ALL rows: missing values and method-specific eligible rows
        # must never change alignment of the common random vector.
        noise = np.random.Generator(np.random.PCG64(seed)).standard_normal(len(values)) * condition['value']
        if integer:
            noise = np.rint(noise)
        result[valid] += noise[valid]
    elif condition['kind'] == 'rounding':
        result[valid] = np.rint(values[valid] / condition['value']) * condition['value']
    else:
        raise InputError('未知扰动类型')
    lo, hi = bounds or [None, None]
    if integer:
        lo, hi = math.ceil(lo) if lo is not None else None, math.floor(hi) if hi is not None else None
    before = result.copy()
    if lo is not None: result[valid] = np.maximum(result[valid], lo)
    if hi is not None: result[valid] = np.minimum(result[valid], hi)
    if not np.isfinite(result[valid]).all() or (valid.any() and np.max(np.abs(result[valid])) > 1e12):
        raise InputError('扰动结果超出有限数值或 1e12 范围，请调整强度或边界')
    return result, {'clipped_rows': int(np.count_nonzero(result[valid] != before[valid])),
                    'realized_rmse': rmse(result, values), 'finite_rows': int(valid.sum())}


def rmse(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[valid] - b[valid])**2))) if valid.any() else None


class ColumnOverlay:
    """Supply a changed column to frozen task adapters without copying the matrix.

    These adapters only read data[:, target] and data[test_block][:, features].
    The original memmap is never writable through this view.
    """
    def __init__(self, data, column, values):
        self.data, self.column, self.values = data, column, values
        self.shape = data.shape

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, col = index
            if isinstance(col, (int, np.integer)):
                return self.values[rows] if col == self.column else self.data[rows, col]
            return self[rows][:, col]
        result = np.array(self.data[index], copy=True)
        result[..., self.column] = self.values[index]
        return result


def targets_hash(path):
    h = hashlib.sha256()
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            h.update(json.dumps([row['row_index'], row['target']], ensure_ascii=False).encode() + b'\n')
    return h.hexdigest()


def difference(a, b, metrics):
    return {m: a.get(m) - b.get(m) if a.get(m) is not None and b.get(m) is not None else None for m in metrics}


def statistics(values, expected):
    values = [float(v) for v in values if v is not None and math.isfinite(v)]
    return {'n': len(values), 'expected': expected,
            'mean': float(np.mean(values)) if values else None,
            'sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}


def aggregate(batch):
    groups = []
    metrics = [m['id'] for m in batch['metric_schema']]
    for parameter in batch['parameters']:
        rows = [r for r in batch['variants'] if r['parameter_index'] == parameter['parameter_index']]
        for condition in batch['research']['conditions']:
            items = [next((c for c in r.get('conditions', []) if c['condition_id'] == condition['id']), {}) for r in rows]
            good = [c for c in items if c.get('status') == 'completed']
            expected = batch['research']['repeats']
            stats = {'payload_ber': statistics([c['detection']['payload_ber'] for c in good], expected)}
            for name in ('incremental_rmse', 'total_rmse'):
                stats[name] = statistics([c[name] for c in good], expected)
            for side in ('original', 'watermarked', 'delta', 'attack_delta', 'total_delta'):
                for metric in metrics:
                    stats[f'{side}_{metric}'] = statistics([c['task'][side].get(metric) for c in good], expected)
            groups.append({**parameter, 'condition': condition, 'completed': len(good), 'expected': expected,
                           'failed': sum(c.get('status') in ('failed', 'interrupted', 'skipped') for c in items),
                           'ber_zero_count': sum(c['detection']['payload_ber'] == 0 for c in good),
                           'full_message_count': sum(c['detection']['payload_ber'] == 0 and c['detection']['crc_pass'] and c['detection']['header_valid'] for c in good),
                           'statistics': stats})
    return groups
