"""Frozen v1.45 paired inference; no metric or model changes."""
from __future__ import annotations

import numpy as np
from scipy.stats import t

METRICS = ('rmse', 'mae', 'mean_relative_error')


def draws():
    seed_positions = np.random.Generator(np.random.PCG64(20260929)).integers(0, 5, (10000, 5))
    starts = np.random.Generator(np.random.PCG64(20260930)).integers(0, 54, (10000, 15))
    weeks = (starts[:, :, None] + np.arange(4)).reshape(10000, 60)[:, :57]
    return seed_positions, starts, weeks


def interval(values):
    return np.quantile(values, [.025, .975], method='linear').tolist()


def temporal_values(metric, weeks):
    """Reaggregate weekly sufficient statistics, including SSE before sqrt."""
    stats = metric['weekly_sufficient_statistics']
    p = metric['shape']['ocean_points']
    return {
        'rmse': np.sqrt(np.asarray(stats['sse'])[weeks].mean(axis=1) / p),
        'mae': np.asarray(stats['sae'])[weeks].mean(axis=1) / p,
        'mean_relative_error': np.asarray(stats['relative_error'])[weeks].mean(axis=1),
    }


def paired(original, watermarked, seed_positions, weeks):
    if len(original) != 5 or len(watermarked) != 5:
        raise ValueError('INCOMPLETE_PANEL: fixed five pairs required')
    temporal_o = [temporal_values(row, weeks) for row in original]
    temporal_w = [temporal_values(row, weeks) for row in watermarked]
    result = {}
    for name in METRICS:
        o = np.asarray([row[name] for row in original])
        w = np.asarray([row[name] for row in watermarked])
        delta = w - o
        if not np.isfinite(delta).all():
            raise ValueError('NONFINITE_PAIRED_METRIC')
        mean = float(delta.mean())
        sd = float(delta.std(ddof=1))
        half_width = float(t.ppf(.975, 4) * sd / np.sqrt(5))
        tau = 1e-12 * max(1., abs(float(o.mean())))
        original_sd = float(o.std(ddof=1))
        per_seed_temporal = np.asarray([tw[name] - to[name] for to, tw in zip(temporal_o, temporal_w)])
        result[name] = {
            'scheduled_pairs': 5, 'complete_pairs': 5, 'status': 'COMPLETE_PANEL',
            'seeds': [0, 1, 2, 3, 4], 'original': o.tolist(), 'watermarked': w.tolist(),
            'delta_watermarked_minus_original': delta.tolist(),
            'original_mean': float(o.mean()), 'watermarked_mean': float(w.mean()),
            'original_sd': original_sd, 'watermarked_sd': float(w.std(ddof=1)),
            'mean_delta': mean, 'sd_delta': sd,
            'paired_seed_t_ci95': [mean - half_width, mean + half_width],
            'seed_bootstrap_percentile_ci95': interval(delta[seed_positions].mean(axis=1)),
            'temporal_moving_block_ci95_per_seed': [interval(d) for d in per_seed_temporal],
            'temporal_moving_block_ci95_fixed_five_seed_mean': interval(per_seed_temporal.mean(axis=0)),
            'absolute_mean_delta': abs(mean), 'mean_absolute_delta': float(np.abs(delta).mean()),
            'rms_delta': float(np.sqrt(np.square(delta).mean())),
            'relative_shift': mean / float(o.mean()) if abs(o.mean()) > tau else None,
            'paired_cohen_dz': mean / sd if sd > tau else None,
            'R_task': abs(mean) / original_sd if original_sd > tau else None,
            'na_reasons': {k: 'DENOMINATOR_NEAR_ZERO' for k, condition in {
                'relative_shift': abs(o.mean()) <= tau, 'paired_cohen_dz': sd <= tau,
                'R_task': original_sd <= tau}.items() if condition},
        }
    return result
