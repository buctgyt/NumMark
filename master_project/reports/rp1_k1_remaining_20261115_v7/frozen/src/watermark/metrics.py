"""Scientific-integrity metrics for original versus watermarked SST."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import netCDF4
import numpy as np


def _summary(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return {
        "mean": float(finite.mean()),
        "mean_abs": float(np.abs(finite).mean()),
        "rmse": float(np.sqrt(np.square(finite).mean())),
        "max_abs": float(np.abs(finite).max()),
    }


def _lag1(values: np.ndarray) -> np.ndarray:
    left = values[:-1]
    right = values[1:]
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    denom = np.sqrt(np.sum(left * left, axis=0) * np.sum(right * right, axis=0))
    return np.divide(np.sum(left * right, axis=0), denom, out=np.full(denom.shape, np.nan), where=denom > 0)


def evaluate_integrity(
    original_path: str | Path,
    watermarked_path: str | Path,
    ocean_idx: np.ndarray,
    sst_name: str = "sst",
    spatial_chunk: int = 512,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="oisst_metrics_") as temporary, \
            netCDF4.Dataset(original_path) as original, netCDF4.Dataset(watermarked_path) as watermarked:
        src = original.variables[sst_name]
        dst = watermarked.variables[sst_name]
        n_time = src.shape[0]
        n_space = src.shape[1] * src.shape[2]
        times = netCDF4.num2date(
            original.variables["time"][:], original.variables["time"].units,
            only_use_cftime_datetimes=False, only_use_python_datetimes=True,
        )
        months = np.asarray([item.month for item in times])
        seasons = np.asarray([(month % 12) // 3 for month in months])

        sum_sq = 0.0
        sum_abs = 0.0
        count = 0
        max_abs = 0.0
        hist_edges = np.linspace(0.0, 0.0100001, 200_002)
        histogram = np.zeros(len(hist_edges) - 1, dtype=np.int64)
        weekly_means = np.empty(n_time, dtype=np.float64)
        pair_mean_errors: list[float] = []
        sum_delta = np.zeros(len(ocean_idx), dtype=np.float64)
        sum_orig = np.zeros(len(ocean_idx), dtype=np.float64)
        sum_wm = np.zeros(len(ocean_idx), dtype=np.float64)
        sumsq_orig = np.zeros(len(ocean_idx), dtype=np.float64)
        sumsq_wm = np.zeros(len(ocean_idx), dtype=np.float64)
        month_delta = np.zeros((12, len(ocean_idx)), dtype=np.float64)
        month_count = np.zeros(12, dtype=np.int64)
        season_delta = np.zeros((4, len(ocean_idx)), dtype=np.float64)
        season_count = np.zeros(4, dtype=np.int64)
        original_cache = np.memmap(
            Path(temporary) / "original_ocean.f32", mode="w+", dtype="f4",
            shape=(n_time, len(ocean_idx)),
        )
        watermarked_cache = np.memmap(
            Path(temporary) / "watermarked_ocean.f32", mode="w+", dtype="f4",
            shape=(n_time, len(ocean_idx)),
        )

        for start in range(0, n_time, 16):
            stop = min(start + 16, n_time)
            a = np.asarray(src[start:stop], dtype=np.float64).reshape(stop - start, n_space)[:, ocean_idx]
            b = np.asarray(dst[start:stop], dtype=np.float64).reshape(stop - start, n_space)[:, ocean_idx]
            delta = b - a
            original_cache[start:stop] = a.astype(np.float32)
            watermarked_cache[start:stop] = b.astype(np.float32)
            absolute = np.abs(delta)
            sum_sq += float(np.square(delta).sum())
            sum_abs += float(absolute.sum())
            count += delta.size
            max_abs = max(max_abs, float(absolute.max()))
            histogram += np.histogram(absolute, bins=hist_edges)[0]
            weekly_means[start:stop] = delta.mean(axis=1)
            sum_delta += delta.sum(axis=0)
            sum_orig += a.sum(axis=0)
            sum_wm += b.sum(axis=0)
            sumsq_orig += np.square(a).sum(axis=0)
            sumsq_wm += np.square(b).sum(axis=0)
            for local, global_t in enumerate(range(start, stop)):
                month = months[global_t] - 1
                season = seasons[global_t]
                month_delta[month] += delta[local]
                month_count[month] += 1
                season_delta[season] += delta[local]
                season_count[season] += 1
        for t in range(0, n_time - 1, 2):
            pair_mean_errors.append(float(abs(weekly_means[t] + weekly_means[t + 1])))

        cumulative = np.cumsum(histogram)
        q_index = int(np.searchsorted(cumulative, int(np.ceil(0.99 * count))))
        p99 = float(hist_edges[min(q_index + 1, len(hist_edges) - 1)])
        temporal_mean_diff = sum_delta / n_time
        mean_orig = sum_orig / n_time
        mean_wm = sum_wm / n_time
        variance_orig = (sumsq_orig - n_time * np.square(mean_orig)) / (n_time - 1)
        variance_wm = (sumsq_wm - n_time * np.square(mean_wm)) / (n_time - 1)
        std_diff = np.sqrt(np.maximum(variance_wm, 0)) - np.sqrt(np.maximum(variance_orig, 0))
        variance_diff = variance_wm - variance_orig
        monthly_diff = month_delta / month_count[:, None]
        seasonal_diff = season_delta / season_count[:, None]

        lag_changes: list[np.ndarray] = []
        psd_orig = np.zeros(n_time // 2 + 1, dtype=np.float64)
        psd_wm = np.zeros_like(psd_orig)
        psd_delta = np.zeros_like(psd_orig)
        psd_count = 0
        for start in range(0, len(ocean_idx), spatial_chunk):
            stop = min(start + spatial_chunk, len(ocean_idx))
            a = np.asarray(original_cache[:, start:stop], dtype=np.float64)
            b = np.asarray(watermarked_cache[:, start:stop], dtype=np.float64)
            lag_changes.append(_lag1(b) - _lag1(a))
            a_anom = a - a.mean(axis=0)
            b_anom = b - b.mean(axis=0)
            d_anom = (b - a) - (b - a).mean(axis=0)
            psd_orig += np.square(np.abs(np.fft.rfft(a_anom, axis=0))).sum(axis=1)
            psd_wm += np.square(np.abs(np.fft.rfft(b_anom, axis=0))).sum(axis=1)
            psd_delta += np.square(np.abs(np.fft.rfft(d_anom, axis=0))).sum(axis=1)
            psd_count += a.shape[1]
        lag_change = np.concatenate(lag_changes)
        psd_orig /= psd_count
        psd_wm /= psd_count
        psd_delta /= psd_count
        frequencies = np.fft.rfftfreq(n_time, d=1.0)
        nyquist = len(frequencies) - 1
        neighbor_slice = slice(max(1, nyquist - 5), nyquist)
        nyquist_relative_change = float((psd_wm[nyquist] - psd_orig[nyquist]) / psd_orig[nyquist])
        delta_peak_ratio = float(psd_delta[nyquist] / np.median(psd_delta[neighbor_slice]))

    return {
        "perturbation": {
            "rmse": float(np.sqrt(sum_sq / count)),
            "mae": float(sum_abs / count),
            "max_abs": max_abs,
            "p99_abs": p99,
            "sample_count": count,
        },
        "weekly_global_ocean_mean_difference": _summary(weekly_means),
        "pairwise_mean_preservation_error": {
            "max_abs": float(np.max(pair_mean_errors)),
            "rmse": float(np.sqrt(np.mean(np.square(pair_mean_errors)))),
        },
        "grid_point_temporal_mean_difference": _summary(temporal_mean_diff),
        "temporal_variance_difference": _summary(variance_diff),
        "temporal_std_difference": _summary(std_diff),
        "monthly_climatology_difference": _summary(monthly_diff),
        "seasonal_climatology_difference": _summary(seasonal_diff),
        "lag1_autocorrelation_change": _summary(lag_change),
        "temporal_power_spectrum": {
            "frequency_units": "cycles_per_week",
            "nyquist_frequency": float(frequencies[nyquist]),
            "nyquist_watermarked_relative_change": nyquist_relative_change,
            "perturbation_nyquist_to_five_neighbor_median_ratio": delta_peak_ratio,
            "obvious_two_week_artifact": bool(abs(nyquist_relative_change) > 0.01 or delta_peak_ratio > 3.0),
            "frequencies": frequencies.tolist(),
            "original_mean_psd": psd_orig.tolist(),
            "watermarked_mean_psd": psd_wm.tolist(),
            "perturbation_mean_psd": psd_delta.tolist(),
        },
    }
