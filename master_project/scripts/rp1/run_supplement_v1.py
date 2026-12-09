#!/usr/bin/env python3
"""Run the registered RP1 four-method supplementary evaluation.

The runner is deliberately read-only with respect to source data and never
opens the OISST Test archive.  It evaluates one unique method/key artifact
pair at a time and writes only a new RP1 result namespace.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "downstream" / "sdeim_python" / "src"))

from sdeim.data import matlab_vectorize  # noqa: E402
from sdeim.lstm import KernelLSTM, Normalization, denormalize, normalize, predict_with_burn_in  # noqa: E402
from sdeim.metrics import reconstruction_metrics  # noqa: E402
from sdeim.reconstruct import sdeim  # noqa: E402
from fixed_sdeim import FixedSDEIM  # noqa: E402


METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
PACKED_SCALE = 0.01
START = 1618
STOP = 1670
N_WEEKS = STOP - START


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def bootstrap_ci(values: np.ndarray, seed: int = 1729, n_boot: int = 2000) -> list[float | None]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [None, None]
    if x.size == 1:
        return [None, None]
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[sample].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize_values(values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    finite = x[np.isfinite(x)]
    return {
        "mean": float(np.mean(finite)) if finite.size else None,
        "median": float(np.median(finite)) if finite.size else None,
        "ci95_bootstrap": bootstrap_ci(finite),
        "per_artifact": [float(v) if np.isfinite(v) else None for v in x],
    }


def nanmean_weighted(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    w = np.broadcast_to(weights, values.shape)
    numerator = np.where(ok, values * w, 0.0).sum(axis=tuple(range(1, values.ndim)))
    denominator = np.where(ok, w, 0.0).sum(axis=tuple(range(1, values.ndim)))
    return numerator / np.maximum(denominator, np.finfo(float).eps)


def decode_artifact(path: Path, scale: float, offset: float) -> np.ndarray:
    """Return decoded SST in (time, lat-half, lon) degrees C."""
    if path.suffix == ".npz":
        with np.load(path) as z:
            raw = np.asarray(z["sst"])
        # The RP1 artifact contract is the nominal published packed mapping
        # used by the embedding wrappers: int16 * 0.01 degC.  The source
        # NetCDF scale attribute is checked separately; using the nominal
        # mapping prevents float32 scale promotion from looking like watermark
        # error in the fixed downstream comparison.
        decoded = raw.astype(np.float64) * PACKED_SCALE + offset
        decoded[raw == 32767] = np.nan
        return decoded
    with netCDF4.Dataset(path) as ds:
        v = ds.variables["sst"]
        arr = np.ma.asarray(v[:])
        return np.asarray(np.ma.filled(arr, np.nan), dtype=np.float64)


def load_original(source: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[date], float, float]:
    with netCDF4.Dataset(source) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_var = ds.variables["time"]
        dates = netCDF4.num2date(time_var[:], time_var.units,
                                 calendar=getattr(time_var, "calendar", "standard"),
                                 only_use_cftime_datetimes=False)
        v = ds.variables["sst"]
        scale = float(getattr(v, "scale_factor", 1.0))
        offset = float(getattr(v, "add_offset", 0.0))
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[:])
        sst = raw.astype(np.float64) * PACKED_SCALE + offset
        sst[raw == int(getattr(v, "missing_value", 32767))] = np.nan
    # cftime and datetime both expose year/month/day; using date keeps output
    # serialisable and ISO-week calculation unambiguous.
    dates_out = [date(int(x.year), int(x.month), int(x.day)) for x in dates]
    return sst, lat, lon, dates_out, scale, offset


def group_artifacts(index_path: Path) -> dict[str, dict[str, dict[str, Path]]]:
    data = json.loads(index_path.read_text())
    grouped: dict[str, dict[str, dict[str, Path]]] = {m: {} for m in METHODS}
    for cell in data["cells"]:
        method = cell["method"]
        if method not in grouped:
            continue
        # ST-Mark's twenty logical key rows point to one native artifact pair.
        key = "native_reference" if method == "ST-Mark" else str(cell["key_id"])
        host = str(cell["host_block"])
        path = ROOT / cell["artifact"]
        grouped[method].setdefault(key, {})[host] = path
    for method, keys in grouped.items():
        bad = [k for k, halves in keys.items() if not {
            "S01_north_latitude_half", "S02_south_latitude_half"
        }.issubset(halves)]
        if bad:
            raise RuntimeError(f"incomplete artifact pairs for {method}: {bad}")
    return grouped


def combine_halves(halves: dict[str, Path], scale: float, offset: float) -> np.ndarray:
    north = decode_artifact(halves["S01_north_latitude_half"], scale, offset)
    south = decode_artifact(halves["S02_south_latitude_half"], scale, offset)
    if north.shape != south.shape or north.shape[1:] != (90, 360):
        raise ValueError(f"unexpected half shapes {north.shape} and {south.shape}")
    return np.concatenate([north, south], axis=1)


def iso_weeks(dates: list[date]) -> np.ndarray:
    return np.asarray([x.isocalendar().week for x in dates], dtype=int)


def regional_mean(fields: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                  lat_bounds: tuple[float, float], lon_bounds: tuple[float, float]) -> np.ndarray:
    li = (lat >= lat_bounds[0]) & (lat <= lat_bounds[1])
    oi = (lon >= lon_bounds[0]) & (lon <= lon_bounds[1])
    weights = np.cos(np.deg2rad(lat[li]))[:, None]
    sub = fields[:, li][:, :, oi]
    ok = np.isfinite(sub)
    ww = np.broadcast_to(weights[None, :, :], sub.shape)
    return np.where(ok, sub * ww, 0.0).sum(axis=(1, 2)) / np.maximum(
        np.where(ok, ww, 0.0).sum(axis=(1, 2)), np.finfo(float).eps
    )


def weekly_climatology(series: np.ndarray, weeks: np.ndarray, dates: list[date],
                       years: tuple[int, int] = (1991, 2020)) -> dict[int, float]:
    values: dict[int, list[float]] = {w: [] for w in range(1, 54)}
    for value, week, day in zip(series, weeks, dates):
        if years[0] <= day.year <= years[1] and np.isfinite(value):
            values[int(week)].append(float(value))
    return {w: float(np.mean(v)) for w, v in values.items() if v}


def anomalies(series: np.ndarray, weeks: np.ndarray, climatology: dict[int, float]) -> np.ndarray:
    return np.asarray([x - climatology[int(w)] for x, w in zip(series, weeks)], dtype=float)


def rolling4(x: np.ndarray) -> np.ndarray:
    out = np.full(x.shape, np.nan, dtype=float)
    for i in range(3, len(x)):
        window = x[i - 3:i + 1]
        if np.all(np.isfinite(window)):
            out[i] = float(np.mean(window))
    return out


def seasonal_percentile(values: np.ndarray, weeks: np.ndarray, dates: list[date], q: float) -> dict[int, float]:
    bins: dict[int, list[float]] = {w: [] for w in range(1, 54)}
    for x, w, d in zip(values, weeks, dates):
        if 1991 <= d.year <= 2020 and np.isfinite(x):
            bins[int(w)].append(float(x))
    return {w: float(np.quantile(v, q)) for w, v in bins.items() if v}


def _run_lengths(values: np.ndarray) -> list[int]:
    runs: list[int] = []
    i = 0
    while i < len(values):
        if not values[i]:
            i += 1
            continue
        j = i
        while j < len(values) and values[j]:
            j += 1
        runs.append(j - i)
        i = j
    return runs


def bool_metrics(original: np.ndarray, candidate: np.ndarray) -> dict[str, float | int | None | list[int]]:
    ok = np.isfinite(original) & np.isfinite(candidate)
    if not np.any(ok):
        return {"disagreement": None, "jaccard": None, "f1": None,
                "positive_weeks_original": 0, "positive_weeks_candidate": 0,
                "episode_count_original": 0, "episode_count_candidate": 0,
                "episode_durations_original": [], "episode_durations_candidate": [],
                "valid_weeks": 0}
    a = original[ok].astype(bool)
    b = candidate[ok].astype(bool)
    inter = int(np.sum(a & b)); union = int(np.sum(a | b))
    tp = inter
    f1 = (2.0 * tp / (int(a.sum()) + int(b.sum()))) if (a.sum() + b.sum()) else None
    ra, rb = _run_lengths(a), _run_lengths(b)
    return {
        "disagreement": float(np.mean(a != b)),
        "jaccard": float(inter / union) if union else None,
        "f1": float(f1) if f1 is not None else None,
        "positive_weeks_original": int(a.sum()), "positive_weeks_candidate": int(b.sum()),
        "episode_count_original": len(ra), "episode_count_candidate": len(rb),
        "episode_durations_original": ra, "episode_durations_candidate": rb,
        "valid_weeks": int(np.sum(ok))
    }


def field_metrics(original: np.ndarray, candidate: np.ndarray, lat: np.ndarray,
                  ocean_mask: np.ndarray) -> dict[str, Any]:
    weights = np.cos(np.deg2rad(lat))[None, :, None]
    valid = np.isfinite(original) & np.isfinite(candidate) & ocean_mask[None, :, :]
    err = candidate - original
    w = np.broadcast_to(weights, original.shape)
    denom = np.where(valid, w, 0.0).sum(axis=(1, 2))
    rmse_week = np.sqrt(np.where(valid, err * err * w, 0.0).sum(axis=(1, 2)) / np.maximum(denom, 1e-12))
    bias_week = np.where(valid, err * w, 0.0).sum(axis=(1, 2)) / np.maximum(denom, 1e-12)
    abs_values = np.abs(err[valid])
    # Use adjacent-cell differences and exclude every pair touching land.
    lat_pair = valid[:, 1:, :] & valid[:, :-1, :]
    lon_pair = valid[:, :, 1:] & valid[:, :, :-1]
    dlat = (candidate[:, 1:, :] - candidate[:, :-1, :]) - (original[:, 1:, :] - original[:, :-1, :])
    dlon = (candidate[:, :, 1:] - candidate[:, :, :-1]) - (original[:, :, 1:] - original[:, :, :-1])
    grad_values = np.concatenate([dlat[lat_pair], dlon[lon_pair]])
    grad_err = float(np.sqrt(np.mean(grad_values * grad_values))) if grad_values.size else float("nan")
    return {
        "area_weighted_spatial_rmse": float(np.mean(rmse_week)),
        "area_weighted_spatial_rmse_weekly": rmse_week.tolist(),
        "area_weighted_bias": float(np.mean(bias_week)),
        "area_weighted_bias_weekly": bias_week.tolist(),
        "absolute_error_p95": float(np.quantile(abs_values, 0.95)) if abs_values.size else None,
        "absolute_error_max": float(np.max(abs_values)) if abs_values.size else None,
        "nonzero_error_fraction": float(np.mean(np.abs(err[valid]) > 1e-12)) if np.any(valid) else None,
        "spatial_gradient_rmse": float(grad_err),
    }


def index_metrics(orig_series: np.ndarray, cand_series: np.ndarray,
                  orig_anom: np.ndarray, cand_anom: np.ndarray,
                  weeks_block: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(orig_anom) & np.isfinite(cand_anom)
    diff = cand_anom - orig_anom
    warm_o = orig_anom > 0.5; warm_c = cand_anom > 0.5
    cold_o = orig_anom < -0.5; cold_c = cand_anom < -0.5
    states_o = np.where(warm_o, 1, np.where(cold_o, -1, 0))
    states_c = np.where(warm_c, 1, np.where(cold_c, -1, 0))
    corr = float(np.corrcoef(orig_anom[ok], cand_anom[ok])[0, 1]) if np.sum(ok) > 1 else None
    return {
        "regional_anomaly_mae": float(np.mean(np.abs(diff[ok]))) if np.any(ok) else None,
        "regional_anomaly_bias": float(np.mean(diff[ok])) if np.any(ok) else None,
        "regional_anomaly_correlation": corr,
        "warm_neutral_cold_state_disagreement": float(np.mean(states_o[ok] != states_c[ok])) if np.any(ok) else None,
        "original_regional_series": orig_series.tolist(), "candidate_regional_series": cand_series.tolist(),
        "original_anomaly": orig_anom.tolist(), "candidate_anomaly": cand_anom.tolist(),
        "confirmation_iso_week": weeks_block.tolist(),
    }


def seasonal_metrics(orig_anom_block: np.ndarray, cand_anom_block: np.ndarray,
                      dates_block: list[date]) -> dict[str, Any]:
    """Compare means of complete calendar seasons on the weekly Sunday grid.

    DJF is labelled by the year of January/February. A season is usable only
    when every expected Sunday is present with finite paired observations.
    The overall MAE gives each complete season (not each season type or week)
    equal weight and measures absolute differences between seasonal means.
    """
    original = np.asarray(orig_anom_block, dtype=float)
    candidate = np.asarray(cand_anom_block, dtype=float)
    if original.ndim != 1 or candidate.ndim != 1:
        raise ValueError("Seasonal anomalies must be one-dimensional")
    if len(original) != len(candidate) or len(original) != len(dates_block):
        raise ValueError("Seasonal dates and paired anomalies must have equal lengths")
    if any(d.weekday() != 6 for d in dates_block):
        raise ValueError("Weekly OI.v2 seasonal dates must fall on Sundays")
    if any(a >= b for a, b in zip(dates_block, dates_block[1:])):
        raise ValueError("Seasonal dates must be unique and strictly increasing")

    groups = {"DJF": {12, 1, 2}, "MAM": {3, 4, 5}, "JJA": {6, 7, 8}, "SON": {9, 10, 11}}
    by_season: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    for name, months in groups.items():
        season_years = [d.year + (name == "DJF" and d.month == 12) for d in dates_block]
        years = sorted({sy for d, sy in zip(dates_block, season_years) if d.month in months})
        records = []
        for sy in years:
            if name == "DJF":
                start, stop = date(sy - 1, 12, 1), date(sy, 3, 1)
            else:
                first_month = min(months)
                start, stop = date(sy, first_month, 1), date(sy, first_month + 3, 1)
            expected = []
            d = start + timedelta(days=(6 - start.weekday()) % 7)
            while d < stop:
                expected.append(d)
                d += timedelta(days=7)
            idx = np.asarray([start <= d < stop for d in dates_block], dtype=bool)
            observed = [d for d, selected in zip(dates_block, idx) if selected]
            if observed != expected:
                omitted.append({"season": name, "season_year": sy,
                                "reason": "missing_expected_weeks",
                                "expected_weeks": len(expected), "observed_weeks": len(observed),
                                "missing_dates": [d.isoformat() for d in expected if d not in observed]})
                continue
            oo, cc = original[idx], candidate[idx]
            if not (np.all(np.isfinite(oo)) and np.all(np.isfinite(cc))):
                omitted.append({"season": name, "season_year": sy,
                                "reason": "nonfinite_paired_observations"})
                continue
            original_mean, candidate_mean = float(np.mean(oo)), float(np.mean(cc))
            records.append({"season_year": sy, "original_mean": original_mean,
                            "candidate_mean": candidate_mean,
                            "mae": abs(candidate_mean - original_mean),
                            "bias": candidate_mean - original_mean,
                            "weeks": len(expected), "first_week": expected[0].isoformat(),
                            "last_week": expected[-1].isoformat()})
        all_records.extend(records)
        by_season[name] = {"complete_seasons": records,
                           "mae": float(np.mean([r["mae"] for r in records])) if records else None,
                           "bias": float(np.mean([r["bias"] for r in records])) if records else None}
    return {"seasonal_anomaly_mae": float(np.mean([r["mae"] for r in all_records])) if all_records else None,
            "seasonal_anomaly_bias": float(np.mean([r["bias"] for r in all_records])) if all_records else None,
            "complete_season_count": len(all_records), "by_season": by_season,
            "omitted_seasons": omitted,
            "interpretation": "complete continuous calendar seasons; equal weight per season; no trend claim"}


def episode_metrics(orig_anom_all: np.ndarray, cand_anom_all: np.ndarray,
                    dates: list[date], weeks_all: np.ndarray) -> dict[str, Any]:
    orig_roll_all = rolling4(orig_anom_all)
    cand_roll_all = rolling4(cand_anom_all)
    thresholds = seasonal_percentile(orig_roll_all, weeks_all, dates, 0.90)
    block_weeks = weeks_all[START:STOP]
    threshold_block = np.asarray([thresholds[int(w)] for w in block_weeks])
    original_block_roll = orig_roll_all[START:STOP]
    candidate_block_roll = cand_roll_all[START:STOP]
    eo = original_block_roll > threshold_block
    ec = candidate_block_roll > threshold_block
    valid = np.isfinite(original_block_roll) & np.isfinite(candidate_block_roll) & np.isfinite(threshold_block)
    bm = bool_metrics(np.where(valid, eo, np.nan), np.where(valid, ec, np.nan))
    near_original = float(np.mean(np.abs(original_block_roll[valid] - threshold_block[valid]) <= 0.1)) if np.any(valid) else None
    near_candidate = float(np.mean(np.abs(candidate_block_roll[valid] - threshold_block[valid]) <= 0.1)) if np.any(valid) else None
    original_positive = original_block_roll[valid] > threshold_block[valid]
    candidate_positive = candidate_block_roll[valid] > threshold_block[valid]
    excess_o = original_block_roll[valid][original_positive] - threshold_block[valid][original_positive]
    excess_c = candidate_block_roll[valid][candidate_positive] - threshold_block[valid][candidate_positive]
    if original_positive.size and np.any(original_positive):
        candidate_intensity = float(np.mean(excess_c)) if excess_c.size else 0.0
        original_intensity = float(np.mean(excess_o))
        intensity_delta = candidate_intensity - original_intensity
    else:
        intensity_delta = None
    bm.update({
        "threshold_near_fraction": near_original,
        "threshold_near_fraction_original": near_original,
        "threshold_near_fraction_candidate": near_candidate,
        "episode_intensity_difference": intensity_delta,
        "rolling_anomaly_original": original_block_roll.tolist(),
        "rolling_anomaly_candidate": candidate_block_roll.tolist(),
        "frozen_threshold": threshold_block.tolist(),
        "valid_rolling_weeks": int(np.sum(valid)),
        "original_positive_support": int(np.sum(original_positive)),
        "candidate_positive_support": int(np.sum(candidate_positive)),
        "positive_event_support_status": "present" if np.any(original_positive) else "absent_in_2021_confirmation_block",
    })
    return bm


def run_sdeim(original_fields: np.ndarray, candidate_fields: np.ndarray,
              source_mean: np.ndarray, artifacts_dir: Path, seeds: list[int]) -> dict[str, Any]:
    base = artifacts_dir / "original"
    train_anom = np.load(base / "train_anomalies.npy", mmap_mode="r")
    train_mean = np.load(base / "train_mean.npy")
    phi = np.load(base / "Phi_300.npy")
    b_plus = np.load(base / "B_pseudoinverse.npy")
    z = np.load(base / "Z.npy")
    sensors = np.load(base / "cpqr_sensor_indices.npy")
    ocean_indices = np.load(base / "ocean_indices.npy")
    # source_mean is retained in the signature as a guard against accidentally
    # subtracting a candidate-specific mean; the fixed artifact is authoritative.
    if source_mean.shape != train_mean.shape:
        raise ValueError("Original mean shape does not match fixed SDEIM artifact")
    truth = np.asarray(train_anom[:, START:STOP], dtype=np.float64)
    orig_input = truth[sensors]
    # Original pre-block burn-in, matching the fixed deployment protocol.
    burn = np.asarray(train_anom[sensors, START - 50:START], dtype=np.float64)
    candidate_full = np.empty((candidate_fields.shape[0], len(ocean_indices)), dtype=float)
    for t in range(candidate_fields.shape[0]):
        full = matlab_vectorize(candidate_fields[t])
        candidate_full[t] = full[ocean_indices]
    candidate_anom = candidate_full.T - train_mean[:, None]
    candidate_input = candidate_anom[sensors]
    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = artifacts_dir / "paired_original" / f"seed_{seed}"
        input_stats = Normalization(np.load(seed_dir / "input_mean.npy"), np.load(seed_dir / "input_std.npy"), 0)
        target_stats = Normalization(np.load(seed_dir / "target_mean.npy"), np.load(seed_dir / "target_std.npy"), 0)
        model = KernelLSTM(100, 300, 200)
        checkpoint = __import__("torch").load(seed_dir / "trained_lstm.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        orig_xi = denormalize(predict_with_burn_in(model, normalize(burn, input_stats), normalize(orig_input, input_stats)), target_stats)
        cand_xi = denormalize(predict_with_burn_in(model, normalize(burn, input_stats), normalize(candidate_input, input_stats)), target_stats)
        orig_rec = sdeim(phi, b_plus, z, orig_input, orig_xi)
        cand_rec = sdeim(phi, b_plus, z, candidate_input, cand_xi)
        om = reconstruction_metrics(orig_rec, truth)
        cm = reconstruction_metrics(cand_rec, truth)
        seed_results.append({
            "seed": int(seed),
            "original_mean_relative_error": om["mean_relative_error"],
            "candidate_mean_relative_error": cm["mean_relative_error"],
            "common_truth_relative_error_delta": cm["mean_relative_error"] - om["mean_relative_error"],
            "original_rmse": om["rmse"], "candidate_rmse": cm["rmse"],
            "common_truth_rmse_delta": cm["rmse"] - om["rmse"],
            "original_mae": om["mae"], "candidate_mae": cm["mae"],
            "common_truth_mae_delta": cm["mae"] - om["mae"],
            "weekly_relative_error_delta": (np.asarray(cm["weekly_relative_error"]) - np.asarray(om["weekly_relative_error"])).tolist(),
        })
    return {
        "evaluation_mode": "in_sample_frozen_model_diagnostic",
        "seeds": seed_results,
        "common_truth_relative_error_delta_mean": float(np.mean([x["common_truth_relative_error_delta"] for x in seed_results])),
        "common_truth_relative_error_delta_ci95": bootstrap_ci(np.asarray([x["common_truth_relative_error_delta"] for x in seed_results])),
        "common_truth_rmse_delta_mean": float(np.mean([x["common_truth_rmse_delta"] for x in seed_results])),
        "common_truth_mae_delta_mean": float(np.mean([x["common_truth_mae_delta"] for x in seed_results])),
        "warning": "This is not independent confirmation: fixed Original model and basis include the 2021 block in their fit archive.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="configs/rp1/rp1_task_registry_v1.json")
    ap.add_argument("--artifact-index", default="results/rq1_regen_v1.38/artifact_index.json")
    ap.add_argument("--output", default="results/rp1_multitask_v2/RP1_SUPPLEMENT_20261009")
    ap.add_argument("--skip-sdeim", action="store_true")
    args = ap.parse_args()
    registry_path = ROOT / args.registry
    index_path = ROOT / args.artifact_index
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    registry = json.loads(registry_path.read_text())
    if registry["scope"]["test_access"]:
        raise RuntimeError("Registry must forbid Test access")
    scope = registry["scope"]
    if scope["confirmation_block"] != {"time_index_start": START, "time_index_stop_exclusive": STOP, "calendar": "2021 weekly block"}:
        raise RuntimeError("registry confirmation block does not match executable runner")
    if scope["fixed_deployment"]["seed_ids"] != list(range(10)) or scope["fixed_deployment"]["burn_in_weeks"] != 50:
        raise RuntimeError("registry fixed-deployment seed/burn-in contract does not match runner")
    source = ROOT / registry["scope"]["source_file"]
    mask_path = ROOT / registry["scope"]["mask_file"]
    with netCDF4.Dataset(mask_path) as ds:
        ocean_mask = np.asarray(ds.variables["mask"][0]) == 1
    if int(ocean_mask.sum()) != registry["scope"]["ocean_cell_count"]:
        raise RuntimeError("locked ocean mask cell count mismatch")
    sst, lat, lon, dates, scale, offset = load_original(source)
    sst[:, ~ocean_mask] = np.nan
    weeks = iso_weeks(dates)
    original = sst[START:STOP]
    original_region_all = regional_mean(sst, lat, lon, (-5, 5), (190, 240))
    clim = weekly_climatology(original_region_all, weeks, dates)
    original_anom_all = anomalies(original_region_all, weeks, clim)
    orig_block_series = original_region_all[START:STOP]
    orig_block_anom = original_anom_all[START:STOP]
    grouped = group_artifacts(index_path)
    fixed_sdeim = None
    fixed_sdeim_identity = None
    if not args.skip_sdeim:
        fixed_sdeim = FixedSDEIM(
            ROOT / "downstream/sdeim_python/artifacts", original, START, STOP,
            scope["fixed_deployment"]["seed_ids"], scope["fixed_deployment"]["burn_in_weeks"], threads=4
        )
        fixed_sdeim_identity = fixed_sdeim.evaluate(original)
        if not fixed_sdeim_identity.get("fixed_sensor_inputs_identical"):
            raise RuntimeError("fixed SDEIM Original identity check failed")
    results: list[dict[str, Any]] = []
    for method in METHODS:
        for key, halves in sorted(grouped[method].items()):
            candidate = combine_halves(halves, scale, offset)
            candidate[:, ~ocean_mask] = np.nan
            if candidate.shape != original.shape:
                raise ValueError(f"shape mismatch for {method}/{key}: {candidate.shape} vs {original.shape}")
            fields = field_metrics(original, candidate, lat, ocean_mask)
            cand_series_all = original_region_all.copy()
            cand_series_block = regional_mean(candidate, lat, lon, (-5, 5), (190, 240))
            cand_series_all[START:STOP] = cand_series_block
            cand_anom_all = anomalies(cand_series_all, weeks, clim)
            index = index_metrics(orig_block_series, cand_series_block, orig_block_anom,
                                  cand_anom_all[START:STOP], weeks[START:STOP])
            seasonal = seasonal_metrics(orig_block_anom, cand_anom_all[START:STOP], dates[START:STOP])
            episode = episode_metrics(original_anom_all, cand_anom_all, dates, weeks)
            row: dict[str, Any] = {"method": method, "key": key,
                                   "artifact_s01": str(halves["S01_north_latitude_half"].relative_to(ROOT)),
                                   "artifact_s02": str(halves["S02_south_latitude_half"].relative_to(ROOT)),
                                   "T1_spatial_sst_field": fields,
                                   "T2_nino34_like_weekly_anomaly": index,
                                   "T3_weekly_warm_anomaly_episode": episode,
                                   "T4_seasonal_regional_monitor": seasonal}
            if not args.skip_sdeim:
                row["T5_fixed_lstm_sdeim_deployment"] = fixed_sdeim.evaluate(candidate)
            results.append(row)
            print(f"completed {method}/{key}", flush=True)
    json_dump(output / "per_artifact_results.json", results)

    summary: dict[str, Any] = {"registry_id": registry["registry_id"], "methods": {}}
    for method in METHODS:
        rows = [r for r in results if r["method"] == method]
        def vals(task: str, metric: str) -> np.ndarray:
            return np.asarray([r[task].get(metric, np.nan) for r in rows], dtype=float)
        s: dict[str, Any] = {"unique_artifact_pairs": len(rows)}
        for task, metric in [("T1_spatial_sst_field", "area_weighted_spatial_rmse"),
                             ("T1_spatial_sst_field", "area_weighted_bias"),
                             ("T1_spatial_sst_field", "absolute_error_p95"),
                             ("T1_spatial_sst_field", "nonzero_error_fraction"),
                             ("T1_spatial_sst_field", "spatial_gradient_rmse"),
                             ("T2_nino34_like_weekly_anomaly", "regional_anomaly_mae"),
                             ("T2_nino34_like_weekly_anomaly", "warm_neutral_cold_state_disagreement"),
                             ("T3_weekly_warm_anomaly_episode", "disagreement"),
                             ("T3_weekly_warm_anomaly_episode", "jaccard"),
                             ("T3_weekly_warm_anomaly_episode", "f1"),
                             ("T3_weekly_warm_anomaly_episode", "threshold_near_fraction_original"),
                             ("T3_weekly_warm_anomaly_episode", "episode_intensity_difference"),
                             ("T4_seasonal_regional_monitor", "seasonal_anomaly_mae"),
                             ("T4_seasonal_regional_monitor", "seasonal_anomaly_bias")]:
            x = vals(task, metric)
            s[f"{task}.{metric}"] = summarize_values(x)
        if not args.skip_sdeim:
            x = np.asarray([r["T5_fixed_lstm_sdeim_deployment"]["common_truth_relative_error_delta_mean"] for r in rows])
            s["T5_fixed_lstm_sdeim_deployment.common_truth_relative_error_delta"] = {
                "mean": float(np.mean(x)), "median": float(np.median(x)), "ci95_bootstrap": bootstrap_ci(x), "per_artifact": x.tolist(),
                "ci_scope": "conditional on 2021 confirmation block; resampled over unique artifact pairs"
            }
        summary["methods"][method] = s
    json_dump(output / "summary.json", summary)
    manifest = {
        "registry": str(registry_path.relative_to(ROOT)), "registry_sha256": sha256_file(registry_path),
        "artifact_index": str(index_path.relative_to(ROOT)), "artifact_index_sha256": sha256_file(index_path),
        "source": str(source.relative_to(ROOT)), "source_sha256": sha256_file(source),
        "mask": str(mask_path.relative_to(ROOT)), "mask_sha256": sha256_file(mask_path),
        "test_access": False, "time_indices": [START, STOP], "methods": METHODS,
        "sst_scale_factor": scale, "sst_add_offset": offset,
        "artifact_sha256": {str(p.relative_to(ROOT)): sha256_file(p)
                            for method in METHODS for halves in grouped[method].values() for p in halves.values()},
        "generated_files": ["per_artifact_results.json", "summary.json", "input_manifest.json"]
    }
    if fixed_sdeim is not None:
        manifest["fixed_sdeim_baseline_summary"] = fixed_sdeim.baseline_summary
        manifest["fixed_sdeim_identity_check"] = {
            "fixed_sensor_inputs_identical": fixed_sdeim_identity["fixed_sensor_inputs_identical"],
            "relative_error_delta_mean": fixed_sdeim_identity["common_truth_relative_error_delta_mean"],
            "rmse_delta_mean": fixed_sdeim_identity["common_truth_rmse_delta_mean"],
            "mae_delta_mean": fixed_sdeim_identity["common_truth_mae_delta_mean"],
            "expected": "all zero"
        }
        manifest["fixed_sdeim_input_sha256"] = {
            str(p.relative_to(ROOT)): sha256_file(p) for p in fixed_sdeim.input_paths
        }
    manifest["code_sha256"] = {
        "scripts/rp1/run_supplement_v1.py": sha256_file(ROOT / "scripts/rp1/run_supplement_v1.py"),
        "scripts/rp1/fixed_sdeim.py": sha256_file(ROOT / "scripts/rp1/fixed_sdeim.py"),
    }
    json_dump(output / "input_manifest.json", manifest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
