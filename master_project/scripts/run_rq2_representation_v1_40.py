#!/usr/bin/env python3
"""Read-only RQ2 analysis of the frozen v1.38 confirmation artifacts.

No watermark implementation is imported. Frozen ranks are never truncated,
padded, or replaced. An unavailable endpoint remains a scheduled N/A cell.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import netCDF4
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "SciWaterBench"),
               str(ROOT / "downstream/sdeim_python/src")]
from SciWaterBench.owb.metrics import pod_fit, diff_summary

OUT = ROOT / "results/rq2_v1.40"
V138 = ROOT / "results/rq1_regen_v1.38"
HOST = ROOT / "manifests/rq1_formal_host_blocks_v1.34.json"
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
SEED = 20260929
RESAMPLES = 10_000
RANK = 300
CPQR_RANK = 100
LAGS = [1, 4, 13, 26]
BANDS = {"B1": [1], "B2": [2, 3, 4], "B3": list(range(5, 14)),
         "B4": list(range(14, 27))}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def guard(frame, event, arg):
    if event == "call" and frame.f_code.co_name in {
        "embed", "embed_prepared", "qim_embed", "detect", "detect_file",
        "qim_extract", "restore", "train", "train_model", "fit_lstm",
    }:
        raise RuntimeError("forbidden stage call: " + frame.f_code.co_name)


def na(reason, rank=None):
    return {"status": "N/A", "value": None, "reason": reason,
            **({"required_rank": rank} if rank is not None else {})}


def value(x):
    return {"status": "VALID", "value": float(x), "reason": None}


def rank_status(fit, shape, rank):
    maximum = min(shape[0], shape[1] - 1)
    if rank > maximum:
        return f"INSUFFICIENT_CENTERED_RANK: required {rank}; {shape[1]} weeks allow at most {maximum}"
    s = fit["s"]
    tol = np.finfo(np.float64).eps * max(shape) * s[0]
    numerical_rank = int(np.count_nonzero(s > tol))
    if rank > numerical_rank:
        return f"INSUFFICIENT_NUMERICAL_RANK: required {rank}; observed {numerical_rank}"
    if rank < len(s) and s[rank - 1] - s[rank] <= tol:
        return "DEGENERATE_SINGULAR_CUTOFF"
    return None


def numerical_rank(fit, shape):
    tol = np.finfo(np.float64).eps * max(shape) * fit["s"][0]
    return int(np.count_nonzero(fit["s"] > tol))


def spectrum(x):
    # Keep native metric's spatial pooling of one-sided power, then apply the
    # v1.32 locked positive-bin normalization (DC is excluded).
    xc = x - x.mean(axis=1, keepdims=True)
    power = np.zeros(x.shape[1] // 2 + 1, dtype=float)
    window = np.hanning(x.shape[1])
    for start in range(0, len(x), 1024):
        p = np.abs(np.fft.rfft(xc[start:start + 1024] * window, axis=1)) ** 2
        p[:, 1:-1] *= 2.0
        power += p.sum(axis=0)
    positive = power[1:27]
    total = float(positive.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("NO_POSITIVE_SPECTRAL_ENERGY")
    return positive / total


def histogram(x):
    # Common physical bins centered on packed integers; half-open edges.
    # This only bins metric inputs. It never quantizes the artifact itself.
    edges = (np.arange(-500, 4002, dtype=float) - .5) * .01
    counts = np.histogram(x, bins=edges)[0]
    if int(counts.sum()) != x.size:
        raise ValueError("HISTOGRAM_OUT_OF_LOCKED_RANGE")
    return counts / x.size


def acf(x, lag):
    xc = x - x.mean(axis=1, keepdims=True)
    var = np.mean(xc * xc, axis=1)
    return np.divide(np.mean(xc[:, :-lag] * xc[:, lag:], axis=1), var,
                     out=np.full(len(x), np.nan), where=var > 1e-24)


def extract_grid(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: np.array(z[k]) for k in z.files}
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        return {k: np.array(v[:]) for k, v in ds.variables.items()}


def validate_container(record, block, times, time_axis):
    path = ROOT / record["artifact"]
    if sha(path) != record["validation"]["readback_artifact_sha256"]:
        raise ValueError("ARTIFACT_HASH_MISMATCH")
    grid = extract_grid(path)
    for name, expected in [("time_index", times), ("time", time_axis),
                           ("lat_index", block["lat_index"]), ("lat", block["lat"]),
                           ("lon_index", block["lon_index"]), ("lon", block["lon"]),
                           ("mask", block["mask"])]:
        if name not in grid or not np.array_equal(grid[name], expected):
            raise ValueError("IMMUTABLE_MAPPING_MISMATCH: " + name)
    packed_domain = record["method"] in ("AK", "HGW-OISST-adapted")
    if packed_domain and not np.array_equal(grid["ocean_pk_indices"], block["gidx"]):
        raise ValueError("OCEAN_PK_MISMATCH")
    source = block["packed"] if packed_domain else block["packed"].astype(float) * .01
    y = grid["sst"]
    immutable = ~block["valid"]
    if y.shape != source.shape or not np.array_equal(y[immutable], source[immutable]):
        raise ValueError("LAND_OR_IMMUTABLE_MODIFICATION")
    if np.count_nonzero((y != source) & block["valid"]) != record["validation"]["changed_sst_count"]:
        raise ValueError("CHANGED_SST_COUNT_MISMATCH")
    side_dir = V138 / "artifacts" / record["method"] / record["key_id"] / record["host_block"]
    for filename, field in [("native_side_information.json", "native_side_information_sha256"),
                            ("benchmark_wrapper_metadata.json", "benchmark_wrapper_sha256")]:
        if sha(side_dir / filename) != record["validation"][field]:
            raise ValueError("SIDE_INFORMATION_HASH_MISMATCH")
    physical = y.astype(float) * (.01 if packed_domain else 1.0)
    return physical.reshape(len(times), -1)[:, block["local_ocean"]].T.copy()


def analyze(x, y, ref, fit, months):
    endpoints = {}
    reason = rank_status(ref, x.shape, RANK) or rank_status(fit, y.shape, RANK)
    for label in ["principal_angle_median_deg", "principal_angle_max_deg",
                  "projection_distance_300", "singular_value_deviation_300"]:
        endpoints[label] = na(reason, RANK) if reason else na("UNEXPECTED_SUPPORTED_RANK")
    # This frozen host is necessarily rank-deficient. Fail rather than silently
    # accepting a different dataset with a changed experimental contract.
    if reason is None:
        raise RuntimeError("host rank differs from the frozen 52-week contract")
    a, b = spectrum(x), spectrum(y)
    endpoints["spectrum_distance"] = value(.5 * np.abs(b - a).sum())
    diagnostics = {}
    for r in [20, 100, 300]:
        rr = rank_status(ref, x.shape, r) or rank_status(fit, y.shape, r)
        if rr:
            diagnostics[f"cev_delta_{r}"] = na(rr, r)
        else:
            diagnostics[f"cev_delta_{r}"] = value(fit["cev"][r - 1] - ref["cev"][r - 1])
    r20reason = rank_status(ref, x.shape, 20) or rank_status(fit, y.shape, 20)
    if r20reason:
        diagnostics["singular_value_deviation_20"] = na(r20reason, 20)
    else:
        so, sw = ref["s"][:20], fit["s"][:20]
        diagnostics["singular_value_deviation_20"] = value(.5 * np.abs(sw / sw.sum() - so / so.sum()).sum())
    cpqr_reason = rank_status(ref, x.shape, CPQR_RANK) or rank_status(fit, y.shape, CPQR_RANK)
    diagnostics["cpqr_overlap_100"] = na(cpqr_reason, CPQR_RANK)
    diagnostics["cpqr_jaccard_100"] = na(cpqr_reason, CPQR_RANK)
    diagnostics["histogram_tv"] = value(.5 * np.abs(histogram(y) - histogram(x)).sum())
    mean_delta = fit["mean"] - ref["mean"]
    diagnostics["temporal_mean_field_rmse"] = value(np.sqrt(np.mean(mean_delta ** 2)))
    diagnostics["variance_field_rmse"] = value(np.sqrt(np.mean((y.var(axis=1) - x.var(axis=1)) ** 2)))
    climatology = {}
    monthly_deltas = []
    for m in range(1, 13):
        selected = months == m
        if not selected.any():
            raise ValueError("MISSING_MONTH_SUPPORT")
        original, candidate = x[:, selected].mean(axis=1), y[:, selected].mean(axis=1)
        difference = candidate - original
        monthly_deltas.append(difference)
        climatology[str(m)] = {**diff_summary(original, candidate), "bias": float(difference.mean()),
                              "weeks": int(selected.sum()), "original_spatial_mean": float(original.mean()),
                              "candidate_spatial_mean": float(candidate.mean())}
    diagnostics["monthly_climatology_rmse"] = value(np.sqrt(np.mean(np.asarray(monthly_deltas) ** 2)))
    acfs = {}
    for lag in LAGS:
        ao, aw = acf(x, lag), acf(y, lag)
        valid = np.isfinite(ao) & np.isfinite(aw)
        if not valid.any():
            for suffix in ["delta_mean", "delta_rmse"]:
                diagnostics[f"acf_{lag}_{suffix}"] = na("NO_NONZERO_VARIANCE_POINTS")
            acfs[str(lag)] = {"status": "N/A", "reason": "NO_NONZERO_VARIANCE_POINTS"}
        else:
            delta = aw[valid] - ao[valid]
            diagnostics[f"acf_{lag}_delta_mean"] = value(delta.mean())
            diagnostics[f"acf_{lag}_delta_rmse"] = value(np.sqrt(np.mean(delta ** 2)))
            acfs[str(lag)] = {"valid_points": int(valid.sum()), "excluded_points": int((~valid).sum()),
                             "original_mean": float(ao[valid].mean()), "candidate_mean": float(aw[valid].mean()),
                             **diff_summary(ao[valid], aw[valid]), "delta_mean": float(delta.mean())}
    band_details = {}
    for label, bins in BANDS.items():
        idx = np.asarray(bins) - 1
        band_details[label] = {"bins": bins, "original_normalized_power": float(a[idx].sum()),
                               "candidate_normalized_power": float(b[idx].sum()),
                               "delta": float(b[idx].sum() - a[idx].sum())}
        diagnostics[f"spectrum_band_{label}_delta"] = value(b[idx].sum() - a[idx].sum())
    delta = y - x
    return {"status": "ANALYSIS_COMPLETE_WITH_NA", "shape": list(x.shape),
            "rank_bound_after_centering": min(x.shape[0], x.shape[1] - 1),
            "numerical_rank_original": numerical_rank(ref, x.shape),
            "numerical_rank_candidate": numerical_rank(fit, y.shape),
            "primary": endpoints, "secondary": diagnostics,
            "level1": {"rmse": float(np.sqrt(np.mean(delta ** 2))), "mae": float(np.mean(np.abs(delta))),
                       "bias": float(delta.mean()), "max_delta": float(np.max(np.abs(delta)))},
            "curves": {"original_singular_values": ref["s"].tolist(), "candidate_singular_values": fit["s"].tolist(),
                       "original_cev": ref["cev"].tolist(), "candidate_cev": fit["cev"].tolist(),
                       "positive_spectrum_original": a.tolist(), "positive_spectrum_candidate": b.tolist(),
                       "bands": band_details}, "monthly_climatology": climatology, "acf": acfs}


def summarize(rows, group, metric, keys, blocks):
    lookup = {(r["key_id"], r["host_block"]): r[group][metric] for r in rows if r.get(group)}
    valid = {k: v["value"] for k, v in lookup.items() if v["status"] == "VALID"}
    absent = [{"key_id": k, "host_block": b, "reason": lookup.get((k, b), {}).get("reason", "CELL_ANALYSIS_INVALID")}
              for k in keys for b in blocks if (k, b) not in valid]
    result = {"scheduled_n": len(keys) * len(blocks), "valid_n": len(valid), "na_n": len(absent),
              "na_reasons": sorted({a["reason"] for a in absent}), "mean": None, "ci95": None,
              "block_heterogeneity": {}}
    if not valid:
        return result
    result["mean"] = float(np.mean(list(valid.values())))
    if len(valid) == len(keys) * len(blocks):
        matrix = np.asarray([[valid[(k, b)] for b in blocks] for k in keys])
        rng = np.random.default_rng(SEED)
        kd = rng.integers(len(keys), size=(RESAMPLES, len(keys)))
        bd = rng.integers(len(blocks), size=(RESAMPLES, len(blocks)))
        samples = matrix[kd[:, :, None], bd[:, None, :]].mean(axis=(1, 2))
        result["ci95"] = np.quantile(samples, [.025, .975]).tolist()
        result["bootstrap_status"] = "COMPLETE_PANEL"
    else:
        result["bootstrap_status"] = "N/A_INCOMPLETE_PANEL"
    for b in blocks:
        vals = np.asarray([valid[(k, b)] for k in keys if (k, b) in valid])
        if not len(vals):
            continue
        rng = np.random.default_rng(SEED)
        samples = vals[rng.integers(len(vals), size=(RESAMPLES, len(vals)))].mean(axis=1)
        result["block_heterogeneity"][b] = {"mean": float(vals.mean()), "min": float(vals.min()),
            "max": float(vals.max()), "key_bootstrap_ci95": np.quantile(samples, [.025, .975]).tolist(), "n": len(vals)}
    bm = [r["mean"] for r in result["block_heterogeneity"].values()]
    result["block_mean_range"] = max(bm) - min(bm)
    return result


def load_inputs():
    v138 = json.loads((V138 / "summary.json").read_text())
    v139 = json.loads((ROOT / "results/rq1_v1.39/summary.json").read_text())
    if v138["status"] != "ARTIFACT_REGENERATION_PASS" or v139["status"] != "PASS":
        raise RuntimeError("RQ1 / artifact input gate not PASS")
    index = json.loads((V138 / "artifact_index.json").read_text())["cells"]
    if len(index) != 160 or not all(r["eligible_for_detection"] for r in index):
        raise RuntimeError("incomplete or invalid artifact index")
    locked = json.loads((V138 / "execution_lock.json").read_text())["input_hashes"]
    for path, digest in locked.items():
        if sha(ROOT / path) != digest:
            raise RuntimeError("frozen input changed: " + path)
    manifest = json.loads(HOST.read_text())
    times = np.asarray(manifest["split"]["confirmation"]["time_indices"], dtype=np.int64)
    with netCDF4.Dataset(ROOT / manifest["source"]["train_original_path"]) as ds:
        ds.set_auto_maskandscale(False)
        packed = np.array(ds.variables["sst"][times.tolist()])
        lat = np.array(ds.variables["lat"][:]); lon = np.array(ds.variables["lon"][:])
        tv = ds.variables["time"]
        time_axis = np.array(tv[times.tolist()])
        dates = netCDF4.num2date(time_axis, tv.units, getattr(tv, "calendar", "standard"))
    if len(times) != 52 or not np.all(np.diff(times) == 1) or not np.all(np.diff(time_axis) == 7):
        raise RuntimeError("NOT_LOCKED_REGULAR_52_WEEK_SUPPORT")
    months = np.array([d.month for d in dates])
    with netCDF4.Dataset(ROOT / manifest["mask"]["path"]) as ds:
        mask = np.array(ds.variables["mask"][0])
    blocks = {}
    for sb in manifest["spatial_blocks"]:
        lo, hi = sb["lat_index_bounds"]; llo, lhi = sb["lon_index_bounds"]
        original = packed[:, lo:hi + 1, llo:lhi + 1]
        local_mask = mask[lo:hi + 1, llo:lhi + 1]
        ocean = np.flatnonzero(local_mask.ravel() == 1)
        gidx = (ocean // (lhi - llo + 1) + lo) * len(lon) + ocean % (lhi - llo + 1) + llo
        valid = np.broadcast_to(local_mask == 1, original.shape) & (original != 32767)
        if not np.array_equal(gidx, sb["ocean_pk_indices"]) or int(valid.sum()) != sb["valid_sst_count"]:
            raise RuntimeError("host block support mismatch")
        x = original.reshape(len(times), -1)[:, ocean].T.astype(float) * .01
        if not np.all(np.isfinite(x)) or np.any(x == 327.67):
            raise RuntimeError("incomplete ocean support")
        blocks[sb["spatial_id"]] = {"packed": original, "valid": valid, "mask": local_mask,
            "local_ocean": ocean, "gidx": gidx, "lat": lat[lo:hi + 1], "lon": lon[llo:lhi + 1],
            "lat_index": np.arange(lo, hi + 1), "lon_index": np.arange(llo, lhi + 1), "x": x}
    keys = json.loads((ROOT / "manifests/key_null_manifest.json").read_text())["key_panel"]["embedding_key_ids"]
    tracked = {str(p.relative_to(ROOT)): sha(p) for p in V138.rglob("*") if p.is_file()}
    tracked.update(locked)
    for p in [ROOT / "manifests/metric_registry.yaml", ROOT / "SciWaterBench/owb/metrics.py", Path(__file__).resolve()]:
        tracked[str(p.relative_to(ROOT))] = sha(p)
    return index, blocks, keys, times, time_axis, months, tracked


def main():
    started = time.time()
    if OUT.exists():
        raise RuntimeError("refusing to overwrite an existing RQ2 output directory")
    index, blocks, keys, times, time_axis, months, tracked = load_inputs()
    OUT.mkdir(parents=True)
    dump(OUT / "execution_lock.json", {
        "stage": "RQ2_READ_ONLY_REPRESENTATION", "methods": METHODS, "key_ids": keys,
        "host_blocks": list(blocks), "time_indices": times.tolist(), "primary_rank": RANK,
        "principal_angle_rank": RANK, "secondary_ranks": [20, 100, 300], "cpqr_rank": CPQR_RANK,
        "spectrum": {"weeks": 52, "demean": "per-point per-block", "window": "symmetric Hann",
                     "positive_bins": list(range(1, 27)), "pooling": "sum one-sided power across ocean points then normalize"},
        "acf": {"lags": LAGS, "variance_floor": 1e-24, "formula": "mean(xc(t)*xc(t+lag))/mean(xc^2)"},
        "histogram": {"bin_width_degC": .01, "center_min_degC": -5., "center_max_degC": 40., "distance": "TV"},
        "climatology": "equal-month summary of within-2021 monthly spatial fields; not multi-year climatology",
        "bootstrap": {"unit": "key x host block", "resamples": RESAMPLES, "public_seed": SEED},
        "rank_policy": "N/A on insufficient centered rank; no min-rank substitution or padding",
        "matched_contrasts": "N/A: no development stratum assignment or MatchedNoise artifacts supplied",
        "input_hashes": tracked, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "blas_thread_env": {k: os.environ.get(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]},
        "forbidden_stages": ["embedding", "detection", "RQ3", "RQ4", "LSTM"],
        "basis_fitting": "independently center and fit Original and each candidate; no embedding-time POD basis reused",
        "multiplicity": "descriptive estimates/CI only; no confirmatory contrasts or p-values", "composite_score": False,
    })
    refs = {}
    sys.setprofile(guard)
    for bid, b in blocks.items():
        refs[bid] = pod_fit(b["x"], rank=RANK)
        dump(OUT / "original" / f"{bid}.json", {"shape": list(b["x"].shape),
            "numerical_rank": numerical_rank(refs[bid], b["x"].shape),
            "rank_bound_after_centering": len(times) - 1,
            "singular_values": refs[bid]["s"].tolist(), "cev": refs[bid]["cev"].tolist(),
            "normalized_positive_spectrum": spectrum(b["x"]).tolist()})
    all_cells = []
    fit_cache = {}
    for i, record in enumerate(index):
        method, kid, bid = record["method"], record["key_id"], record["host_block"]
        base = {"method": method, "key_id": kid, "host_block": bid, "artifact": record["artifact"],
                "native_key_alias": method == "ST-Mark"}
        try:
            y = validate_container(record, blocks[bid], times, time_axis)
            cache_key = (record["artifact"], bid)
            if cache_key not in fit_cache:
                fit = pod_fit(y, rank=RANK)
                analysis = analyze(blocks[bid]["x"], y, refs[bid], fit, months)
                dump(OUT / "cells" / method / kid / f"{bid}.json", {**base, **analysis})
                fit_cache[cache_key] = (analysis, str((OUT / "cells" / method / kid / f"{bid}.json").relative_to(ROOT)))
            else:
                analysis, _ = fit_cache[cache_key]
            _, detail_path = fit_cache[cache_key]
            all_cells.append({**base, "detail_path": detail_path, "status": analysis["status"],
                              "primary": analysis["primary"], "secondary": analysis["secondary"],
                              "level1": analysis["level1"]})
            print(f"{i + 1}/160 {method} {kid} {bid}: temporal={analysis['primary']['spectrum_distance']['value']:.8g}; rank300=N/A", flush=True)
        except Exception as error:
            reason = type(error).__name__ + ": " + str(error)
            all_cells.append({**base, "status": "INVALID", "reason": reason})
            print(f"{i + 1}/160 INVALID {method} {kid} {bid}: {reason}", flush=True)
        dump(OUT / "cell_index.json", {"scheduled_cells": 160, "recorded_cells": len(all_cells), "cells": all_cells})
    sys.setprofile(None)
    stats = {}
    for method in METHODS:
        rows = [r for r in all_cells if r["method"] == method]
        valid = [r for r in rows if r["status"] != "INVALID"]
        stats[method] = {"scheduled_cells": 40, "executed_cells": len(valid),
            "invalid_cells": [r for r in rows if r["status"] == "INVALID"], "primary": {}, "secondary": {}}
        if valid:
            for group in ["primary", "secondary"]:
                for metric in valid[0][group]:
                    stats[method][group][metric] = summarize(rows, group, metric, keys, list(blocks))
        stats[method]["level1_mean"] = {m: float(np.mean([r["level1"][m] for r in valid])) for m in ["rmse", "mae", "bias", "max_delta"]} if valid else {}
    after = {p: sha(ROOT / p) for p in tracked}
    changed = [p for p in tracked if tracked[p] != after[p]]
    dump(OUT / "input_integrity.json", {"status": "PASS" if not changed else "FAIL",
         "tracked_file_count": len(tracked), "before": tracked, "after": after, "changed_paths": changed})
    invalid = [r for r in all_cells if r["status"] == "INVALID"]
    dump(OUT / "summary.json", {"status": "EXECUTED_WITH_FROZEN_RANK_NA" if not invalid and not changed else "EXECUTION_INVALID",
        "rq2_complete": False, "execution_complete": len(all_cells) == 160,
        "completion_reason": "primary spatial/energy rank300 and CPQR100 unavailable on centered 52-week blocks; matched-control contract absent",
        "methods": stats, "runtime_seconds": time.time() - started, "unique_candidate_fits": len(fit_cache),
        "original_fits": len(refs), "invalid_cells": len(invalid), "inputs_unchanged": not changed,
        "embedding_executed": False, "detection_executed": False, "rq3": False, "rq4": False, "lstm": False,
        "test_read": False, "composite_score": False})
    with (OUT / "endpoint_cells.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "key", "host_block", "group", "metric", "status", "value", "reason"])
        for r in all_cells:
            if r["status"] == "INVALID":
                writer.writerow([r["method"], r["key_id"], r["host_block"], "all", "all", "INVALID", "", r["reason"]])
            else:
                for group in ["primary", "secondary"]:
                    for metric, d in r[group].items():
                        writer.writerow([r["method"], r["key_id"], r["host_block"], group, metric, d["status"], d["value"], d["reason"]])
    print("RQ2 accessible endpoint execution complete; full primary RQ2 incomplete. Inputs unchanged:", not changed, flush=True)


if __name__ == "__main__":
    main()
