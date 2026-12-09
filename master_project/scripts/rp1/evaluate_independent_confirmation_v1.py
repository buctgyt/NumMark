#!/usr/bin/env python3
"""Evaluate the locked independent RP1 confirmation block.

All labels and continuous comparisons use the same Original reference.  The
script never opens the OISST Test file.  Field/index/episode/season metrics are
computed for every unique key pair (ST-Mark aliases collapse to one native
pair). Downstream evaluation of the same key panel is a separate runner.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any
from scipy.stats import beta

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rp1"))
import run_supplement_v1 as sup  # noqa: E402

METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
START, STOP = 1253, 1617  # generated confirmation blocks; 364 weeks
BLOCKS = [(1253, 1305), (1305, 1357), (1357, 1409), (1409, 1461),
          (1461, 1513), (1513, 1565), (1565, 1617)]
ARTIFACT_ROOT = ROOT / "results" / "rp1_confirmation_v2" / "artifacts"
OUT = ROOT / "results" / "rp1_confirmation_v2"
REGISTRY = ROOT / "configs" / "rp1" / "rp1_confirmation_registry_v2.json"


def load_original() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[date]]:
    path = ROOT / "data" / "processed" / "oisst_train_original.nc"
    with netCDF4.Dataset(path) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        tv = ds.variables["time"]
        xs = netCDF4.num2date(tv[:], tv.units,
                              calendar=getattr(tv, "calendar", "standard"),
                              only_use_cftime_datetimes=False)
        dates = [date(int(x.year), int(x.month), int(x.day)) for x in xs]
        v = ds.variables["sst"]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[:])
        sst = raw.astype(float) * 0.01 + float(getattr(v, "add_offset", 0.0))
        sst[raw == int(getattr(v, "missing_value", 32767))] = np.nan
    return sst, lat, lon, dates


def ocean_mask() -> np.ndarray:
    with netCDF4.Dataset(ROOT / "data" / "lsmask.nc") as ds:
        return np.squeeze(np.asarray(ds.variables["mask"][:])) == 1


def artifact_groups() -> dict[str, dict[str, dict[int, dict[str, Path]]]]:
    """method -> key -> block_start -> host-half paths."""
    out: dict[str, dict[str, dict[int, dict[str, Path]]]] = {m: {} for m in METHODS}
    for start, stop in BLOCKS:
        idx = ARTIFACT_ROOT / f"block_{start}_{stop}" / "artifact_index.json"
        d = json.loads(idx.read_text())
        for row in d["cells"]:
            method = row["method"]
            if method not in out:
                continue
            key = "native_reference" if method == "ST-Mark" else str(row["key_id"])
            host = str(row["host_block"])
            path = ROOT / row["artifact"]
            out[method].setdefault(key, {}).setdefault(start, {})[host] = path
    expected = {"S01_north_latitude_half", "S02_south_latitude_half"}
    for method, keys in out.items():
        if not keys:
            raise RuntimeError(f"no artifacts found for {method}")
        for key, blocks in keys.items():
            if set(blocks) != {x[0] for x in BLOCKS}:
                raise RuntimeError(f"incomplete blocks for {method}/{key}")
            if any(set(halves) != expected for halves in blocks.values()):
                raise RuntimeError(f"incomplete halves for {method}/{key}")
    return out


def load_half(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path) as z:
            raw = np.asarray(z["sst"])
        out = raw.astype(float) * 0.01
        out[raw == 32767] = np.nan
        return out
    with netCDF4.Dataset(path) as ds:
        v = ds.variables["sst"]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[:])
        # ST-Mark's native artifact is literal float64 degree_C data.
        return np.asarray(np.ma.filled(raw, np.nan), dtype=float)


def combine(halves: dict[str, Path]) -> np.ndarray:
    north = load_half(halves["S01_north_latitude_half"])
    south = load_half(halves["S02_south_latitude_half"])
    if north.shape != south.shape or north.shape[1:] != (90, 360):
        raise ValueError(f"unexpected half shapes {north.shape} {south.shape}")
    return np.concatenate([north, south], axis=1)


def cp95(k: int, n: int) -> list[float | None]:
    """Binomial reference interval; weekly autocorrelation precludes iid inference."""
    if not n:
        return [None, None]
    return [0.0 if not k else float(beta.ppf(.025, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))]


def task_status(checks: list[bool | None]) -> str:
    if any(x is False for x in checks):
        return "不满足"
    if not checks or any(x is None for x in checks):
        return "证据不足"
    return "满足"


def within(value: float | None, bound: float, absolute: bool = False) -> bool | None:
    if value is None or not np.isfinite(value):
        return None
    return bool((abs(value) if absolute else value) <= bound + 1e-12)


def episode_details(t3: dict, dates: list[date]) -> dict:
    o = np.asarray(t3["rolling_anomaly_original"])
    c = np.asarray(t3["rolling_anomaly_candidate"])
    threshold = np.asarray(t3["frozen_threshold"])
    finite = np.isfinite(o) & np.isfinite(c) & np.isfinite(threshold)
    eo, ec = o > threshold, c > threshold
    flips = finite & (eo != ec)
    near = finite & (np.abs(o - threshold) <= .1)
    positives = finite & eo
    n, k = int(finite.sum()), int(flips.sum())
    t3.update({
        "label_disagreement_count": k, "non_event_weeks_original": int((finite & ~eo).sum()),
        "original_event_labels": eo.astype(int).tolist(), "candidate_event_labels": ec.astype(int).tolist(),
        "changed_label_dates": [d.isoformat() for d, flip in zip(dates, flips) if flip],
        "threshold_near_count_original": int(near.sum()),
        "threshold_near_disagreement_count": int((flips & near).sum()),
        "minimum_original_threshold_distance": float(np.min(np.abs(o[finite] - threshold[finite]))),
        "episode_intensity_mae_on_original_event_weeks": float(np.mean(np.abs(c[positives] - o[positives]))) if np.any(positives) else None,
        "clopper_pearson_95_iid_reference_only": cp95(k, n),
        "uncertainty_limitation": "Weeks are serially correlated; binomial interval is an iid reference, not a calibrated population guarantee. One contiguous Original warm event is not 53 independent events.",
        "after_first_3_context_weeks": {"weeks": int(finite[3:].sum()), "disagreements": int(flips[3:].sum()), "positive_weeks": int(positives[3:].sum())},
        "rolling_context": "First three eval windows include unchanged Original weeks immediately before watermark deployment; subsequent windows use candidate data throughout.",
    })
    return t3


def classify(frows: list[dict], t2: dict, t3: dict, t4: dict, tol: dict) -> dict:
    f_rmse = float(np.mean([r["area_weighted_spatial_rmse"] for r in frows]))
    f_max = float(max(r["absolute_error_max"] for r in frows))
    t1 = {"area_weighted_spatial_rmse_mean": f_rmse,
          "absolute_error_max": f_max,
          "absolute_error_p95_max_over_blocks": float(max(r["absolute_error_p95"] for r in frows)),
          "area_weighted_bias_mean": float(np.mean([r["area_weighted_bias"] for r in frows])),
          "spatial_gradient_rmse_mean": float(np.mean([r["spatial_gradient_rmse"] for r in frows])),
          "nonzero_error_fraction_mean": float(np.mean([r["nonzero_error_fraction"] for r in frows])),
          "block_count": len(frows),
          "scientific_context_scale_degree_C": .05,
          "below_scientific_context_scale": bool(f_rmse <= .05),
          "interpretation": "Status is the frozen benchmark distortion budget, not a universal scientific-damage threshold."}
    fp = tol["T1_spatial_field"]["pass"]
    t1["status"] = task_status([within(f_rmse, fp["rmse_max_degree_C"]), within(f_max, fp["max_abs_error_max_degree_C"])])
    ip = tol["T2_regional_weekly_anomaly"]["pass"]
    corr = t2["regional_anomaly_correlation"]
    t2["status"] = task_status([within(t2["regional_anomaly_mae"], ip["mae_max_degree_C"]),
        within(t2["regional_anomaly_bias"], ip["abs_bias_max_degree_C"], True),
        None if corr is None or not np.isfinite(corr) else bool(corr >= ip["correlation_min"] - 1e-12),
        within(t2["warm_neutral_cold_state_disagreement"], ip["state_disagreement_max"])])
    ep = tol["T3_warm_episode"]["pass"]
    if not t3["original_positive_support"] or not t3["non_event_weeks_original"]:
        t3["status"] = "证据不足"
    else:
        t3["status"] = task_status([within(t3["disagreement"], ep["state_disagreement_max"]),
            None if t3["jaccard"] is None else bool(t3["jaccard"] >= ep["jaccard_min"]),
            None if t3["f1"] is None else bool(t3["f1"] >= ep["f1_min"]),
            within(abs(sum(t3["episode_durations_original"]) - sum(t3["episode_durations_candidate"])), ep["duration_difference_max_weeks"]),
            within(t3["episode_intensity_mae_on_original_event_weeks"], ep["intensity_mae_max_degree_C"])])
    sp = tol["T4_seasonal_monitor"]["pass"]
    t4["status"] = task_status([within(t4["seasonal_anomaly_mae"], sp["mae_max_degree_C"]),
                                within(t4["seasonal_anomaly_bias"], sp["abs_bias_max_degree_C"], True)])
    return {"T1": t1, "T2": t2, "T3": t3, "T4": t4}


def main() -> None:
    registry = json.loads(REGISTRY.read_text())
    assert registry["data"]["eval_indices"] == [START, STOP]
    source, lat, lon, dates = load_original()
    mask = ocean_mask()
    assert mask.shape == (180, 360) and int(mask.sum()) == 44219
    groups = artifact_groups()
    orig_series = sup.regional_mean(source, lat, lon, (-5., 5.), (190., 240.))
    weeks = sup.iso_weeks(dates)
    clim = sup.weekly_climatology(orig_series, weeks, dates, (1991, 2020))
    orig_anom = sup.anomalies(orig_series, weeks, clim)
    eval_dates = dates[START:STOP]
    original_eval = source[START:STOP].copy()
    del source
    for method, keys in groups.items():
        assert len(keys) == (1 if method == "ST-Mark" else 20)
    sup.START, sup.STOP = START, STOP
    original_t3 = episode_details(sup.episode_metrics(orig_anom, orig_anom, dates, weeks), eval_dates)
    original_t4 = sup.seasonal_metrics(orig_anom[START:STOP], orig_anom[START:STOP], eval_dates)
    assert original_t4["complete_season_count"] == registry["tasks"]["T4_seasonal_monitor"]["complete_seasons_expected"]
    assert original_t4["seasonal_anomaly_mae"] == 0.0
    summary = {"status": "COMPLETE", "registry_id": registry["registry_id"],
        "fit_indices": [0, START], "eval_indices": [START, STOP],
        "eval_dates": [eval_dates[0].isoformat(), eval_dates[-1].isoformat()],
        "eval_weeks": STOP - START, "methods": {}, "field_block_rows": [],
        "original_support": original_t3, "original_seasons": original_t4,
        "numerical_comparison_tolerance": 1e-12,
        "baseline_scope": "1991-2020 Original climatology and weekly q90 are retrospective fixed task definitions; eval years contribute to this reference. They never fit the LSTM/POD/normalization.",
        "interpretation": "Task statuses concern the fixed evaluated support. No universal scientific-losslessness or cross-event population guarantee."}
    inputs = {str(REGISTRY.relative_to(ROOT)): sup.sha256_file(REGISTRY),
              "scripts/rp1/run_supplement_v1.py": sup.sha256_file(ROOT / "scripts/rp1/run_supplement_v1.py"),
              "scripts/rp1/evaluate_independent_confirmation_v1.py": sup.sha256_file(Path(__file__)),
              "data/processed/oisst_train_original.nc": sup.sha256_file(ROOT / "data/processed/oisst_train_original.nc"),
              "data/lsmask.nc": sup.sha256_file(ROOT / "data/lsmask.nc")}
    for method in METHODS:
        summary["methods"][method] = {}
        for key, blocks in groups[method].items():
            print(f"[rp1-science] {method}/{key}", flush=True)
            cand_series = np.empty(STOP - START)
            frows = []
            for bs, be in BLOCKS:
                halves = blocks[bs]
                fields = combine(halves)
                expected = original_eval[bs - START:be - START]
                assert fields.shape == expected.shape
                if not np.isfinite(fields[:, mask]).all():
                    raise ValueError(f"nonfinite ocean data {method}/{key}/{bs}")
                fm = sup.field_metrics(expected, fields, lat, mask)
                frows.append({"method": method, "key": key, "block_start": bs, "block_stop": be, "task": "T1", **fm})
                cand_series[bs - START:be - START] = sup.regional_mean(fields, lat, lon, (-5., 5.), (190., 240.))
                for path in halves.values():
                    rel = str(path.relative_to(ROOT))
                    if rel not in inputs:
                        inputs[rel] = sup.sha256_file(path)
            cand_full = orig_series.copy()
            cand_full[START:STOP] = cand_series
            cand_anom = sup.anomalies(cand_full, weeks, clim)
            t2 = sup.index_metrics(orig_series[START:STOP], cand_series, orig_anom[START:STOP], cand_anom[START:STOP], weeks[START:STOP])
            t3 = episode_details(sup.episode_metrics(orig_anom, cand_anom, dates, weeks), eval_dates)
            t4 = sup.seasonal_metrics(orig_anom[START:STOP], cand_anom[START:STOP], eval_dates)
            assert t4["complete_season_count"] == 27
            summary["methods"][method][key] = classify(frows, t2, t3, t4, registry["tasks"])
            summary["field_block_rows"].extend(frows)
    OUT.mkdir(parents=True, exist_ok=True)
    sup.json_dump(OUT / "per_artifact_and_block.json", summary["field_block_rows"])
    sup.json_dump(OUT / "scalar_input_manifest.json", {"test_access": False, "sha256": inputs})
    sup.json_dump(OUT / "independent_scalar_summary.json", summary)
    print(json.dumps({"status": "PASS", "eval_weeks": STOP - START, "complete_seasons": 27,
                      "output": str(OUT / "independent_scalar_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
