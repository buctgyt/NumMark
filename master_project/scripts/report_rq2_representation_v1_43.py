#!/usr/bin/env python3
"""Render the locked v1.43 RQ2 execution into tables and figures.

This report-only step reads v1.43 JSON/CSV outputs.  It does not read Test,
embed, detect, refit, alter artifacts, or recompute endpoint values.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # Figures are optional report artifacts.
    plt = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rq2_v1.43"
DOC = ROOT / "docs/RQ2_Representation_v1.43.md"
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]


def fmt(x, digits=6):
    if x is None:
        return "N/A"
    if abs(float(x)) >= 1e-3:
        return f"{float(x):.{digits}g}"
    return f"{float(x):.{digits}e}"


def ci(v, digits=6):
    if v.get("ci95") is None:
        return "N/A"
    a, b = v["ci95"]
    return f"{fmt(a, digits)} to {fmt(b, digits)}"


def write_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(x) for x in row) + " |" for row in rows)
    return "\n".join(out)


def read_summary():
    return json.loads((OUT / "summary.json").read_text())


def plot_primary(summary):
    if plt is None:
        return
    names = METHODS
    specs = [
        ("projection_distance_300", "rank-300 projection distance", "projection_distance_300.png"),
        ("singular_value_deviation_300", "rank-300 singular-value deviation", "singular_value_deviation_300.png"),
        ("spectrum_distance", "52-week spectrum distance", "spectrum_distance.png"),
    ]
    for metric, title, filename in specs:
        vals, lo, hi = [], [], []
        for m in names:
            v = (summary["methods"][m]["full_support_primary"] if metric != "spectrum_distance"
                 else summary["methods"][m]["temporal_primary"])[metric]
            vals.append(v["mean"])
            lo.append(v["mean"] - v["ci95"][0] if v["ci95"] else 0)
            hi.append(v["ci95"][1] - v["mean"] if v["ci95"] else 0)
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.errorbar(np.arange(len(names)), vals, yerr=[lo, hi], fmt="o", capsize=4, color="#195c8a")
        ax.set_xticks(np.arange(len(names)), names, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel("value")
        ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=180)
        plt.close(fig)


def plot_curves():
    if plt is None:
        return
    original = json.loads((OUT / "original_fit.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(np.arange(1, 301), original["singular_values"][:300], label="Original", lw=2, color="black")
    for m in METHODS:
        p = OUT / "branches" / m / "embed_001" / "analysis.json"
        d = json.loads(p.read_text())
        ax.plot(np.arange(1, 301), d["full"]["curves"]["candidate_singular_values"][:300], label=m)
    ax.set_yscale("log")
    ax.set_xlabel("mode")
    ax.set_ylabel("singular value (log scale)")
    ax.set_title("Long-support singular-value curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "singular_value_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(np.arange(1, 301), original["cev"][:300], label="Original", lw=2, color="black")
    for m in METHODS:
        d = json.loads((OUT / "branches" / m / "embed_001" / "analysis.json").read_text())
        ax.plot(np.arange(1, 301), d["full"]["curves"]["candidate_cev"][:300], label=m)
    ax.set_xlabel("mode")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("Long-support CEV curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "cev_curves.png", dpi=180)
    plt.close(fig)


def plot_blocks(summary):
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for m in METHODS:
        b = summary["methods"][m]["temporal_primary"]["spectrum_distance"]["block_heterogeneity"]
        keys = list(b)
        ax.plot(np.arange(len(keys)), [b[k]["mean"] for k in keys], marker=".", ms=3, label=m)
    ax.set_xlabel("52-week window in chronological order")
    ax.set_ylabel("spectrum distance")
    ax.set_title("Temporal block heterogeneity (window means)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "spectrum_block_heterogeneity.png", dpi=180)
    plt.close(fig)


def make_doc(summary):
    methods = summary["methods"]
    primary_rows = []
    for m in METHODS:
        p = methods[m]["full_support_primary"]
        t = methods[m]["temporal_primary"]["spectrum_distance"]
        primary_rows.append([
            m,
            f"{fmt(p['projection_distance_300']['mean'])} [{ci(p['projection_distance_300'])}]",
            f"{fmt(p['principal_angle_median_deg']['mean'])}°",
            f"{fmt(p['principal_angle_max_deg']['mean'])}°",
            f"{fmt(p['singular_value_deviation_300']['mean'])} [{ci(p['singular_value_deviation_300'])}]",
            f"{fmt(t['mean'])} [{ci(t)}]",
        ])
    secondary_rows = []
    for m in METHODS:
        s = methods[m]["full_support_secondary"]
        secondary_rows.append([
            m,
            fmt(s["cev_delta_20"]["mean"]), fmt(s["cev_delta_100"]["mean"]), fmt(s["cev_delta_300"]["mean"]),
            f"{fmt(s['cpqr_overlap_100']['mean'], 5)} / {fmt(s['cpqr_jaccard_100']['mean'], 5)}",
            fmt(s["histogram_tv"]["mean"]), fmt(s["monthly_climatology_rmse"]["mean"]), fmt(s["acf_1_delta_rmse"]["mean"]),
        ])
    level_rows = []
    for m in METHODS:
        l = methods[m]["level1"]
        level_rows.append([m, fmt(l["rmse"]["mean"]), ci(l["rmse"]), fmt(l["mae"]["mean"]), fmt(l["bias"]["mean"]), fmt(l["max_delta"]["mean"])])

    blocks = []
    for m in METHODS:
        v = methods[m]["temporal_primary"]["spectrum_distance"]
        blocks.append([m, fmt(v["mean"]), fmt(v["block_mean_min"]), fmt(v["block_mean_max"]), fmt(v["block_mean_range"]), v["valid_n"]])

    text = fr"""# OceanWaterBench RQ2 Representation Analysis v1.43

**Execution status.** The requested representation endpoints completed on the locked long-support artifacts. The execution is read-only with respect to v1.42 artifacts: no embedding, detection, key change, host-block change, RQ3/RQ4, LSTM, or Test read occurred. The result is `REQUESTED_ENDPOINTS_COMPLETE_MATCHED_CONTRASTS_NOT_AVAILABLE`; `rq2_complete` remains `false` because the v1.22 matched-RMSE/MatchedNoise controls and pre-registered strata assignments were not supplied.

## Frozen analysis units

The source is the non-Test train-release (global time indices 0–1669; 1,670 weekly records) with the locked OISST ocean mask and PK ordering. Spatial/energy endpoints use one complete ocean × time support unit (44,219 ocean points × 1,670 weeks). Temporal endpoints use 32 split-contained 52-week windows: 30 development, 1 validation, and 1 confirmation. The final six development weeks (indices 1560–1565) are recorded as N/A because they cannot form a 52-week spectrum window. These windows are not reused as rank-300 spatial replicates.

The four methods have 20 logical key cells each (80 scheduled cells). There are 61 unique value artifacts: AK 20, SRP-WM 20, ST-Mark 1 native artifact with 20 wrapper aliases, and HGW-OISST-adapted 20. All 80 cells are valid; each method has 640 valid temporal cells (20 keys × 32 windows) and 80 explicit remainder N/A cells.

## Primary endpoints

The principal-angle median and maximum are reported alongside the frozen primary rotation-invariant projection distance. Full-support confidence intervals are 10,000-seed key-cluster bootstrap intervals conditional on the single locked support domain. ST-Mark's interval is degenerate because its 20 wrappers refer to one native artifact; it is not evidence from 20 independent native keys. Spectrum intervals resample paired keys and whole 52-week windows within split strata.

{write_table(['method','projection distance r=300 (mean [95% CI])','principal-angle median (°)','principal-angle max (°)','singular-value deviation r=300 (mean [95% CI])','frozen spectrum distance (mean [95% CI])'], primary_rows)}

Principal angles use independently fitted rank-300 bases; the projection distance is \(\\lVert U_W-U_O(U_O^TU_W)\\rVert_F/\\sqrt{{300}}\). Singular-value deviation is the frozen normalized \(0.5\\sum|s_W/\\sum s_W-s_O/\\sum s_O|\). Spectrum distance is total variation between one-sided positive-frequency power pooled over ocean points after per-point demeaning and a symmetric Hann window.

## Secondary diagnostics

The following are descriptive diagnostics; no composite score or metric-count ranking is formed. CEV entries are candidate minus Original. CPQR is overlap / Jaccard for the first 100 pivoted sensors from the rank-300 basis. ACF uses lags 1, 4, 13, and 26; the table shows lag 1. Full values and all lags are in `summary.json` and `endpoint_cells.csv`.

{write_table(['method','ΔCEV20','ΔCEV100','ΔCEV300','CPQR overlap / Jaccard (r=100)','histogram TV','monthly climatology RMSE','ACF lag-1 Δ RMSE'], secondary_rows)}

{('Singular-value and CEV curves are in [singular_value_curves.png](../results/rq2_v1.43/singular_value_curves.png) and [cev_curves.png](../results/rq2_v1.43/cev_curves.png). Window means and split heterogeneity are in [spectrum_block_heterogeneity.png](../results/rq2_v1.43/spectrum_block_heterogeneity.png).' if plt is not None else 'The execution environment did not provide a plotting library; the complete curve arrays and block means remain in `summary.json` and `endpoint_cells.csv` for plotting without changing the locked analysis.')}

## Block heterogeneity

{write_table(['method','all-window mean','minimum window mean','maximum window mean','range','valid windows × keys'], blocks)}

The 32-window means are retained by split and block in `summary.json`; development, validation, and confirmation means are not pooled into an unlabelled iid sample. Validation and confirmation each contain one window, so their block-level estimates are descriptive.

## Level-1 distortion alongside representation

This table is a paired descriptive reference, not a matched-distortion comparison. No RMSE-stratum or MatchedNoise control was available in the frozen inputs, so it does not support a claim that representation endpoints are compared at equal RMSE.

{write_table(['method','RMSE (°C)','RMSE 95% CI','MAE (°C)','bias (°C)','max absolute delta (°C)'], level_rows)}

The observed Level-1 values are read from the same full support as the representation endpoints. They should be interpreted jointly with the primary endpoint table, not converted into a composite preservation score.

## Reproducibility and integrity

- v1.41 support manifest SHA256: `9e1d057315eb0ecf015a9c06b199bc98b4f32553883ee764290e8bbd6eacb337`.
- Original source is `data/processed/oisst_train_original.nc`; Test was not read. The execution lock records source, mask, method/key panel, metric formulas, bootstrap seed `20260929`, 10,000 resamples, and environment.
- `input_integrity.json`: **PASS**, 918 tracked/protected files, `changed_paths=[]`.
- `summary.json`: 80 scheduled, 80 analyzed, 0 invalid, 32 valid spectrum windows, and 80 explicit six-week-remainder N/A cells.
- Per-cell values and N/A reasons: [endpoint_cells.csv](../results/rq2_v1.43/endpoint_cells.csv). Full curves and fit provenance are under `results/rq2_v1.43/branches/`.

## Completion boundary

The requested endpoint execution is complete and the output is suitable for review of the locked representation diagnostics. The full RQ2 hypothesis is not closed: the protocol requires a pre-registered matched-RMSE/MatchedNoise design that is absent from the supplied artifacts. No post hoc matching or threshold was introduced.
"""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)


def main():
    summary = read_summary()
    plot_primary(summary)
    plot_curves()
    plot_blocks(summary)
    make_doc(summary)
    print(DOC)


if __name__ == "__main__":
    main()
