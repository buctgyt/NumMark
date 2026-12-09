#!/usr/bin/env python3
"""Report-only renderer for the completed v1.44 MatchedNoise controls."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/rq2_matched_control_v1.44'
PREV = ROOT / 'results/rq2_v1.43'
DOC = ROOT / 'docs/RQ2_Matched_Control_v1.44.md'
METHODS = ['AK', 'SRP-WM', 'ST-Mark', 'HGW-OISST-adapted']


def f(x, digits=6):
    if x is None:
        return 'N/A'
    x = float(x)
    return f'{x:.{digits}g}' if abs(x) >= 1e-3 else f'{x:.{digits}e}'


def ci(v):
    if not v.get('ci95'):
        return 'N/A'
    return f'{f(v["ci95"][0])} to {f(v["ci95"][1])}'


def cell(v):
    return f'{f(v["mean"])} [{ci(v)}]'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                       '|' + '|'.join(['---'] * len(headers)) + '|'] +
                      ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows])


def main():
    s = json.loads((OUT / 'summary.json').read_text())
    old = json.loads((PREV / 'summary.json').read_text())

    primary = []
    for m in METHODS:
        w = old['methods'][m]['full_support_primary']
        n = s['noise'][m]['full_primary']
        d = s['watermark_minus_noise'][m]['full_primary']
        wt = old['methods'][m]['temporal_primary']['spectrum_distance']
        nt = s['noise'][m]['temporal_primary']['spectrum_distance']
        dt = s['watermark_minus_noise'][m]['temporal_primary']['spectrum_distance']
        primary.append([m, cell(w['projection_distance_300']), cell(n['projection_distance_300']), cell(d['projection_distance_300']),
                        cell(w['singular_value_deviation_300']), cell(n['singular_value_deviation_300']), cell(d['singular_value_deviation_300']),
                        cell(wt), cell(nt), cell(dt)])

    secondary = []
    for m in METHODS:
        w = old['methods'][m]['full_support_secondary']; n = s['noise'][m]['full_secondary']; d = s['watermark_minus_noise'][m]['full_secondary']
        secondary.append([m, f'{f(w["cpqr_overlap_100"]["mean"],5)} / {f(w["cpqr_jaccard_100"]["mean"],5)}',
                          f'{f(n["cpqr_overlap_100"]["mean"],5)} / {f(n["cpqr_jaccard_100"]["mean"],5)}',
                          f'{f(d["cpqr_overlap_100"]["mean"],5)} / {f(d["cpqr_jaccard_100"]["mean"],5)}',
                          f(w['histogram_tv']['mean']), f(n['histogram_tv']['mean']), f(d['histogram_tv']['mean']),
                          f(w['monthly_climatology_rmse']['mean']), f(n['monthly_climatology_rmse']['mean']), f(d['monthly_climatology_rmse']['mean'])])

    matching = []
    for m in METHODS:
        v = s['matching'][m]
        matching.append([m, f'{v["global_pass_n"]}/{v["scheduled_n"]}', f'{v["partition_pass_n"]}/{v["partition_scheduled_n"]}',
                         f(v['max_global_absolute_error']), f(v['max_partition_absolute_error']), f(v['max_partition_relative_error']),
                         f'{v["target_global_rmse_range"][0]:.9f}–{v["target_global_rmse_range"][1]:.9f}', v['zero_target_partitions']])

    heterogeneity = []
    for m in METHODS:
        v = s['watermark_minus_noise'][m]['temporal_primary']['spectrum_distance']
        heterogeneity.append([m, f(v['mean']), f(v['block_mean_min']), f(v['block_mean_max']), f(v['block_mean_range']), v['valid_n']])

    level = []
    old_cells = json.loads((PREV / 'cell_index.json').read_text())['cells']
    for m in METHODS:
        wc = [r for r in old_cells if r['method'] == m]
        nc = [json.loads(p.read_text()) for p in (OUT / 'controls' / m).glob('*/analysis.json')]
        wvals = {k: [r['full']['level1'][k] for r in wc] for k in ['rmse', 'mae']}
        nvals = {k: [r['full']['level1'][k] for r in nc] for k in ['rmse', 'mae']}
        level.append([m, f(sum(wvals['rmse']) / len(wvals['rmse'])), f(sum(nvals['rmse']) / len(nvals['rmse'])),
                      f(sum(wvals['rmse'][i] - nvals['rmse'][i] for i in range(len(wc))) / len(wc)),
                      f(sum(wvals['mae']) / len(wvals['mae'])), f(sum(nvals['mae']) / len(nvals['mae'])),
                      f(sum(wvals['mae'][i] - nvals['mae'][i] for i in range(len(wc))) / len(wc))])

    text = f'''# OceanWaterBench RQ2 Matched Distortion Control v1.44

## Material passport

- **Status:** `{s['status']}`
- **Purpose:** test whether a representation change seen after watermarking is larger than the change from a random perturbation with the same observed Level-1 RMSE.
- **Watermark inputs:** v1.42 long-support artifacts and v1.43 endpoint outputs, read-only.
- **Controls:** 80 physical float64 MatchedNoise artifacts, 20 key streams per method.
- **Forbidden stages:** embedding, detector, RQ3, RQ4, LSTM, Test reads; none executed.

The matched-control execution is closed for the observed per-method/key and per-window comparison. The broader cross-method RQ2 hypothesis remains open because common development RMSE-stratum assignments are still absent. This extension supplies and executes the MatchedNoise design, closing the candidate-versus-same-distortion control gap without claiming cross-method equal-fidelity equivalence.

## Frozen control design

Noise is sampled from standard normal draws conditional on `|z| ≤ 6` using PCG64 and root seed `202610020144`; each key position and global partition start has a deterministic SeedSequence. The same random direction is shared across methods for a key/partition. For target RMSE `r`, the generated perturbation is `r z / sqrt(mean(z²))`. The perturbation is applied in physical °C to ocean SST only; land, mask, coordinates, PK ordering, missing values, and Test are untouched. There is no demeaning, clipping, repacking, seed retry, or post-hoc adjustment.

Matching requires both absolute error ≤ `1e-10 °C` and relative error ≤ `1e-6`. It is checked for the full 1,670-week support and for each of the 32 split-contained 52-week windows plus the six-week development remainder. The remainder is included for full-support RMSE balance but remains N/A for the 52-week spectrum endpoint.

Design lock: [control_design_lock.json](../results/rq2_matched_control_v1.44/control_design_lock.json), SHA256 `{s['control_design_sha256']}`.

## Matching accuracy

{table(['method','global RMSE pass','partition pass','max global abs error','max partition abs error','max partition relative error','target RMSE range (°C)','zero-target partitions'], matching)}

All 80 global matches and all 660 method×key×partition matches passed. HGW has 40 zero-target partitions; the frozen rule therefore produces exact zero noise in those partitions. This is reported as a consequence of the observed target distribution, not treated as a failed or retuned draw.

## Primary representation comparison

Each cell is `mean [95% bootstrap CI]`. Watermark and control rows use the same full support and key/bootstrap framework as v1.43. The final column in each endpoint family is the paired `Watermark − MatchedNoise` contrast; no composite score is formed.

{table(['method','W projection r=300','N projection r=300','W−N projection','W D_sv r=300','N D_sv r=300','W−N D_sv','W spectrum','N spectrum','W−N spectrum'], primary)}

The spatial projection and singular-value endpoints use the full 44,219-ocean-point × 1,670-week support. Spectrum uses 32 whole 52-week windows with split provenance. Principal-angle median and maximum are retained in `summary.json`; they are not used to replace the frozen projection endpoint.

## Secondary diagnostics

{table(['method','W CPQR overlap/Jaccard','N CPQR overlap/Jaccard','W−N CPQR','W histogram TV','N histogram TV','W−N histogram TV','W climatology RMSE','N climatology RMSE','W−N climatology RMSE'], secondary)}

The full secondary set includes CEV at ranks 20/100/300, singular-value curves, CPQR rank 100, histogram TV, monthly climatology, and ACF lags 1/4/13/26. Values and intervals are in `summary.json`; paired cells are in [paired_endpoints.csv](../results/rq2_matched_control_v1.44/paired_endpoints.csv).

## Block heterogeneity

{table(['method','W−N spectrum mean','minimum block mean','maximum block mean','block mean range','valid key×window cells'], heterogeneity)}

Window units remain whole 52-week blocks. The six-week remainder contributes no spectrum cell. Validation and confirmation each contain one 52-week block, so their block-level estimates remain descriptive.

## Level-1 matching context

{table(['method','W RMSE','N RMSE','W−N RMSE','W MAE','N MAE','W−N MAE'], level)}

RMSE is matched by construction. MAE, bias, maximum delta, and the distribution of perturbations are diagnostics and are not forced to match.

## Integrity and completion

- `input_integrity.json`: **PASS**; 1,051 tracked hashes including v1.43 artifacts, source, mask, protocol, and metric code; `changed_paths=[]`; all generated control hashes remained unchanged.
- 80/80 controls valid; 0 invalid cells; 80 explicit spectrum-remainder N/A cells.
- Runtime: `{s['runtime']['runtime_seconds']:.1f}` seconds; control artifacts occupy about 65 GB.
- No candidate artifact was rewritten. No watermark semantics or RQ2 metric implementation was changed.

**Matched hypothesis decision:** **CLOSED for the observed per-method/key/window Watermark-versus-same-distortion control.** The paired contrasts quantify representation differences beyond the matched random perturbation. The full original RQ2 claim remains **NOT CLOSED** until common development-frozen RMSE strata are supplied; no post-hoc cross-method matching was introduced.
'''
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print(DOC)


if __name__ == '__main__':
    main()
