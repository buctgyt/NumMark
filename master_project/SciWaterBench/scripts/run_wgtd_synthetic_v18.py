"""Synthetic-only validation; no OISST imports, training, attacks or budget search."""
import csv
import hashlib
import json
import platform
import sys
import time
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from owb.wgtd_synthetic import (synthetic_host,embed,detect,green_list,block_summaries,
    bootstrap_scores,save_field,load_field)


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def csv_rows(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summary(values):
    x=np.asarray(values)
    return {k:float(v) for k,v in zip(('mean','std','min','median','p95','p99','max'),
           (x.mean(),x.std(ddof=1),x.min(),np.median(x),np.quantile(x,.95),np.quantile(x,.99),x.max()))}


def main():
    start=time.monotonic()
    out=ROOT/'results/wgtd_v1.8'
    out.mkdir(exist_ok=False)  # Never overwrite a previous run.
    source=ROOT/'configs/wgtd_synthetic_v1.8.json'
    cfg=json.loads(source.read_text())
    write_json(out/'preregistered_config.json',cfg)
    paths=[source,Path(__file__),ROOT/'owb/wgtd_synthetic.py',ROOT/'tests/test_wgtd_synthetic.py']
    paths+=sorted((ROOT/'docs').glob('WGTD_OISST_*v1.7.md'))
    write_json(out/'prerun_manifest.json',{'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'data_access':'synthetic only; no OISST dataset opened'})
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_wgtd_synthetic.py')
    with (out/'tests.txt').open('w') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    if not result.wasSuccessful():
        write_json(out/'status.json',{'status':'SYNTHETIC_FAILURE','failure_category':'UNIT_TEST_FAILURE'})
        raise SystemExit('Unit tests failed; validation not run. See tests.txt')
    key=bytes.fromhex(cfg['development_key_hex'])
    original=synthetic_host(cfg['development_host_seed'])
    save_field(out/'development_original.npz',original)
    write_json(out/'green_list.json',green_list(key).tolist())
    # Fit on development ORIGINAL only, before any watermarked field generation.
    h,n,meta=block_summaries(original,key)
    np.savez_compressed(out/'development_blocks.npz',hits=h,counts=n,metadata=np.array(meta))
    calibration=[]
    for seed in cfg['bootstrap_seeds']:
        scores,strata=bootstrap_scores(h,n,seed,cfg['bootstrap_replicates'])
        threshold=float(np.quantile(scores,cfg['quantile'],method=cfg['quantile_method']))
        np.savez_compressed(out/f'bootstrap_{seed}.npz',scores=scores,stratum_scores=strata)
        calibration.append({'seed':seed,'threshold':threshold,'bootstrap_tail_fraction':float(np.mean(scores>threshold)),**summary(scores)})
    threshold=calibration[0]['threshold']
    write_json(out/'frozen_threshold.json',{'threshold':threshold,'seed':cfg['canonical_bootstrap_seed'],
        'source':'development original block bootstrap only','rule':'score > threshold','frozen_before_evaluation':True})
    csv_rows(out/'calibration.csv',calibration)
    marked=embed(original,key)
    save_field(out/'development_watermarked.npz',marked)
    np.testing.assert_array_equal(marked.sst,load_field(out/'development_watermarked.npz').sst)
    eval_rows=[];stratum_rows=[];distortions=[]
    for seed in range(cfg['independent_evaluation_host_seeds'][0],cfg['independent_evaluation_host_seeds'][1]+1):
        null=synthetic_host(seed);positive=embed(null,key)
        for label,host in [('original_null',null),('positive',positive)]:
            d=detect(host,key,threshold)
            eval_rows.append({'seed':seed,'class':label,'score':d['score'],'accept':d['accept'],'green_count':d['green_count'],'valid_count':d['valid_count']})
            for s in range(36):
                stratum_rows.append({'seed':seed,'class':label,'stratum':s,'score':d['stratum_scores'][s],'count':d['stratum_counts'][s]})
        delta=(positive.sst[:,null.mask].astype(np.int64)-null.sst[:,null.mask].astype(np.int64))*.01
        distortions.append({'seed':seed,'modified_fraction':float(np.mean(delta!=0)),'rmse_C':float(np.sqrt(np.mean(delta**2))),
            'mae_C':float(np.mean(np.abs(delta))),'max_abs_C':float(np.max(np.abs(delta))),'bias_C':float(delta.mean()),'erasures':0,'ties':0})
    csv_rows(out/'detection_scores.csv',eval_rows);csv_rows(out/'stratum_scores.csv',stratum_rows);csv_rows(out/'embedding_metrics.csv',distortions)
    nulls=[r['score'] for r in eval_rows if r['class']=='original_null'];pos=[r['score'] for r in eval_rows if r['class']=='positive']
    tpr=float(np.mean(np.array(pos)>threshold));fpr=float(np.mean(np.array(nulls)>threshold))
    q=original.sst[:,original.mask]
    host_info={'shape':list(original.sst.shape),'ocean_points':int(original.mask.sum()),'valid_count':int(q.size),
        'min_C':float(q.min()*.01),'max_C':float(q.max()*.01),'unique_values':int(len(np.unique(q))),
        'duplicate_ratio':float(1-len(np.unique(q))/q.size),'lag1_correlation':float(np.corrcoef(q[:-1].ravel(),q[1:].ravel())[0,1]),'blocks':len(meta)}
    write_json(out/'host_summary.json',host_info)
    span=max(r['threshold'] for r in calibration)-min(r['threshold'] for r in calibration)
    original_result=detect(original,key,threshold)
    passed=(tpr==1 and min(pos)==1 and max(nulls)<min(pos) and not original_result['accept'])
    status={'status':'READY_FOR_OISST_SMOKE' if passed else 'SYNTHETIC_FAILURE',
        'failure_category':None if passed else 'FUNCTIONAL_OR_NULL_SEPARATION_FAILURE',
        'unit_tests_passed':result.testsRun,'threshold':threshold,'TPR':tpr,'synthetic_null_FPR':fpr,
        'n_independent_synthetic_hosts':len(nulls),'canonical_original':original_result,
        'positive_distribution':summary(pos),'null_distribution':summary(nulls),
        'threshold_range':span,'threshold_MC_stable':bool(span<=cfg['stability_tolerance_score']),
        'mean_modified_fraction':float(np.mean([r['modified_fraction'] for r in distortions])),
        'mean_RMSE_C':float(np.mean([r['rmse_C'] for r in distortions])),
        'max_abs_C':max(r['max_abs_C'] for r in distortions),'elapsed_seconds':time.monotonic()-start,
        'limitations':['Synthetic model only','Shared calibration archive: bootstrap seed stability is only Monte Carlo stability',
            'No OISST FPR guarantee','No Equal Distortion match claimed','Only 100 independent null hosts; 1% FPR is not certified']}
    write_json(out/'status.json',status)
    report=f'''# WGTD Synthetic Validation v1.8

## Material Passport
- Stage: synthetic implementation and validation only.
- Fidelity: WGTD-OISST-adapted; not Native WGTD guarantee.
- Input: frozen v1.7 and user-approved v1.8 synthetic-only profile.
- Status: **{status['status']}**.
- No OISST files read, no downstream/LSTM/attacks/Core ranking; v1.7 unchanged.

## Pre-registration and scope
v1.7 did not fix interval count, keyed selection, quantile convention, or cross-month block handling.
The user explicitly approved the synthetic-only profile before execution. Its exact configuration,
source checksums and environment are in `results/wgtd_v1.8/preregistered_config.json` and
`prerun_manifest.json`. No settings were selected from detection results.

## Executable mapping and detector
For q∈Int16 excluding fill=-32768: i=floor(q/100), r=q−100i.
There are 100 half-open intervals [j/100,(j+1)/100), paired as (2k,2k+1).
HMAC-SHA256 determines one green cent per pair; one list is shared by all 36 strata.
Embedding sets q′=100i+2floor(r/2)+g[floor(r/2)]. Green inputs remain unchanged.
Each red interval has exactly one representable green target; no random jitter, quantization tie or
empty target arises for this profile. Overflow/fill targets raise errors, never silently clip.
Negative values use floor division. Integer remainder arithmetic is exact; floating r/100 is not
claimed to be exactly representable in binary. Scale=0.01, offset=0 are synthetic metadata.
This is not reversible and carries ownership presence rather than a payload.
Detector inputs are candidate field, key and frozen threshold only. The score is the valid-count
weighted green proportion; 36 per-stratum scores are retained. Accept iff score>T.

## Synthetic host and immutable fields
104 weekly snapshots; 5° cells grouped into 10° tiles. Latitude-dependent means, a seasonal cycle,
and shared 8-week/tile integer effects generate correlated, duplicated cent values.
The model is a controlled fixture, not an empirical fit to OISST. Its sample calendar is 2000–2001;
the v1.7 OISST development/confirmation year split is not executed or redefined.
Host shape={host_info['shape']}; ocean points={host_info['ocean_points']};
duplicate ratio={host_info['duplicate_ratio']:.6f}; temporal lag-1 correlation={host_info['lag1_correlation']:.6f}.
Time, lat, lon, mask and land fill preservation and no in-place modification are unit tested.

## Null calibration
Canonical development host seed=18001. Whole nonoverlapping 8-week×10°×10° blocks are resampled,
with all values and original month/latitude labels retained. Sufficient green/count summaries are
mathematically equivalent to resampling complete arrays. No individual-cell bootstrap is used.
Cross-month blocks stay intact; no claim is made to preserve correlations across block boundaries.
All blocks are sampled with replacement, so realized stratum counts may vary; weighted scores use
the realized valid counts, matching the native membership proportion.
2000 replicates per registered bootstrap seed. Only seed 18010 determines the canonical threshold;
the other four assess Monte Carlo variation and never replace it.
T=empirical 99th percentile, method=higher: **{threshold:.8f}**.
Development tail fraction={calibration[0]['bootstrap_tail_fraction']:.4f} (calibration fit, not validation).
Threshold span over five runs={span:.8f}; engineering MC stability (span≤0.005):
**{status['threshold_MC_stable']}**. This does not establish stability across hosts or OISST regimes.

## Frozen-threshold synthetic evaluation
100 independently generated null fields (seeds 18100…18199) and their paired watermarked positives.
Calibration never uses these fields or positive scores. They share the predeclared generator/key.
TPR={tpr:.4f}; null FPR={fpr:.4f}.
Positive scores: {json.dumps(status['positive_distribution'])}
Null scores: {json.dumps(status['null_distribution'])}
Canonical unwatermarked development field score={original_result['score']:.8f},
accept={original_result['accept']}.
Independent synthetic field generation measures fixture-specific error; bootstrap replicates are
not independent scientific datasets and are not counted as FPR validation trials.
Only 100 null fields were tested: approximately 1% false-positive control is not certified.

## Embedding and tests
Passed {result.testsRun} tests; see tests.txt. Exhaustive valid-Int16 mapping, cent boundaries,
negative/zero inputs, known green/red carriers, repeatability, mask/metadata, serialization,
block conservation, score arithmetic and threshold ties are covered.
Mean modified fraction={status['mean_modified_fraction']:.6f};
mean RMSE={status['mean_RMSE_C']:.8f} °C; maximum change={status['max_abs_C']:.8f} °C.
This discrete cent profile does NOT match the 0.001°C operating budget; no budget search was run.
No claim of preserved scientific utility follows from synthetic recovery.

## Decision and reproducibility
Functional gate: tests pass, positives all green and accepted, canonical original rejected,
and independent null scores below positive scores. FPR and calibration stability are reported
without post-hoc tuning. Result: **{status['status']}**.
This is permission for a later OISST smoke proposal, not an executed OISST stage or Core readiness.
Run from project root: `.venv/bin/python SciWaterBench/scripts/run_wgtd_synthetic_v18.py`.
Runner refuses to overwrite existing results; reruns require an explicitly fresh output directory.
All evaluation seeds, scores, per-stratum counts, distortions, original/marked development arrays,
green lists and bootstrap samples are saved under `results/wgtd_v1.8/`.
'''
    report_path=ROOT/'docs/WGTD_Synthetic_Validation_v1.8.md'
    with report_path.open('x') as f: f.write(report)
    print(json.dumps(status,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
