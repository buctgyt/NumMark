#!/usr/bin/env python3
"""Supplement missing PSL uncertainty with individually verified official records.

Never changes an embedding, saved metric, selected configuration or threshold.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
import gzip
from pathlib import Path
import urllib.request
import numpy as np
from scipy.io import FortranFile
import grouped_budget_v13 as g

OUT=g.OUT/'weekly2022_uncertainty'


def records(raw):
    offset=0;out=[]
    for dtype in ['>i4','>f4','>f4']:
        size=int.from_bytes(raw[offset:offset+4],'big')
        assert raw[offset:offset+4]==raw[offset+4+size:offset+8+size]
        out.append(np.frombuffer(raw[offset+4:offset+4+size],dtype=dtype));offset+=size+8
    return out


def run():
    s=g.load_state('weekly_2022');OUT.mkdir(parents=True,exist_ok=True)
    sources=[g.ROOT/'data/sst.wkmean.1990-present.nc',g.core.V9/'weekly/sources/err.complete.nc',g.core.V9/'weekly/sources/guess-oi.stat',Path(__file__),g.OUT/'selection.json']
    plan=dict(created_utc=g.base.now(),rule='Only previously missing cells; exact binary weekly date, latitude orientation and per-cell SST agreement <.01001C; normalized error in[0,1]; original valid sigma unchanged',
        provenance='Official NCEP CPC OI.v2 weekly binary record; same recovery rule as historical v9',post_evaluation_supplement=True,
        unchanged='all saved candidates, parameters, selection, detection thresholds, negative controls and scientific/model results',
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in sources})
    if (OUT/'plan.json').exists():
        for path,h in g.read(OUT/'plan.json')['source_sha256'].items():assert g.sha(g.ROOT/path)==h
    else:g.dump(OUT/'plan.json',plan)
    def fetch(day):
        name=f'oisst.{day+timedelta(days=3):%Y%m%d}.gz';url='https://ftp.cpc.ncep.noaa.gov/precip/PORT/sst/oisst_v2/'+name
        path=OUT/'sources'/name;path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with urllib.request.urlopen(url,timeout=45) as r:raw=r.read()
            assert raw[:2]==b'\x1f\x8b';path.write_bytes(raw)
        head,sst,error=records(gzip.decompress(path.read_bytes()))
        assert date(*map(int,head[:3]))==day and date(*map(int,head[3:6]))==day+timedelta(days=6)
        return sst.reshape(180,360)[::-1].ravel()[s['c']['indices']],error.reshape(180,360)[::-1].ravel()[s['c']['indices']],dict(url=url,path=str(path.relative_to(g.ROOT)),sha256=g.sha(path))
    days=[date.fromisoformat(str(d)) for d in s['dates']]
    with ThreadPoolExecutor(max_workers=4) as pool:data=list(pool.map(fetch,days))
    rawsst=np.stack([d[0] for d in data]).T.astype(float);error=np.stack([d[1] for d in data]).T.astype(float)
    diff=abs(rawsst-s['q'].astype(float)*s['scale']);missing=~np.isfinite(s['sigma'])
    valid=np.isfinite(error)&(error>=0)&(error<=1);recover=missing&valid&(diff<.01001)
    with FortranFile(g.core.V9/'weekly/sources/guess-oi.stat','r',header_dtype='>u4') as f:
        header=f.read_record('u1').tobytes().decode().strip();assert header=='fg stand deviation'
        fg=f.read_reals('>f4').astype(float).reshape(180,360)[::-1].ravel()[s['c']['indices']]
    sigma=s['sigma'].copy();estimate=np.sqrt(np.maximum(error,0))*fg[:,None];sigma[recover]=estimate[recover]
    np.testing.assert_array_equal(sigma[~missing],s['sigma'][~missing])
    np.savez_compressed(OUT/'verified_error.npz',sigma_C=sigma,recovered=recover,binary_normalized_error=error,SST_difference_C=diff)
    rows=[]
    for p in sorted((g.OUT/'runs/weekly_2022').glob('*/r*/metrics.json')):
        r=g.read(p);z=g.base.load_candidate(p.parent,s['q']);changed=z!=s['q'];delta=abs(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale']
        unknown=int(np.count_nonzero(changed&~np.isfinite(sigma)));exceeded=int(np.count_nonzero(changed&np.isfinite(sigma)&(delta>=sigma)))
        constraints=not(unknown or exceeded or r['invalid_range'])
        gate=bool(constraints and r['detected'] and not r['correct_Original_accept'] and not r['null_accepted'])
        rows.append(dict(dataset='weekly_2022',point=r['point'],method=r['method'],repeat=r['repeat'],original_metrics_sha256=g.sha(p),
            initial_missing=r['missing_uncertainty_modified'],initial_violations=r['uncertainty_violations'],initial_gate=r['observed_gate'],
            missing_uncertainty_modified=unknown,uncertainty_violations=exceeded,input_constraints_met=constraints,observed_gate=gate,
            constraint_status='not_met' if exceeded or r['invalid_range'] else 'insufficient' if unknown else 'met'))
    g.write_csv(OUT/'effective_constraints.csv',rows);g.dump(OUT/'effective_constraints.json',rows)
    result=dict(status='VERIFIED_OFFICIAL_SUPPLEMENT',weeks=52,sources=[d[2] for d in data],previous_missing=int(missing.sum()),recovered=int(recover.sum()),remaining_missing=int(np.count_nonzero(~np.isfinite(sigma))),
        all_SST_max_difference_C=float(diff.max()),recovered_SST_max_difference_C=float(diff[recover].max()) if recover.any() else None,
        recovered_error_values=np.unique(error[recover]).tolist(),initial_gate=sum(r['initial_gate'] for r in rows),effective_gate=sum(r['observed_gate'] for r in rows),
        verified_error_sha256=g.sha(OUT/'verified_error.npz'),effective_constraints_sha256=g.sha(OUT/'effective_constraints.json'),script_sha256=g.sha(__file__))
    g.dump(OUT/'summary.json',result);print({k:v for k,v in result.items() if k!='sources'},flush=True)


if __name__=='__main__':run()
