"""Restore missing field statistics and extract paired OISST event outputs.

Uses frozen artifacts and the original field-statistics implementation only.
No embedding, detection, fitting, prediction, or attacks.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as st

OUT=ROOT/'reports/rp1_experiment2_completion_v1'

def write(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def restore_statistics():
    cfg=st.read(st.CFG)
    assert st.sha(Path(st.__file__))==cfg['sources']['scripts/rp1/statistics_core_v1.py']
    with (ROOT/'reports/rp1_selection_tables_v3/user_results.csv').open(encoding='utf-8-sig') as f:
        current={p for r in csv.DictReader(f) for p in json.loads(r['source_records'])}
    assert all(j['record'] in current for j in cfg['jobs'])
    paths={cfg['datasets'][d]['prepared'] for d in cfg['datasets']}
    paths.update(v['metadata'] for v in cfg['datasets'].values() if v.get('metadata'))
    for j in cfg['jobs']:
        paths.update(p for p in [j['candidate'],j['control'],j['control_arrays'],j['record'],j['normalized']] if p)
    # Only inputs to the requested calculation are required: missing historical
    # report files are outputs to recover, not numerical input dependencies.
    for p in sorted(paths):
        assert st.sha(ROOT/p)==cfg['sources'][p],p
    start=time.monotonic(); manifest=[]; checks=[]
    for did in sorted(cfg['datasets']):
        raw,idx,fields,units,meta=st.load_dataset(did,cfg)
        cache={}; jobs=[j for j in cfg['jobs'] if j['dataset']==did]
        target=OUT/'statistics'/f'{did}.csv.gz';target.parent.mkdir(parents=True,exist_ok=True)
        counts=0
        with gzip.open(target,'wt',encoding='utf-8',newline='') as f:
            w=None
            for j in jobs:
                rows=st.calculate(j,raw,idx,fields,units,cache)
                if w is None: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
                w.writerows(st.clean(rows));counts+=len(rows)
            # Independent direct NumPy check of full/support moments for a
            # representative existing configuration on each dataset.
            j=next((j for j in jobs if j['method']=='QIM' and j['repeat']==0),jobs[0])
            pos,rep,wm,_=st.get_triplet(j,raw,idx)
            expected=st.calculate(j,raw,idx,fields,units,{})
            for scope in ['embedding_support','full_validation_numeric']:
                for view,a in [('represented',rep),('watermarked',wm)]:
                    a=np.asarray(a,dtype=float)
                    if scope=='full_validation_numeric':
                        full=raw.astype(float).copy();full[pos]=a;a=full
                    flat=a.reshape(-1,len(fields))
                    for k in sorted(set([0,len(fields)-1])):
                        vals=flat[:,k]; vals=vals[np.isfinite(vals)]
                        r=next(r for r in expected if r['scope']==scope and r['field_index']==k)
                        np.testing.assert_allclose(r[view+'_mean'],vals.mean(),rtol=1e-10,atol=1e-10)
                        np.testing.assert_allclose(r[view+'_variance'],vals.var(ddof=0),rtol=1e-10,atol=1e-10)
                        checks.append(dict(dataset=did,method=j['method'],scope=scope,view=view,field=fields[k]))
        manifest.append(dict(dataset=did,methods=len({j['method'] for j in jobs}),candidates=len(jobs),
                             field_rows=counts,file=str(target.relative_to(ROOT)),sha256=st.sha(target)))
        write(OUT/'progress.json',dict(completed_datasets=len(manifest),total_datasets=22,latest=did))
        print(did,len(jobs),'arrays;',counts,'field rows recovered',flush=True)
    result=dict(status='complete',datasets=manifest,combinations=len(cfg['jobs'])//3,
                candidates=len(cfg['jobs']),field_rows=sum(r['field_rows'] for r in manifest),
                numerical_checks=len(checks),checks=checks,seconds=time.monotonic()-start,
                frozen_input_hashes_checked=len(paths),source_protocol_sha256=st.sha(st.CFG),
                computation_code_sha256=st.sha(Path(st.__file__)),sources={p:cfg['sources'][p] for p in sorted(paths)},
                new_embedding=0,new_detection=0,new_training=0,new_prediction=0,new_attack=0)
    write(OUT/'statistics_recovery.json',result)


def oisst_events():
    control=ROOT/'results/rp1_interface_expansion_v1/controls/D04/arrays.npz'
    with np.load(control,allow_pickle=False) as z:
        x0=z['prediction'].astype(float);raw=z['original_prediction'].astype(float)
    rows=[]
    for i in range(3):
        parent=ROOT/f'results/rp1_interface_expansion_v1/execution/D04/ECGMetadata/validation/r{i}'
        record=json.loads((parent/'record.json').read_text());p=parent/'prediction.npz'
        assert st.sha(p)==record['artifacts']['prediction.npz']
        with np.load(p,allow_pickle=False) as z:w=z['prediction'].astype(float)
        assert w.shape==x0.shape==raw.shape==(932,365,5)
        assert np.isfinite(w).all() and np.isfinite(x0).all()
        for pair,ref in [('watermark',x0),('total',raw)]:
            changed=int(np.count_nonzero(w[...,0]!=ref[...,0]));n=w[...,0].size
            dhw=float(np.sqrt(np.mean((w[...,2]-ref[...,2])**2)))
            if pair=='total':
                np.testing.assert_allclose(changed/n,record['task_metrics']['mhw_membership_changed_fraction'],rtol=0,atol=1e-15)
                np.testing.assert_allclose(dhw,record['task_metrics']['dhw_change_rmse_C_weeks'],rtol=1e-12,atol=1e-12)
            rows.append(dict(dataset='D04',method='ECGMetadata',repeat=i,comparison=pair,
                             mhw_changed_cell_days=changed,scored_cell_days=n,
                             mhw_change_percent=100*changed/n,dhw_change_rmse_C_weeks=dhw,
                             before_mhw_cell_days=int(np.count_nonzero(ref[...,0])),
                             after_mhw_cell_days=int(np.count_nonzero(w[...,0])),
                             original_record=str((parent/'record.json').relative_to(ROOT)),
                             control_prediction=str(control.relative_to(ROOT)),candidate_prediction=str(p.relative_to(ROOT)),
                             candidate_sha256=st.sha(p),control_sha256=st.sha(control)))
    st.csvwrite(OUT/'oisst_ecg_paired_metrics.csv',rows)
    print('OISST ECGMetadata: paired MHW and DHW recovered',flush=True)


if __name__=='__main__':
    restore_statistics()
    oisst_events()
