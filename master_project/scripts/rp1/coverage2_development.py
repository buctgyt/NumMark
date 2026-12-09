"""Predeclared targeted controls; development selection precedes all calibration."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json
import sys
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
from watermark.benchmark.common import dump,sha256,quality,json_value
from watermark.benchmark.coverage2_methods import make_method
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.runner import derive,root_key,detect_case,error_record
from run_coverage_batch1 import project,subset
OUT=ROOT/'results/rp1_coverage_batch2'

def read(p):return json.loads(Path(p).read_text())
def dev_data(e):
    d=load_dataset(e)
    mask=np.arange(len(d.values))<4 if e['id']=='D04' else d.metadata['split']=='development'
    return subset(d,mask)
def prepare():
    OUT.mkdir(exist_ok=False)
    cfg=read(ROOT/'configs/rp1/coverage_batch1/protocol.json')
    cfg.update(version='coverage-batch2-v1.1',seed=2026102401,development_repeats=2,
               scientific_split='cells 0:4 development,4:8 calibration,8:32 validation')
    new=[]
    for e in cfg['datasets']:
        e['methods']=[]
        d=dev_data(e);q=e['coverage_quantum'];ticks=np.rint(d.values/q).astype(np.int64)
        domains=[[float(ticks[:,j].min()-1),float(ticks[:,j].max()+2)] for j in range(ticks.shape[1])]
        for name in ['NSHGW','SDHSW','B2Mark','WGTD']:
            p=dict(quantum=q)
            if name=='B2Mark':p['domains_ticks']=domains
            if name=='SDHSW':p['groups']=4
            e['methods'].append(dict(name=name,parameters=p))
        base=dict(quantum=q,budget_ticks=e['budget_ticks'],bounds_ticks=e['bounds_ticks'])
        controls=[]
        def add(tag,method,p=None,bits=64,budget=None):
            controls.append(dict(name=tag,parameters=dict(base,base_method=method,**(p or {})),message_hex=('5250' if bits==16 else cfg['message_hex']),
                                 budget_ticks=budget or e['budget_ticks']))
        add('watermill_random','WATERMILL');add('watermill_balanced','WATERMILL-balanced')
        for bits in [16,64]:
            for factor in [1,5]:
                add(f'sion_b{bits}_x{factor}','Sion-control',dict(budget_ticks=e['budget_ticks']*factor),bits,e['budget_ticks']*factor)
        for norm in [False,True]:
            for sweeps in [2,8]:
                add(f'shehab_n{int(norm)}_s{sweeps}','Shehab-control',dict(normalize=norm,max_sweeps=sweeps))
        add('tabdrw_original','TAB-DRW',dict(fraction=.1,attenuation=.1))
        # Base wrapper accepts only its own parameters.
        controls[-1]['parameters']=dict(base_method='TAB-DRW',fraction=.1,attenuation=.1)
        add('tabdrw_stable','TAB-DRW-stable')
        e['controls']=controls
    cp=ROOT/'configs/rp1/coverage_batch2/development.json';cp.parent.mkdir(exist_ok=False,parents=True);dump(cp,cfg)
    files=[*sorted((ROOT/'src/watermark/benchmark').glob('*.py')),
           *[ROOT/p for p in ['scripts/rp1/coverage2_development.py','scripts/rp1/run_coverage_batch1.py',
            'scripts/rp1/run_coverage_batch2.py','scripts/rp1/expanded_methods_v4.py','scripts/rp1/expanded_methods_v5.py',
            'src/watermark/literature_v9.py','src/watermark/literature_v11.py','src/watermark/literature_v12.py',
            'SciWaterBench/shehab_v083/method.py']]]
    lock=dict(config_sha256=sha256(cp),code={str(p.relative_to(ROOT)):sha256(p) for p in files},
              inputs={e['path']:sha256(ROOT/e['path']) for e in cfg['datasets']},frozen_before_development=True)
    dump(OUT/'development_lock.json',lock)
    print('Prepared 12 controls per dataset, 2 development keys, plus four new methods per dataset.',flush=True)
def locked():
    cfg=read(ROOT/'configs/rp1/coverage_batch2/development.json');lock=read(OUT/'development_lock.json')
    assert sha256(ROOT/'configs/rp1/coverage_batch2/development.json')==lock['config_sha256']
    for p,h in {**lock['code'],**lock['inputs']}.items():assert sha256(ROOT/p)==h,p
    return cfg
def job(args):
    did,name,repeat=args;cfg=locked();e=next(e for e in cfg['datasets'] if e['id']==did);point=next(p for p in e['controls'] if p['name']==name)
    folder=OUT/'development'/did/f'{name}_r{repeat}';folder.mkdir(parents=True,exist_ok=False)
    r=dict(dataset=did,name=name,repeat=repeat,folder=str(folder.relative_to(OUT)))
    try:
        d=dev_data(e);payload=bytes.fromhex(point['message_hex']);m=make_method(name,point['parameters'],d,len(payload))
        key=derive(root_key(cfg),f'coverage2/development/{did}/{name}/{repeat}')
        proposal,side,diag=m.embed(d.values,key,payload);entry=dict(e,budget_ticks=point['budget_ticks'])
        y,projection=project(d.values,proposal,entry)
        full_data=load_dataset(e)
        mask=np.arange(len(full_data.values))<4 if did=='D04' else full_data.metadata['split']=='development'
        full=full_data.values.copy();full[mask]=y
        full_data.save(full,folder/('candidate'+full_data.suffix))
        saved_full=full_data.read_candidate(folder/('candidate'+full_data.suffix))
        assert np.array_equal(saved_full[~mask],full_data.values[~mask])
        saved=saved_full[mask]
        pos=detect_case(m,d.values,saved,side,key,payload);un=detect_case(m,d.values,d.values,side,key,payload)
        r.update(status='evaluated',positive=pos,unmarked=un,quality=quality(d.values,saved),projection=projection,
                 embedding=diag,side=side,budget_ticks=point['budget_ticks'],message_bits=len(payload)*8)
    except Exception as exc:r.update(error_record(exc,'development'))
    dump(folder/'record.json',r);return r
def run(workers):
    cfg=locked();(OUT/'development').mkdir(exist_ok=False)
    jobs=[(e['id'],p['name'],r) for e in cfg['datasets'] for p in e['controls'] for r in range(2)]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(job,j) for j in jobs]):
            r=f.result();rows.append(r);print(json.dumps({k:r[k] for k in ['dataset','name','repeat','status']}),flush=True)
    dump(OUT/'development/summary.json',rows)
    selection=[]
    for e in cfg['datasets']:
        selected=[]
        for family in ['watermill','sion','shehab','tabdrw']:
            points=[p for p in e['controls'] if p['name'].startswith(family)]
            def rank(p):
                rs=[r for r in rows if r['dataset']==e['id'] and r['name']==p['name']]
                if any(r['status']!='evaluated' for r in rs):return (1,1,1e99,p['name'])
                # Presence needs actual lift over correct-key Original; message needs exact bits.
                successes=[r['positive']['claim_valid'] and (r['positive']['score']>r['unmarked']['score']) for r in rs]
                ber=np.mean([r['positive'].get('message_ber',0) for r in rs])
                return (-sum(successes),float(ber),float(np.mean([r['quality']['rmse'] for r in rs])),p['name'])
            winner=min(points,key=rank)
            selected.append(dict(winner,selection_rank=rank(winner),family=family))
        e['selected_controls']=selected
        selection.extend(dict(dataset=e['id'],**p) for p in selected)
    dump(OUT/'selection.json',selection)
    execution=dict(cfg);execution.update(development_selection='locked before calibration',calibration_repeats=1,validation_repeats=3)
    for e in execution['datasets']:
        e['methods']+= [dict(p,parameters=dict(p['parameters'])) for p in e['selected_controls']]
    cp=ROOT/'configs/rp1/coverage_batch2/protocol.json';dump(cp,execution)
    lock=read(OUT/'development_lock.json')
    dump(OUT/'execution_lock.json',dict(configuration_sha256=sha256(cp),code=lock['code'],inputs=lock['inputs'],
       selection_sha256=sha256(OUT/'selection.json'),frozen_after_development_before_calibration=True))
    print(json.dumps(dict(selected=[(r['dataset'],r['name']) for r in selection])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    prepare() if a.stage=='prepare' else run(a.workers)
