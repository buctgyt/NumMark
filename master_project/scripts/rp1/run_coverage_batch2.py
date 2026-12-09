"""Coverage batch 2: isolated development selection, four new adapters, shared task/replay contracts."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256,quality,json_value
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.coverage2_methods import make_method
from watermark.benchmark.input_checks import check_constraints,field_quality
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
from watermark.benchmark.runner import derive,root_key,detect_case,error_record,save_task
from watermark.benchmark.tasks import Task

OUT=ROOT/'results/rp1_coverage_batch2'
CFG=ROOT/'configs/rp1/coverage_batch2/protocol.json'
def read(p):return json.loads(Path(p).read_text())
def locked():
    cfg,lock=read(CFG),read(OUT/'execution_lock.json')
    assert sha256(CFG)==lock['configuration_sha256']
    for p,h in {**lock['code'],**lock['inputs']}.items():assert sha256(ROOT/p)==h,p
    return cfg
def subset(data,mask):
    meta=dict(data.metadata)
    for k in ['row_ids','labels','split','task_numeric','task_categorical']:
        if k in meta:meta[k]=meta[k][mask]
    return replace(data,values=data.values[mask],metadata=meta)
def context(cfg,entry,point,phase,repeat):
    data=load_dataset(entry)
    if entry['id']=='D04':
        mask=(np.arange(len(data.values))>=4)&(np.arange(len(data.values))<8)
        if phase=='validation':mask=np.arange(len(data.values))>=8
    else:mask=data.metadata['split']==('calibration' if phase=='calibration' else 'train')
    selected=subset(data,mask)
    method=make_method(point['name'],point['parameters'],selected,len(bytes.fromhex(point.get('message_hex',cfg['message_hex']))))
    label=f"coverage2/{entry['id']}/{point['name']}/{phase}/{repeat}"
    key=derive(root_key(cfg),label+'/embed')
    return data,mask,selected,method,label,key
def project(x,proposal,entry):
    if proposal.shape != x.shape or not np.isfinite(proposal).all():
        raise ValueError('Embedding produced nonfinite or misaligned values; projection is not a numerical repair')
    q=entry['coverage_quantum'];b=entry['budget_ticks']
    base=np.rint(x/q).astype(np.int64)
    bounds=np.array(entry['bounds_ticks'],np.int64)
    lo=np.maximum(base-b,bounds[:,0]);hi=np.minimum(base+b,bounds[:,1])
    assert (lo<=hi).all()
    ticks=np.clip(np.rint(proposal/q),lo,hi).astype(np.int64)
    y=ticks*q
    return y,dict(proposal_quality=quality(x,proposal),changed_by_projection=int(np.count_nonzero(y!=proposal)),
                  proposal_budget_pass=bool(np.max(np.abs(proposal-x))<=b*q+1e-12),
                  erased_proposal_edits=int(np.count_nonzero((proposal!=x)&(y==x))),
                  column_sum_change_ticks=int(np.max(np.abs((ticks-base).sum(axis=0)))))
def job(args):
    phase,did,name,repeat=args
    cfg=locked();entry=next(e for e in cfg['datasets'] if e['id']==did);point=next(p for p in entry['methods'] if p['name']==name)
    entry=dict(entry,budget_ticks=point.get('budget_ticks',entry['budget_ticks']))
    folder=OUT/phase/did/f'{name}_r{repeat}';folder.mkdir(parents=True,exist_ok=False)
    record=dict(dataset=did,method=name,phase=phase,repeat=repeat,folder=str(folder.relative_to(OUT)))
    started=time.monotonic()
    try:
        data,mask,selected,method,label,key=context(cfg,entry,point,phase,repeat)
        payload=bytes.fromhex(point.get('message_hex',cfg['message_hex']))
        proposal,side,diag=method.embed(selected.values,key,payload)
        y,projection=project(selected.values,proposal,entry)
        full=data.values.copy();full[mask]=y
        candidate=folder/('candidate'+data.suffix);data.save(full,candidate)
        saved=data.read_candidate(candidate);assert np.array_equal(saved[~mask],data.values[~mask])
        dump(folder/'side.json',side)
        record.update(implementation=method.capability['identity'],adaptation='shared-feasible-tick-projection-v1',
                      function=method.capability['function'],information_bits=method.information_bits,
                      original_access=method.capability['original_access'],side_bytes=(folder/'side.json').stat().st_size,
                      original_array_bytes=selected.values.nbytes if method.capability['original_access'] else 0,
                      embedding_rows=int(mask.sum()),key_sha256=hashlib.sha256(key).hexdigest(),
                      embedding=diag,projection=projection,candidate_sha256=sha256(candidate),
                      quality=quality(selected.values,saved[mask]),
                      input_validity=check_constraints(saved[mask],selected.metadata['column_ids'],entry['value_constraints']))
        ticks=np.rint((saved[mask]-selected.values)/entry['coverage_quantum'])
        record['budget_pass']=bool(np.max(np.abs(ticks))<=entry['budget_ticks'])
        record['precision_pass']=bool(np.allclose(saved[mask]/entry['coverage_quantum'],np.rint(saved[mask]/entry['coverage_quantum']),rtol=0,atol=1e-6))
        dump(folder/'field_quality.json',field_quality(selected.values,saved[mask],selected.metadata['column_ids']))
        positive=detect_case(method,selected.values,saved[mask],side,key,payload)
        unmarked=detect_case(method,selected.values,selected.values,side,key,payload)
        trials=key_trials(method,selected.values,saved[mask],side,payload,root_key(cfg),label+'/null',cfg[phase+'_families'])
        dump(folder/'null_trials.json',trials)
        record.update(positive=positive,unmarked_control=unmarked)
        if phase=='validation':
            thresholds=read(OUT/'thresholds.json');assert sha256(OUT/'thresholds.json')==read(OUT/'threshold_lock.json')['sha256']
            if did+'/'+name in thresholds:
                t=thresholds[did+'/'+name]
                record['detection']=summarize_validation(positive,unmarked,trials,t,cfg['target'],cfg['confidence'])
            else:
                record['detection']=dict(detection_checks_pass=False,assessment='unavailable_calibration_failed',
                                         positive_accepted=None,false_families=None,conditional_rate_upper=None)
            task=Task(entry['task'],data)
            record['task']=save_task(task,saved,folder)
            if did=='D03':
                arrays=np.load(folder/'task_arrays.npz')
                dates=np.array([r['timestamp'][:10] for r in data.raw[1]])[task.test]
                def daily(pred):return np.array([pred[dates==d].sum() for d in np.unique(dates)])
                truth=daily(arrays['original_truth'])
                record['daily_aggregation']={kind:quality(truth,daily(arrays[kind+'_prediction'])) for kind in ['original','candidate']}
                record['daily_aggregation']['scope']='sum over retained common scored hours per day; not complete-day demand'
        record['status']='evaluated'
    except Exception as exc:
        record.update(error_record(exc,'coverage_case'))
    record['seconds']=time.monotonic()-started
    dump(folder/'record.json',record)
    return {k:record[k] for k in ['dataset','method','phase','repeat','status','seconds']}
def run(phase,workers):
    cfg=locked()
    if phase=='validation':assert (OUT/'threshold_lock.json').exists()
    (OUT/phase).mkdir(exist_ok=False)
    jobs=[(phase,e['id'],p['name'],r) for e in cfg['datasets'] for p in e['methods'] for r in range(cfg[phase+'_repeats'])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(job,j) for j in jobs]):print(json.dumps(fut.result()),flush=True)
    records=[read(p) for p in sorted((OUT/phase).glob('*/*/record.json'))]
    dump(OUT/phase/'summary.json',records)
    if phase=='calibration':
        ts={}
        for r in records:
            if r['status']=='evaluated':
                r=dict(r,null_trials=read(OUT/r['folder']/'null_trials.json'))
                ts[r['dataset']+'/'+r['method']]=freeze_threshold([r])
        dump(OUT/'thresholds.json',ts)
        dump(OUT/'threshold_lock.json',dict(sha256=sha256(OUT/'thresholds.json'),frozen_before_all_validation=True))


def replay(args):
    path=args;record=read(path)
    if record['status']!='evaluated':
        cfg=locked();e=next(e for e in cfg['datasets'] if e['id']==record['dataset']);p=next(p for p in e['methods'] if p['name']==record['method'])
        try:
            data,mask,sel,m,label,key=context(cfg,dict(e,budget_ticks=p.get('budget_ticks',e['budget_ticks'])),p,record['phase'],record['repeat'])
            proposed,_,_=m.embed(sel.values,key,bytes.fromhex(p.get('message_hex',cfg['message_hex'])))
            project(sel.values,proposed,dict(e,budget_ticks=p.get('budget_ticks',e['budget_ticks'])))
        except Exception as exc:
            assert error_record(exc,'coverage_case')['status']==record['status']
            assert type(exc).__name__==record['error_type'] and str(exc)==record['reason']
            return dict(folder=record['folder'],failure_reproduced=True,status=record['status'])
        raise AssertionError('Failure did not reproduce')
    cfg=locked();e=next(e for e in cfg['datasets'] if e['id']==record['dataset']);p=next(p for p in e['methods'] if p['name']==record['method'])
    data,mask,sel,method,label,key=context(cfg,dict(e,budget_ticks=p.get('budget_ticks',e['budget_ticks'])),p,record['phase'],record['repeat'])
    folder=path.parent;candidate=folder/('candidate'+data.suffix)
    assert sha256(candidate)==record['candidate_sha256']
    saved=data.read_candidate(candidate);assert np.array_equal(saved[~mask],data.values[~mask])
    payload=bytes.fromhex(p.get('message_hex',cfg['message_hex']))
    proposed,side,diag=method.embed(sel.values,key,payload);y,proj=project(sel.values,proposed,dict(e,budget_ticks=p.get('budget_ticks',e['budget_ticks'])))
    assert np.array_equal(saved[mask],y)
    assert json_value(side)==read(folder/'side.json') and json_value(diag)==record['embedding'] and json_value(proj)==record['projection']
    assert check_constraints(saved[mask],sel.metadata['column_ids'],e['value_constraints'])==record['input_validity']
    assert quality(sel.values,saved[mask])==record['quality']
    pos=detect_case(method,sel.values,saved[mask],side,key,payload);un=detect_case(method,sel.values,sel.values,side,key,payload)
    assert json_value(pos)==record['positive'] and json_value(un)==record['unmarked_control']
    trials=key_trials(method,sel.values,saved[mask],side,payload,root_key(cfg),label+'/null',cfg[record['phase']+'_families'])
    assert json_value(trials)==read(folder/'null_trials.json')
    if record['phase']=='validation':
        thresholds=read(OUT/'thresholds.json');ident=record['dataset']+'/'+record['method']
        if ident in thresholds:
            assert summarize_validation(pos,un,trials,thresholds[ident],cfg['target'],cfg['confidence'])==record['detection']
        else:assert record['detection']['assessment']=='unavailable_calibration_failed'
        task=Task(e['task'],data);metrics,arrays=task.evaluate(saved)
        assert json_value(metrics)==record['task']
        with np.load(folder/'task_arrays.npz') as old:
            assert set(old.files)==set(arrays)
            for k,v in arrays.items():assert np.array_equal(old[k],v),k
    return dict(folder=record['folder'],null_calls=len(trials),task_replayed=record['phase']=='validation',exact_replay=True)
def verify(workers):
    locked();assert sha256(OUT/'thresholds.json')==read(OUT/'threshold_lock.json')['sha256']
    thresholds={}
    for r in read(OUT/'calibration/summary.json'):
        if r['status']=='evaluated':thresholds[r['dataset']+'/'+r['method']]=freeze_threshold([dict(r,null_trials=read(OUT/r['folder']/'null_trials.json'))])
    assert thresholds==read(OUT/'thresholds.json')
    jobs=sorted(OUT.glob('*/*/*/record.json'));verified=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(replay,p) for p in jobs]):
            verified.append(f.result());print(json.dumps(verified[-1]),flush=True)
    dump(OUT/'verification.json',dict(verified=True,cases=len(verified),null_calls=sum(r.get('null_calls',0) for r in verified),
         tasks=sum(r.get('task_replayed',False) for r in verified),source_and_config_locks=True,exact_replay=True,records=verified))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['calibration','validation','verify']);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    assert 1<=a.workers<=8
    verify(a.workers) if a.phase=='verify' else run(a.phase,a.workers)
