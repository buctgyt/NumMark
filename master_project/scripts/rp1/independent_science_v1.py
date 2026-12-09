"""Frozen-parameter verification on disjoint scientific numeric inputs."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time
import traceback
import numpy as np
from scipy.special import softmax

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import prepare_independent_science_v1 as prep
from scripts.rp1 import use_impact_v1 as u
from scripts.rp1 import prepare_era5_v3 as era
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials, summarize_validation
from watermark.benchmark.domain_methods_v5 import HGW
read,write,sha=prep.read,prep.write,prep.sha
OUT,DATA,CFG=prep.OUT,prep.DATA,prep.CFG
REPORT=ROOT/'reports/rp1_independent_science_v1'


def paths():
    return sorted(DATA.glob('*/*/prepared.npz'))


@lru_cache(None)
def block(did,name):
    with np.load(DATA/did/name/'prepared.npz',allow_pickle=False) as a:return dict(a)


@lru_cache(None)
def model(did):
    with np.load(prep.parent.directory(did)/'model.npz',allow_pickle=False) as a:return dict(a)


@lru_cache(None)
def context(did,name):
    a=block(did,name);old,m=prep.parent.load(did);rep,fit,ints,lo,hi=prep.parent.training(did)
    if did=='D23':
        ix=np.array(sorted(range(len(a['values'])),key=lambda i:hashlib.sha256(f'v5/{did}/{a["row_ids"][i]}'.encode()).digest())[:1927])
        ix.sort()
    else:ix=np.arange(len(a['values']))
    raw=a['values'][ix];ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype)
    matrix=ticks.reshape(-1,raw.shape[-1]);seq=raw.shape[-2] if raw.ndim>=3 else None
    inner=int(np.prod(raw.shape[1:-1])) if raw.ndim>2 else 1
    ids=np.array([f'{did}/{a["row_ids"][i]}/{j}' for i in ix for j in range(inner)]) if did!='D23' else np.array([f'{did}/{a["row_ids"][i]}' for i in ix])
    return dict(a=a,metadata=m,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,idx=ix,raw=raw,ticks=ticks,represented=represented,
                matrix=matrix,seq=seq,ids=ids,names=old['field_names'])


def method(did,name,which):
    c=context(did,name)
    if which=='HGW':return HGW(c['matrix'],did+'/validation')
    historical=read(OUT/'freeze.json')['historical'][did][which]
    source=historical['records'][0].split('/')[1]
    if source=='rp1_scientific_expansion_v3':fn=prep.parent.v3.make_method;tag=did+'/v3/validation'
    else:fn=prep.parent.v4.make_method;tag=did+('/v4/validation' if source=='rp1_legacy_uniform_v4' else '/v5/validation')
    return fn(which,c['matrix'],c['ids'],c['names'],tag,c['fit'],c['metadata'],budget_ticks=10,sequence_length=c['seq'])


def credentials(did,which,repeat):
    record=read(OUT/'freeze.json')['historical'][did][which]['records'][repeat]
    group=record.split('/')[1].removeprefix('rp1_')
    config=ROOT/'configs/rp1'/group/f'{did}.json'
    assert read(ROOT/record)['configuration_sha256']==sha(config)
    seed=hashlib.sha256(read(config)['seed'].encode()).digest()
    label=f'{did}/validation/r{repeat}'.encode()
    return hashlib.sha256(seed+label+b'/key').digest(),hashlib.sha256(seed+label+b'/payload').digest()[:8],config


def predict(did,name,values):
    a=block(did,name);m=model(did)
    if did=='D07':
        x=values.transpose(0,2,1,3).reshape(-1,8192).astype(float)
        coef=(x[:,m['observed']]-m['mean'][m['observed']])@m['inverse'].T
        return (m['mean']+coef@m['basis'].T)[:,m['score']].reshape(len(values),8,-1)
    if did=='D18':
        x=era.features(values,a['point_ids'])
        return (((x-m['mean'])/m['scale'])@m['weights']+m['intercept']).reshape(-1,16)
    x=np.column_stack([values,a['protected']])
    return softmax(((x-m['mean'])/m['std'])@m['weight']+m['intercept'],axis=1)


def task_metrics(did,y,p):
    if did=='D23':
        classes=model(did)['classes'];labels=classes[p.argmax(1)]
        tp=np.array([np.sum((y==c)&(labels==c)) for c in classes]);support=np.array([np.sum(y==c) for c in classes]);pc=np.array([np.sum(labels==c) for c in classes])
        return dict(accuracy=float(np.mean(labels==y)),macro_f1=float(np.mean(2*tp/np.maximum(support+pc,1))),
                    classes=classes.tolist(),class_counts=support.tolist(),recall=[float(t/n) if n else None for t,n in zip(tp,support)],
                    zero_recall_classes=classes[(support>0)&(tp==0)].tolist())
    e=p-y
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
                r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
                per_record_rmse=np.sqrt(np.mean(e.reshape(len(e),-1)**2,axis=1)).tolist())


def changes(did,before,after,bm,am):
    err=after-before
    out=dict(output_rmse=float(np.sqrt(np.mean(err**2))),output_abs_max=float(np.max(abs(err))),
             outputs_identical=bool(np.array_equal(after,before)))
    if did=='D23':
        out.update(label_changes=int(np.count_nonzero(after.argmax(1)!=before.argmax(1))),
                   macro_f1_degradation=float(bm['macro_f1']-am['macro_f1']),accuracy_degradation=float(bm['accuracy']-am['accuracy']))
        out['primary_degradation']=out['macro_f1_degradation']
    else:
        out['primary_degradation']=float(am['rmse']-bm['rmse'])
        out['rmse_relative_increase']=out['primary_degradation']/bm['rmse'] if bm['rmse'] else None
    out['primary_no_degradation']=out['primary_degradation']<=1e-12
    return out


def diagnostics(did,raw,represented,marked):
    delta=marked.astype(float)-represented
    out=dict(changed_scalar_cells=int(np.count_nonzero(delta)),watermark_mae_per_field=np.mean(abs(delta),axis=tuple(range(delta.ndim-1))).tolist(),
             watermark_rmse_per_field=np.sqrt(np.mean(delta**2,axis=tuple(range(delta.ndim-1)))).tolist())
    if did=='D07':
        grid=delta.reshape(len(delta),64,64,8,2)
        out.update(temporal_increment_change_rmse=float(np.sqrt(np.mean(np.diff(delta,axis=-2)**2))),
                   spatial_adjacent_difference_change_rmse=float(np.sqrt((np.mean(np.diff(grid,axis=1)**2)+np.mean(np.diff(grid,axis=2)**2))/2)))
    if did=='D18':
        grid=delta.reshape(len(delta),4,4,8,5)[...,0]
        out.update(temperature_temporal_increment_change_rmse_K=float(np.sqrt(np.mean(np.diff(delta[...,0],axis=-1)**2))),
                   temperature_spatial_difference_change_rmse_K=float(np.sqrt((np.mean(np.diff(grid,axis=1)**2)+np.mean(np.diff(grid,axis=2)**2))/2)))
    out['interpretation']='Descriptive numerical/structural changes, not domain tolerance or physical PDE residual.'
    return out


def freeze():
    prep.check_frozen()
    addition=read(OUT/'preparation_addendum.json')
    assert sha(ROOT/addition['code_file'])==addition['code_sha256']
    ps=paths();assert len(ps)==10
    sources={Path(__file__),OUT/'freeze.json',OUT/'preparation_addendum.json',ROOT/addition['code_file']}
    overlap={};idsall={};shape={}
    for p in ps:
        did,name=p.parent.parent.name,p.parent.name;a=block(did,name);receipt=read(p.parent/'receipt.json')
        assert sha(p)==receipt['prepared_sha256'] and receipt['frozen_design_sha256']==sha(CFG)
        old=prep.parent.load(did)[0]
        assert not set(a['row_ids'])&set(old['row_ids'])
        assert not set(a['row_ids'])&idsall.setdefault(did,set())
        idsall[did].update(a['row_ids']);overlap[f'{did}/{name}']=0;shape[f'{did}/{name}']=list(a['values'].shape)
        assert np.isfinite(a['values']).all() and np.isfinite(a['target']).all()
        if did=='D18':assert not np.intersect1d(a['source_times'],old['source_time']).size
        if did=='D23':assert not set(a['group_ids'])&set(old['group_ids'])
        if did=='D07':
            oldhash={hashlib.sha256(v.tobytes()).hexdigest() for v in old['values']}
            assert not {hashlib.sha256(v.tobytes()).hexdigest() for v in a['values']}&oldhash
            np.testing.assert_array_equal(a['target'],a['values'].transpose(0,2,1,3).reshape(4,8,8192)[:,:,model(did)['score']])
        for which in read(CFG)['methods']:
            obj=method(did,name,which);history=read(OUT/'freeze.json')['historical'][did][which]
            assert obj.p==history['parameters'],(did,name,which,obj.p,history['parameters'])
            assert len(context(did,name)['idx'])==history['old_support_samples']
            _,_,config=credentials(did,which,0);sources.add(config)
        sources.update([p,p.parent/'receipt.json'])
        for key in ('source_manifest','raw_receipt'):
            if key in receipt['source']:sources.add(ROOT/receipt['source'][key])
    path=OUT/'runtime_protocol.json'
    frozen=dict(created=prep.stamp(),historical_freeze_sha256=sha(OUT/'freeze.json'),design_sha256=sha(CFG),
        sources={prep.rel(p):sha(p) for p in sorted(sources)},prior_source_id_overlap=overlap,shapes=shape,
        methods=read(CFG)['methods'],expected_records=120,task_model_training=0,threshold_recalibration=0,
        positive_credentials='Reuse the historical three keys and messages per method/dataset; paired repeats across blocks. New wrong-key families use the frozen new seed and block IDs.',
        preparation_addendum_sha256=sha(OUT/'preparation_addendum.json'))
    if path.exists():
        old=read(path);assert old['sources']==frozen['sources'];return
    write(path,frozen);print('FROZEN_RUNTIME',shape,flush=True)


def check_runtime():
    prep.check_frozen()
    r=read(OUT/'runtime_protocol.json')
    for p,h in r['sources'].items():assert sha(ROOT/p)==h,p


def controls(did,name):
    folder=OUT/'controls'/did/name;path=folder/'record.json';c=context(did,name)
    if path.exists():
        r=read(path);assert r['protocol_sha256']==sha(OUT/'runtime_protocol.json')
        assert sha(folder/'arrays.npz')==r['arrays_sha256'];return
    a=c['a'];raw=predict(did,name,a['values']);x=a['values'].copy();x[c['idx']]=c['represented'];rep=predict(did,name,x)
    y=a['target'];m=model(did)
    if did=='D07':simple=np.broadcast_to(m['mean'][m['score']],y.shape)
    elif did=='D18':simple=a['values'][:,:,-1,0]
    else:
        old=prep.parent.load(did)[0];tr=old['target'][old['split']==0];label=int(np.bincount(tr).argmax());simple=np.tile(np.eye(2)[label],(len(y),1))
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'arrays.npz',indices=c['idx'],represented_values=c['represented'],raw_prediction=raw,represented_prediction=rep,simple_prediction=simple)
    write(path,dict(dataset=did,block=name,protocol_sha256=sha(OUT/'runtime_protocol.json'),arrays_sha256=sha(folder/'arrays.npz'),
        task_model_sha256=sha(prep.parent.directory(did)/'model.npz'),raw=task_metrics(did,y,raw),represented=task_metrics(did,y,rep),
        simple=task_metrics(did,y,simple),simple_name={'D07':'training_mean','D18':'last_observed_temperature','D23':'training_majority'}[did],
        representation=c['rep'].to_dict(),shape=list(a['values'].shape),support_samples=len(c['idx']),scored_samples=len(y),
        primary_model_adequacy='Simple reference comparison and class/trajectory diagnostics; no universal model adequacy guarantee.'))


def one(did,name,which,repeat):
    tick=time.perf_counter();folder=OUT/'execution'/did/name/which/f'r{repeat}';path=folder/'record.json'
    if path.exists():
        r=read(path);assert r['protocol_sha256']==sha(OUT/'runtime_protocol.json')
        for f,h in r.get('artifacts',{}).items():assert sha(folder/f)==h
        return dict(dataset=did,block=name,method=which,repeat=repeat,status=r['status'],seconds=r['seconds'])
    c=context(did,name);a=c['a'];obj=method(did,name,which);cfg=read(CFG);folder.mkdir(parents=True,exist_ok=True)
    root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{name}/r{repeat}'
    key,payload,_=credentials(did,which,repeat)
    r=dict(dataset=did,block=name,method=which,repeat=repeat,protocol_sha256=sha(OUT/'runtime_protocol.json'),
           created=prep.stamp(),key_hex=key.hex(),payload_hex=payload.hex())
    try:
        start=time.perf_counter();proposal,side,diag=obj.embed(c['matrix'],key,payload)
        ticks=c['rep'].project(proposal.reshape(c['ticks'].shape),c['ticks'],10)
        candidate=c['rep'].decode(ticks).astype(c['raw'].dtype)
        np.savez_compressed(folder/'candidate.npz',indices=c['idx'],values=candidate);write(folder/'side.json',side)
        with np.load(folder/'candidate.npz',allow_pickle=False) as z:candidate=z['values']
        side=read(folder/'side.json');decoded=c['rep'].encode(candidate).reshape(c['matrix'].shape)
        embed_seconds=time.perf_counter()-start;start=time.perf_counter()
        pos=detect_case(obj,c['matrix'],decoded,side,key,payload);neg=detect_case(obj,c['matrix'],c['matrix'],side,key,payload)
        nulls=key_trials(obj,c['matrix'],decoded,side,payload,root,label+'/'+which+'/null',199)
        threshold=read(OUT/'freeze.json')['historical'][did][which]['threshold']
        detection=summarize_validation(pos,neg,nulls,threshold)
        detector_seconds=time.perf_counter()-start;start=time.perf_counter()
        full=a['values'].copy();full[c['idx']]=candidate;prediction=predict(did,name,full)
        np.savez_compressed(folder/'prediction.npz',prediction=prediction)
        with np.load(OUT/'controls'/did/name/'arrays.npz') as saved:raw=saved['raw_prediction'];rep=saved['represented_prediction']
        scopes={}
        for scope,ix in [('full',np.arange(len(full))),('affected',c['idx'])]:
            y=a['target'][ix];ps=dict(raw=raw[ix],represented=rep[ix],watermarked=prediction[ix]);ms={k:task_metrics(did,y,p) for k,p in ps.items()}
            cc={tag:changes(did,ps[b],ps[w],ms[b],ms[w]) for tag,b,w in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]}
            scopes[scope]=dict(scored_records=len(ix),metrics=ms,changes=cc)
        task_seconds=time.perf_counter()-start
        flat=candidate.reshape(-1,candidate.shape[-1]);bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10));delta=abs(decoded-c['matrix'])
        sd=c['rep'].std.copy();sd[sd==0]=1
        field_ok=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all() and
                      (not c['ints'] or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']]))))
        r.update(status='evaluated_including_failures',positive=pos,unmarked_control=neg,null_trials=nulls,detection=detection,
            method_parameters=obj.p,method_capability=obj.capability,information_bits=obj.information_bits,original_required=obj.capability['original_access'],
            side_bytes=(folder/'side.json').stat().st_size,field_constraints_pass=field_ok,budget_pass=bool((delta<=bound).all()),
            support_samples=len(c['idx']),full_scored_samples=len(a['target']),watermark_nrmse=float(np.sqrt(np.mean(((candidate-c['represented'])/sd)**2))),
            max_tick_change=float(delta.max()),diagnostics=diagnostics(did,c['raw'],c['represented'],candidate),embedding_diagnostics=diag,
            scopes=scopes,embed_and_save_seconds=embed_seconds,detector_with_nulls_seconds=detector_seconds,task_seconds=task_seconds,
            historical_threshold_source=read(OUT/'freeze.json')['historical'][did][which]['calibration_records'],
            scope='New input block at frozen parameters; same data source. Separate data-block and key repetitions. No application tolerance assigned.')
    except Exception as exc:
        r.update(status='execution_error',error=repr(exc),traceback=traceback.format_exc())
    r['artifacts']={p.name:sha(p) for p in folder.iterdir() if p.name!='record.json'}
    r['seconds']=time.perf_counter()-tick;write(path,r)
    return dict(dataset=did,block=name,method=which,repeat=repeat,status=r['status'],seconds=r['seconds'],
        detection_pass=r.get('detection',{}).get('detection_checks_pass'),error=r.get('error'))


def run(workers):
    check_runtime()
    blocks=[(p.parent.parent.name,p.parent.name) for p in paths()]
    for did,name in blocks:controls(did,name)
    jobs=[(d,b,m,r) for d,b in blocks for m in read(CFG)['methods'] for r in range(3)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,*j) for j in jobs]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='freeze':freeze()
    else:run(args.workers)
