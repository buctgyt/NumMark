"""Full-training-input watermarks; paired model fitting on a common clean test.

Frozen stages: prepare -> controls -> run. Existing experiments are read only.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'artifacts/task_model_validation_v1_deps'),str(ROOT),str(ROOT/'src')]
import joblib
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, log_loss, roc_auc_score, average_precision_score
from scripts.rp1 import covertype_expansion_v1 as cover
from scripts.rp1 import prepare_camels_v3 as camels
from scripts.rp1 import use_impact_v1 as u
from scripts.rp1.numerical_methods_v2 import clean
from watermark.benchmark.legacy_adapters_v4 import make_method
from watermark.benchmark.domain_methods_v5 import HGW
from watermark.benchmark.runner import detect_case, derive
from watermark.benchmark.detection_protocol import key_trials, summarize_validation

CFG=ROOT/'configs/rp1/training_use_v1/protocol.json'
OUT=ROOT/'results/rp1_training_use_v1'
REPORT=ROOT/'reports/rp1_training_use_v1'
DATA=ROOT/'data/derived/training_use_v1'
read,sha=cover.read,cover.sha

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.writing')
    tmp.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def stamp():return datetime.now(timezone.utc).isoformat()
def rel(path):return str(Path(path).relative_to(ROOT))
def digest(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()

@lru_cache(None)
def config():return read(CFG)
@lru_cache(None)
def data(did):return cover.data(did)[0]
@lru_cache(None)
def indices(did,phase):
    a=data(did);return np.flatnonzero((a['split']==phase)&a['eligible'])
@lru_cache(None)
def context(did):
    a=data(did);metadata=cover.data(did)[1];ix=indices(did,0)
    rep,fit,ints,lo,hi=cover.training(did)
    raw=a['values'][ix];ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype)
    rows=a['row_ids'][ix].astype(str);inner=int(np.prod(raw.shape[1:-1])) if raw.ndim>2 else 1
    ids=np.array([f'{did}/{row}/{j}' for row in rows for j in range(inner)])
    return dict(a=a,metadata=metadata,idx=ix,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,raw=raw,ticks=ticks,
                represented=represented,matrix=ticks.reshape(-1,raw.shape[-1]),ids=ids,names=a['field_names'],
                sequence_length=raw.shape[-2] if raw.ndim==3 else None)

def method(did,name):
    c=context(did);tag=did+'/training-use-v1/train'
    if name=='HGW':return HGW(c['matrix'],tag)
    return make_method(name,c['matrix'],c['ids'],c['names'],tag,c['fit'],c['metadata'],
                       budget_ticks=config()['budget_ticks'],sequence_length=c['sequence_length'])

def features(did,idx,values=None):
    a=data(did);x=a['values'][idx] if values is None else values
    return camels.features(x) if did=='D19' else np.column_stack([x,a['protected'][idx]])

def metrics(did,idx,p):
    a=data(did);y=a['target'][idx]
    if did=='D19':
        m=camels.metrics(y,p,a['basin_id'][idx]);m['error_abs_quantiles']=np.quantile(abs(p-y),[.5,.95,.99,1]).tolist();return m
    classes=np.unique(a['target'][indices(did,0)]);label=classes[p.argmax(1)]
    m=dict(n=len(y),accuracy=float(accuracy_score(y,label)),macro_f1=float(f1_score(y,label,labels=classes,average='macro',zero_division=0)),
           classes=classes.tolist(),class_counts=[int(np.sum(y==v)) for v in classes],
           recall=recall_score(y,label,labels=classes,average=None,zero_division=0).tolist(),
           class_f1=f1_score(y,label,labels=classes,average=None,zero_division=0).tolist(),
           confusion_matrix=confusion_matrix(y,label,labels=classes).tolist(),log_loss=float(log_loss(y,p,labels=classes)))
    m['zero_recall_classes']=[int(v) for v,n,r in zip(classes,m['class_counts'],m['recall']) if n>0 and r==0]
    if len(classes)==2:m.update(auroc=float(roc_auc_score(y,p[:,1])),average_precision=float(average_precision_score(y,p[:,1])))
    return m

def compare(did,idx,before,after):
    bm,am=metrics(did,idx,before),metrics(did,idx,after);delta=after-before
    out=dict(output_rmse=float(np.sqrt(np.mean(delta**2))),output_abs_quantiles=np.quantile(abs(delta),[.5,.95,.99,1]).tolist(),
             outputs_identical=bool(np.array_equal(before,after)))
    if did=='D19':
        out.update(primary_degradation=am['rmse']-bm['rmse'],mae_degradation=am['mae_mm_day']-bm['mae_mm_day'],
                   per_basin_rmse_degradation={b:am['per_basin'][b]['rmse_mm_day']-bm['per_basin'][b]['rmse_mm_day'] for b in bm['per_basin']})
    else:
        a,b=before.argmax(1),after.argmax(1);y=data(did)['target'][idx]
        out.update(primary_degradation=bm['macro_f1']-am['macro_f1'],accuracy_degradation=bm['accuracy']-am['accuracy'],
                   label_changes=int(np.sum(a!=b)),label_change_fraction=float(np.mean(a!=b)),
                   harmed_correct_predictions=int(np.sum((a==y)&(b!=y))),repaired_wrong_predictions=int(np.sum((a!=y)&(b==y))))
    out['primary_no_degradation']=out['primary_degradation']<=1e-12
    return out

def model_seeds(did):return [0] if did=='D19' else config()['training_seeds']

def fit_model(did,x,y,seed):
    if did!='D19':
        m=ExtraTreesClassifier(**config()['classification_model']['parameters'],random_state=seed)
        m.fit(x,y);return m
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1
    z=np.c_[np.ones(len(x)),(x-mean)/scale]
    penalty=np.eye(z.shape[1])*config()['regression_model']['alpha'];penalty[0,0]=0
    return dict(mean=mean,scale=scale,weights=np.linalg.solve(z.T@z+penalty,z.T@y))

def predict(did,model,x):
    if did!='D19':return model.predict_proba(x)
    z=np.c_[np.ones(len(x)),(x-model['mean'])/model['scale']]
    return np.maximum(z@model['weights'],0)

def check_inputs():
    r=read(OUT/'input_receipt.json')
    for path,h in r['sources'].items():assert sha(ROOT/path)==h,path
    return r

def check_record(path):
    r=read(path);assert r['protocol_sha256']==sha(CFG)
    for p,h in r.get('artifacts',{}).items():assert sha(ROOT/p)==h,p
    return r

def fit_saved(did,values,seed,folder,aliases=()):
    path=folder/'record.json'
    if path.exists():return check_record(path)
    folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    tr=indices(did,0);x=features(did,tr,values);y=data(did)['target'][tr];xh,yh=digest(x),digest(y)
    record=dict(dataset=did,model_seed=seed,protocol_sha256=sha(CFG),training_features_sha256=xh,training_target_sha256=yh,
                training_rows=len(tr),source_values_sha256=digest(values),created=stamp())
    for alias in aliases:
        other=check_record(alias)
        if (other['training_features_sha256'],other['training_target_sha256'],other['model_seed'])==(xh,yh,seed):
            record.update(fit_reused=True,alias_record=rel(alias),model=other['model'],prediction=other['prediction'],
                          development=other['development'],test=other['test'],fit_seconds=0,prediction_seconds=0,
                          model_size_bytes=other['model_size_bytes'],artifacts=other['artifacts'],seconds=time.perf_counter()-start)
            write(path,record);return record
    begin=time.perf_counter();model=fit_model(did,x,y,seed);fit_seconds=time.perf_counter()-begin
    joblib.dump(model,folder/'model.joblib',compress=3)
    # Re-open actual serialized model before scoring the same clean inputs.
    model=joblib.load(folder/'model.joblib');begin=time.perf_counter();preds={}
    for phase,label in [(1,'development'),(3,'test')]:
        idx=indices(did,phase);preds[label]=predict(did,model,features(did,idx));record[label]=metrics(did,idx,preds[label])
    prediction_seconds=time.perf_counter()-begin
    np.savez_compressed(folder/'prediction.npz',**preds,development_indices=indices(did,1),test_indices=indices(did,3))
    record.update(fit_reused=False,model=rel(folder/'model.joblib'),prediction=rel(folder/'prediction.npz'),fit_seconds=fit_seconds,
                  prediction_seconds=prediction_seconds,model_size_bytes=(folder/'model.joblib').stat().st_size,
                  artifacts={rel(folder/n):sha(folder/n) for n in ('model.joblib','prediction.npz')},seconds=time.perf_counter()-start)
    write(path,record);return record

def prepare():
    if (OUT/'input_receipt.json').exists():check_inputs();print('REUSED_FROZEN_PROTOCOL');return
    cfg=config();sources={CFG,Path(__file__),ROOT/cfg['existing_main_table'],ROOT/cfg['historical_details']}
    sources.update((ROOT/'src/watermark').rglob('*.py'))
    sources.update(p for p in (ROOT/'SciWaterBench/owb').iterdir() if p.suffix in ('.py','.so'))
    sources.update(ROOT/'scripts/rp1'/n for n in ('covertype_expansion_v1.py','domain_expansion_v5.py','prepare_camels_v3.py','prepare_covertype_v1.py','legacy_uniform_v4.py','scientific_expansion_v3.py','numerical_methods_v2.py','numerical_batch_v1.py','use_impact_v1.py'))
    old=read(ROOT/cfg['historical_details']);datasets={};historical={};compatibility=[]
    for did in cfg['datasets']:
        c=context(did);a=c['a'];directory=cover.directory(did)
        sources.update([directory/'prepared.npz',directory/'metadata.json'])
        ids_by_phase={k:set(a['row_ids'][indices(did,k)]) for k in range(4)}
        for i in range(4):
            for j in range(i):
                assert not ids_by_phase[i]&ids_by_phase[j]
                if 'group_ids' in a:assert not set(a['group_ids'][indices(did,i)])&set(a['group_ids'][indices(did,j)])
        if did=='D19':
            days=set()
            for row in a['row_ids']:
                basin,begin,end=str(row).split('/');start=np.datetime64(begin);stop=np.datetime64(end)
                keys={(basin,str(t)) for t in np.arange(start,stop+np.timedelta64(1,'D'),dtype='datetime64[D]')}
                assert len(keys)==33 and not keys&days;days.update(keys)
        folder=DATA/did;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'training_control.npz',indices=c['idx'],represented=c['represented'])
        sources.add(folder/'training_control.npz')
        datasets[did]=dict(split_rows={str(k):len(indices(did,k)) for k in range(4)},training_shape=list(c['raw'].shape),
             row_id_digests={str(k):digest(a['row_ids'][indices(did,k)]) for k in range(4)},
             training_target_sha256=digest(a['target'][c['idx']]),protected_sha256=digest(a['protected']) if 'protected' in a else None,
             representation=c['rep'].to_dict(),train_raw_equals_represented=bool(np.array_equal(c['raw'],c['represented'])),
             model_seeds=model_seeds(did),test_is_historically_examined=True)
        for name in cfg['methods']:
            obj=method(did,name);assert obj.information_bits==64 and not obj.capability['original_access']
            compatibility.append(dict(dataset=did,method=name,parameters=obj.p,capability=obj.capability,status='compatible'))
            matches=[r for r in old if r['dataset']==did and r['method']==name];assert len(matches)==3
            records=[ROOT/r['record'] for r in sorted(matches,key=lambda x:x['repeat'])];first=read(records[0])
            threshold=(first['validation'] if did=='D24' else first['detection_validation'])['threshold']
            cal=[records[0].parents[2]/'calibration'/f'r{k}'/'record.json' for k in range(3)]
            assert all(p.exists() for p in cal)
            sources.update(records+cal)
            historical[did+'/'+name]=dict(threshold=threshold,records=[rel(p) for p in records],calibration_records=[rel(p) for p in cal],
                old_method_parameters=first['method_parameters'],old_detection_pass=[r['detection_pass'] for r in matches])
    write(OUT/'input_receipt.json',dict(created=stamp(),protocol_sha256=sha(CFG),datasets=datasets,historical=historical,
        compatibility=compatibility,expected_embeddings=36,expected_paired_model_results=84,
        sources={rel(p):sha(p) for p in sorted(sources)},environment=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__),
        note='Frozen before any new task fit, embedding, or final-test score. Historical clean test reused, not fresh blind confirmation.'))
    print(json.dumps(dict(stage='prepared',datasets=datasets),ensure_ascii=False),flush=True)

def control_job(did,seed):
    c=context(did);base=OUT/'controls'/did/f's{seed}'
    raw=fit_saved(did,c['raw'],seed,base/'raw')
    represented=fit_saved(did,c['represented'],seed,base/'represented',aliases=[base/'raw/record.json'])
    return dict(dataset=did,seed=seed,stage='controls',raw_dev=raw['development'],represented_reused=represented['fit_reused'])

def controls(workers):
    check_inputs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(control_job,d,s) for d in config()['datasets'] for s in model_seeds(d)]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
    rows=[]
    for did in config()['datasets']:
        a=data(did);tr=indices(did,0);dev=indices(did,1);test=indices(did,3)
        for seed in model_seeds(did):
            raw=check_record(OUT/'controls'/did/f's{seed}'/'raw/record.json')
            simple={}
            for tag,ix in [('development',dev),('test',test)]:
                if did=='D19':p=a['values'][ix,-1,5]
                else:
                    y=a['target'][tr];classes=np.unique(y);label=int(np.bincount(y).argmax());p=np.tile(np.eye(len(classes))[label],(len(ix),1))
                simple[tag]=metrics(did,ix,p)
            key=config()['primary_metrics'][did];better=raw['development'][key]<simple['development'][key] if did=='D19' else raw['development'][key]>simple['development'][key]
            rows.append(dict(dataset=did,model_seed=seed,raw=raw,reference=simple,development_better_than_simple=better,
                             reference_name='last_observed_flow' if did=='D19' else 'training_majority'))
    write(OUT/'baseline_check.json',dict(rows=rows,selection='Parameters remained fixed; no test-based tuning or exclusions',all_development_better_than_simple=all(r['development_better_than_simple'] for r in rows)))

def credentials(did,repeat):
    root=hashlib.sha256(config()['root_seed'].encode()).digest()
    return derive(root,f'{did}/watermark/{repeat}/key'),derive(root,f'{did}/watermark/{repeat}/payload')[:8],root

def artifact_record(did,name,repeat,folder):
    path=folder/'embedding.json'
    if path.exists():return check_record(path)
    c=context(did);obj=method(did,name);key,payload,root=credentials(did,repeat)
    folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    proposed,side,diag=obj.embed(c['matrix'],key,payload)
    projected=c['rep'].project(proposed.reshape(c['ticks'].shape),c['ticks'],config()['budget_ticks'])
    candidate=c['rep'].decode(projected).astype(c['raw'].dtype)
    np.savez_compressed(folder/'candidate.npz',indices=c['idx'],values=candidate);write(folder/'side.json',side)
    candidate=np.load(folder/'candidate.npz',allow_pickle=False)['values'];side=read(folder/'side.json')
    embedding_seconds=time.perf_counter()-start;start=time.perf_counter();encoded=c['rep'].encode(candidate).reshape(c['matrix'].shape)
    positive=detect_case(obj,c['matrix'],encoded,side,key,payload);unmarked=detect_case(obj,c['matrix'],c['matrix'],side,key,payload)
    trials=key_trials(obj,c['matrix'],encoded,side,payload,root,f'{did}/{name}/{repeat}/training/null',config()['detection']['wrong_key_families'])
    hist=read(OUT/'input_receipt.json')['historical'][did+'/'+name]
    detection=summarize_validation(positive,unmarked,trials,hist['threshold'],config()['detection']['false_rate_target'])
    detection_seconds=time.perf_counter()-start;flat=candidate.reshape(-1,candidate.shape[-1]);delta=candidate-c['represented']
    bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10));sd=c['rep'].std.copy();sd[sd==0]=1
    constraints=dict(finite=bool(np.isfinite(candidate).all()),field_bounds=bool((flat>=c['lo']).all() and (flat<=c['hi']).all()),
        integers=bool(not c['ints'] or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']]))),
        protected_fields_unchanged=True,labels_unchanged=True,budget=bool((abs(encoded-c['matrix'])<=bound).all()))
    domain={}
    if did=='D19':
        for tag,values in [('raw',c['raw']),('represented',c['represented']),('watermarked',candidate)]:domain[tag]=camels.constraints(values)
        before=c['represented'][...,3]>c['represented'][...,2];after=candidate[...,3]>candidate[...,2]
        domain['new_tmin_above_tmax']=int(np.sum(after&~before));domain['removed_tmin_above_tmax']=int(np.sum(before&~after))
    r=dict(dataset=did,method=name,watermark_repeat=repeat,status='evaluated_including_failures',protocol_sha256=sha(CFG),
        key_hex=key.hex(),payload_hex=payload.hex(),information_bits=64,method_parameters=obj.p,method_capability=obj.capability,
        positive=positive,unmarked_control=unmarked,null_trials=trials,detection=detection,historical_threshold_source=hist,
        constraints=constraints,domain_constraints=domain,side_bytes=(folder/'side.json').stat().st_size,
        support_training_records=len(c['idx']),support_scalar_cells=c['raw'].size,
        changed_scalar_cells=int(np.count_nonzero(delta)),changed_training_records=int(np.any(delta!=0,axis=tuple(range(1,delta.ndim))).sum()),
        watermark_nrmse=float(np.sqrt(np.mean((delta/sd)**2))),max_tick_change=float(abs(encoded-c['matrix']).max()),
        projection_changed_cells=int(np.count_nonzero(projected.reshape(proposed.shape)!=proposed)),embedding_diagnostics=diag,
        embed_save_seconds=embedding_seconds,detection_seconds=detection_seconds,
        artifacts={rel(folder/n):sha(folder/n) for n in ('candidate.npz','side.json')})
    write(path,r);return r

def one(did,name,repeat):
    folder=OUT/'execution'/did/name/f'r{repeat}';path=folder/'record.json';start=time.perf_counter()
    if path.exists():return dict(dataset=did,method=name,repeat=repeat,status=check_record(path)['status'],reused=True)
    try:
        emb=artifact_record(did,name,repeat,folder);candidate=np.load(folder/'candidate.npz',allow_pickle=False)['values'];rows=[]
        for seed in model_seeds(did):
            controls=OUT/'controls'/did/f's{seed}'
            fitted=fit_saved(did,candidate,seed,folder/f's{seed}',aliases=[controls/'represented/record.json',controls/'raw/record.json'])
            raw=check_record(controls/'raw/record.json');rep=check_record(controls/'represented/record.json')
            probs={tag:np.load(ROOT/rec['prediction'],allow_pickle=False)['test'] for tag,rec in [('raw',raw),('represented',rep),('watermarked',fitted)]}
            changes={tag:compare(did,indices(did,3),probs[b],probs[w]) for tag,b,w in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]}
            rows.append(dict(model_seed=seed,model_record=rel(folder/f's{seed}/record.json'),raw_model_record=rel(controls/'raw/record.json'),
                             represented_model_record=rel(controls/'represented/record.json'),metrics=dict(raw=raw['test'],represented=rep['test'],watermarked=fitted['test']),changes=changes))
        record=dict(dataset=did,method=name,watermark_repeat=repeat,status='complete_including_failures',protocol_sha256=sha(CFG),
            embedding_record=rel(folder/'embedding.json'),models=rows,seconds=time.perf_counter()-start,
            artifacts={rel(p):sha(p) for p in folder.rglob('*') if p.is_file() and p!=path})
        write(path,record)
        return dict(dataset=did,method=name,repeat=repeat,status=record['status'],detection_pass=emb['detection']['detection_checks_pass'],seconds=record['seconds'])
    except Exception as exc:
        write(folder/'error.json',dict(error=repr(exc),traceback=traceback.format_exc(),created=stamp()))
        raise

def run(workers):
    check_inputs();assert (OUT/'baseline_check.json').exists()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,d,m,r) for d in config()['datasets'] for m in config()['methods'] for r in range(config()['watermark_repeats'])]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
    check_inputs()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','controls','run']);p.add_argument('--workers',type=int,default=12);args=p.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='controls':controls(args.workers)
    else:run(args.workers)
