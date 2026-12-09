"""One entry for seven clean task baselines and staged numerical watermark runs.

Development is an interface check only. Calibration and validation are explicit
separate invocations; a development detection score is never a validity claim.
"""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from watermark.benchmark.datasets import Dataset
from watermark.benchmark.methods import Method
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation

OUT=ROOT/'results/rp1_numerical_expansion_v1'
CONFIG=ROOT/'configs/rp1/numerical_expansion_v1/batch.json'
IDS={'D11':'online_shoppers','D12':'shuttle','D13':'concrete','D14':'har','D15':'hydraulic','D16':'appliances','D17':'D17'}
PHASES={'train':0,'development':1,'calibration':2,'validation':3}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def clean(o):
    if isinstance(o,np.ndarray): return o.tolist()
    if isinstance(o,np.generic): return o.item()
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)):return [clean(v) for v in o]
    return o

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def read(p): return json.loads(Path(p).read_text())

def entry(did):return ROOT/'data/derived/numerical_expansion_v1'/IDS[did]

def load(did):
    with np.load(entry(did)/'prepared.npz',allow_pickle=False) as f: a=dict(f)
    return a,read(entry(did)/'metadata.json')

def task(did,values,phase):
    if did in ('D11','D12','D13'):
        mod=importlib.import_module('watermark.benchmark.numerical_tabular_v1')
        r=mod.evaluate(entry(did),values,phase=phase)
    elif did in ('D14','D15','D16'):
        mod=importlib.import_module('watermark.benchmark.numerical_timeseries_v1')
        raw=mod.evaluate(entry(did),values,phase=phase,return_arrays=True)
        r=dict(metrics=raw['phases'][phase],**raw['arrays'][phase])
    else:
        mod=importlib.import_module('scripts.rp1.prepare_numerical_materials_v1')
        r=mod.evaluate(entry(did),values,phase=phase)
    return r

def constraints(meta,names):
    c=meta.get('constraints',{})
    if not isinstance(c,dict): c={}
    ints=c.get('integer_columns',meta.get('integer_column_indices',meta.get('integer_columns',[])))
    ints=[names.index(i) if isinstance(i,str) else i for i in ints]
    def bound(key,default):
        b=c.get(key,meta.get(key,{}))
        if isinstance(b,dict):return np.array([default if b.get(n) is None else b[n] for n in names],float)
        return np.array([default if v is None else v for v in b],float) if b else np.full(len(names),default)
    low,high=bound('lower_bounds',-np.inf),bound('upper_bounds',np.inf)
    if meta.get('id')=='D17':low[:]=0
    return ints,low,high

def compile_config():
    ds=[]
    for did in IDS:
        a,m=load(did); x=a['values']; names=a['field_names'].tolist()
        ints,low,high=constraints(m,names)
        ds.append(dict(id=did,name=m.get('name',IDS[did]),directory=str(entry(did).relative_to(ROOT)),
            shape=list(x.shape),field_names=names,integer_columns=ints,
            lower_bounds=[None if np.isneginf(v) else v for v in low],
            upper_bounds=[None if np.isposinf(v) else v for v in high],
            files={str(p.relative_to(ROOT)):sha(p) for p in [entry(did)/'prepared.npz',entry(did)/'model.npz',entry(did)/'metadata.json']},
            task_scenario='fixed_clean_model_inference; candidate features recomputed',
            scope='numeric values only; labels, categories, IDs, coordinates and splits protected'))
    code=[Path(__file__),ROOT/'scripts/rp1/prepare_numerical_materials_v1.py',
          ROOT/'src/watermark/benchmark/numerical_tabular_v1.py',ROOT/'src/watermark/benchmark/numerical_timeseries_v1.py',
          ROOT/'src/watermark/benchmark/methods.py',ROOT/'scripts/rp1/tabularmark_v3.py',ROOT/'SciWaterBench/owb/methods.py',
          ROOT/'SciWaterBench/owb/keys.py',ROOT/'SciWaterBench/owb/payload.py',ROOT/'SciWaterBench/owb/fast_hash.so',
          ROOT/'src/watermark/payload.py',
          ROOT/'src/watermark/benchmark/runner.py',ROOT/'src/watermark/benchmark/detection_protocol.py']
    cfg=dict(version='numerical-batch-v1',datasets=ds,
        methods=[dict(name='TabularMark',literature_id='N15',group='numerical_table_adaptation',information_bits=0,original_required=True),
                 dict(name='QIM',literature_id='N02',group='generic_numeric_mechanism_reference',information_bits=64,coded_bits=240,original_required=False)],
        budgets_training_std=[.001,.01,.05],budget_meaning='engineering L-infinity bound per field; no scientific usability threshold',
        tabularmark=dict(key_cells=256,bins=500),
        numerical_adapter='divide each channel by clean-training std, embed, invert only actual deltas; apply declared integer/range constraints; freeze constant channels',
        sequence_adapter='pointwise scalar mechanism on values; original windows, row identities and channels retained; not a temporal-method implementation',
        repeats=dict(development=1,calibration=3,validation=3),negative_families=dict(calibration=99,validation=199),
        calibration_rule='pool calibration negatives and correct-key clean controls; nextafter(max,+inf); no validation tuning',
        false_rate_target=.05,conditional_false_rate_only=True,global_fpr_claim=False,
        root_seed='rp1-numerical-expansion-v1-public-research-seed',
        code={str(p.relative_to(ROOT)):sha(p) for p in code},
        completion='prepared; development checks may be run; calibration and validation are separate stages')
    write(CONFIG,cfg)
    return cfg

def verify_lock(cfg):
    for rel,h in cfg['code'].items():
        if sha(ROOT/rel)!=h: raise ValueError('Frozen code changed: '+rel)
    for d in cfg['datasets']:
        for rel,h in d['files'].items():
            if sha(ROOT/rel)!=h: raise ValueError('Frozen dataset changed: '+rel)

def contract_checks():
    result=[]
    for did in IDS:
        a,m=load(did);x=a['values']; split=a['split']
        assert x.dtype.kind in 'if' and np.isfinite(x).all()
        assert len(x)==len(split)==len(a['target'])
        assert set(range(4))<=set(split.tolist())
        r=task(did,x,'validation')
        pred=np.asarray(r['prediction'])
        assert len(pred)>0 and np.isfinite(pred).all()
        expected=m['task_metrics']
        if 'validation' in expected:expected=expected['validation']
        checked=[]
        for k in ('accuracy','macro_f1','rmse','mae','r2','auroc'):
            if k in expected and k in r['metrics']:
                assert np.isclose(expected[k],r['metrics'][k],rtol=1e-12,atol=1e-12),(did,k)
                checked.append(k)
        assert checked,(did,'missing baseline match')
        invalid_rejected=False
        try:task(did,x[:-1],'validation')
        except ValueError:invalid_rejected=True
        assert invalid_rejected
        group_overlap=None
        if 'group_ids' in a:
            groups=[set(a['group_ids'][split==s].astype(str)) for s in range(4)]
            group_overlap=sum(len(groups[i]&groups[j]) for i in range(4) for j in range(i))
            assert group_overlap==0
        np.savez_compressed(OUT/f'{did}_baseline_replay.npz',prediction=pred)
        result.append(dict(id=did,shape=list(x.shape),baseline_metrics=r['metrics'],baseline_matched_fields=checked,
            invalid_shape_rejected=invalid_rejected,group_overlap=group_overlap,
            split_counts={k:int((split==v).sum()) for k,v in PHASES.items()},status='clean_task_replayed'))
    write(OUT/'contract_checks.json',result)
    return result

def one(cfg,did,name,phase,bi,repeat):
    started=time.monotonic(); folder=OUT/'execution'/phase/did/name/f'b{bi}'/f'r{repeat}'
    recpath=folder/'record.json'; digest=sha(CONFIG)
    if recpath.exists():
        old=read(recpath)
        if old['configuration_sha256']!=digest or sha(folder/'candidate_delta.npz')!=old['candidate_sha256']:
            raise ValueError('Existing result differs from frozen run; choose a new protocol version')
        if any(old[k]!=v for k,v in dict(dataset=did,method=name,phase=phase,budget_index=bi,repeat=repeat).items()):
            raise ValueError('Existing record identity mismatch')
        if sha(folder/'task_prediction.npz')!=old['task_prediction_sha256']:
            raise ValueError('Task prediction changed or missing')
        for rel,h in old.get('calibration_records',{}).items():
            if sha(ROOT/rel)!=h:raise ValueError('Referenced calibration changed')
        return old
    calpaths=[OUT/'execution'/'calibration'/did/name/f'b{bi}'/f'r{r}'/'record.json' for r in range(3)]
    if phase=='validation':
        if not all(p.exists() for p in calpaths):raise ValueError('Three matching calibration records required before validation')
        cal=[read(p) for p in calpaths]
        assert all(r['configuration_sha256']==digest for r in cal)
    a,meta=load(did);x=a['values'];mask=a['split']==PHASES[phase];shape=x[mask].shape;channels=x.shape[-1]
    train=x[a['split']==0].reshape(-1,channels);scale=train.std(0);constant=scale==0;scale[constant]=1.
    physical=x[mask].reshape(-1,channels);original=physical/scale
    names=a['field_names'].astype(str);step=cfg['budgets_training_std'][bi]
    params=dict(p=step,nw=min(cfg['tabularmark']['key_cells'],original.size),k=500) if name=='TabularMark' else dict(strength=2*step)
    view=Dataset(config=dict(id=did+'/numeric-values-v1',kind='npz'),values=original,
                 metadata=dict(row_ids=np.array([f'{did}/{phase}/{i}' for i in range(len(original))]),column_ids=names),
                 source=entry(did)/'prepared.npz',source_hash=sha(entry(did)/'prepared.npz'),raw=None)
    method=Method(name,params,view,8)
    label=f'{did}/{phase}/r{repeat}'
    root=hashlib.sha256(cfg['root_seed'].encode()).digest()
    key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/message').digest()[:8]
    proposed,side,diag=method.embed(original,key,payload)
    delta=(proposed-original)*scale
    candidate=physical+np.clip(delta,-step*scale,step*scale)
    ints,low,high=constraints(meta,names.tolist())
    candidate=np.clip(candidate,low,high)
    if ints:candidate[:,ints]=np.rint(candidate[:,ints])
    # Integer projection may exceed a sub-unit budget: retain the original cell.
    invalid=abs(candidate-physical)>step*scale*(1+1e-10)
    candidate[invalid]=physical[invalid];candidate[:,constant]=physical[:,constant]
    candidate=candidate.astype(x.dtype)
    full=x.copy();full[mask]=candidate.reshape(shape)
    idx=np.flatnonzero(full.ravel()!=x.ravel())
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'candidate_delta.npz',indices=idx,values=full.ravel()[idx],shape=np.array(x.shape))
    with np.load(folder/'candidate_delta.npz',allow_pickle=False) as f:
        saved=x.copy();saved.ravel()[f['indices']]=f['values']
    assert np.array_equal(saved,full)
    decoded_values=saved[mask].reshape(-1,channels)/scale
    positive=detect_case(method,original,decoded_values,side,key,payload)
    control=detect_case(method,original,original,side,key,payload)
    tr=task(did,saved,phase)
    np.savez_compressed(folder/'task_prediction.npz',prediction=tr['prediction'])
    quality=dict(changed_values=len(idx),eligible_values=int(physical.size),
                 changed_fraction=float(len(idx)/physical.size),
                 normalized_rmse=float(np.sqrt(np.mean(((candidate-physical)/scale)**2))),
                 max_normalized_error=float(np.max(abs(candidate-physical)/scale)),
                 per_field_rmse=np.sqrt(np.mean((candidate-physical)**2,axis=0)),
                 constraint_reversions=int(invalid.sum()),constant_channels_frozen=int(constant.sum()))
    rec=dict(dataset=did,method=name,phase=phase,budget_index=bi,budget_training_std=step,repeat=repeat,
             configuration_sha256=digest,input_sha256=view.source_hash,candidate_sha256=sha(folder/'candidate_delta.npz'),
             task_prediction_sha256=sha(folder/'task_prediction.npz'),
             method_parameters=params,diagnostics=diag,quality=quality,positive=positive,unmarked_control=control,
             task_metrics=tr['metrics'],task_constraints=tr.get('constraints',tr.get('domain_diagnostics',{})),side_information=side,
             detector_original_required=method.capability['original_access'],information_bits=method.information_bits,
             status='development_interface_only' if phase=='development' else 'calibrated_record',
             baseline_scope='fixed model; no retraining, attacks, or global FPR claim')
    rec['declared_field_constraints_pass']=bool(np.isfinite(candidate).all() and
        np.all(candidate>=low) and np.all(candidate<=high) and
        (not ints or np.array_equal(candidate[:,ints],np.rint(candidate[:,ints]))))
    if 'domain_diagnostics' in tr:
        rec['domain_constraints_pass']=bool(tr['domain_diagnostics']['nonnegative_violations']==0 and
                                            tr['domain_diagnostics']['std_above_range']==0)
    if phase!='development':
        rec['null_trials']=key_trials(method,original,decoded_values,side,payload,root,
                                    label+f'/{name}/b{bi}/null',cfg['negative_families'][phase])
    if phase=='validation':
        threshold=freeze_threshold(cal)
        rec['calibration_records']={str(p.relative_to(ROOT)):sha(p) for p in calpaths}
        rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],threshold,target=cfg['false_rate_target'])
        rec['status']='validation_complete_including_failures'
    rec['seconds']=time.monotonic()-started
    write(recpath,rec)
    return clean(rec)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','run'])
    p.add_argument('--phase',choices=['development','calibration','validation'],default='development')
    p.add_argument('--budget-index',type=int,choices=[0,1,2],default=1)
    p.add_argument('--datasets',nargs='*',choices=list(IDS));p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='prepare':
        compile_config();r=contract_checks();print(json.dumps(dict(prepared=len(r),configuration=str(CONFIG))));return
    cfg=read(CONFIG);verify_lock(cfg)
    if args.action=='check':print(json.dumps(dict(checked=len(contract_checks()))));return
    jobs=[(d,m['name'],r) for d in (args.datasets or IDS) for m in cfg['methods'] for r in range(cfg['repeats'][args.phase])]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,cfg,d,m,args.phase,args.budget_index,r) for d,m,r in jobs]
        for f in futures:
            r=f.result();print(json.dumps({k:r[k] for k in ['dataset','method','phase','status','quality']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
