"""Prepare three historical numeric tables for frozen-model inference (v4).

Old splits are reused, but old training-data-watermark task results are not pooled:
this protocol scores modified development/calibration/validation inputs using a
single model fitted only to original training inputs.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.tasks import binary_metrics
BASE=ROOT/'data/derived/legacy_uniform_v4'
PHASES={'train':0,'development':1,'calibration':2,'validation':3}
SPLITS={'train':0,'development':1,'calibration':2,'test':3}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(path,delimiter=','):
    with Path(path).open() as f:return list(csv.DictReader(f,delimiter=delimiter))
def fingerprint(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read_inputs(did):
    if did=='D01':
        path=ROOT/'data/processed/benchmark/D01_credit_default.csv';r=rows(path)
        names=['LIMIT_BAL',*[f'BILL_AMT{i}' for i in range(1,7)],*[f'PAY_AMT{i}' for i in range(1,7)]]
        cats=['SEX','EDUCATION','MARRIAGE','PAY_0',*[f'PAY_{i}' for i in range(2,7)]]
        context=np.array([[float(v['AGE'])] for v in r]);cat=np.array([[v[c] for c in cats] for v in r])
        values=np.array([[float(v[c]) for c in names] for v in r]);target=np.array([float(v['default.payment.next.month']) for v in r])
        split=np.array([SPLITS[v['benchmark_split']] for v in r],np.int8);ids=np.array([v['ID'] for v in r]);groups=np.array([v['benchmark_group'] for v in r])
        meta=dict(name='UCI Credit Default',task_kind='binary_classification',domain='general',units=['NT dollar']*len(names),
          integer_columns=names,lower_bounds={n:1 if n=='LIMIT_BAL' else 0 if n.startswith('PAY_AMT') else None for n in names},
          upper_bounds={},protected_numeric_fields=['AGE'],protected_categorical_fields=cats,
          protected_fields=['ID','AGE',*cats,'default.payment.next.month','benchmark_group','benchmark_split'],
          rcv_reference_field='BILL_AMT2',rcv_target_field='BILL_AMT1',
          source_url='https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients',
          selection='all 30000 official source rows; monetary fields mutable; negative bill balances retained',
          split_policy='unchanged legacy grouped 60/10/10/20 ordering; identical all-23-predictor groups share split',
          historical_change='old protocol modified training data and retrained; v4 modifies phase inputs and uses fixed clean training model')
        paths=[path,*[p for p in (ROOT/'data/raw/uci_credit_default_350').iterdir() if p.is_file()]]
    elif did=='D03':
        path=ROOT/'data/processed/benchmark/D03_bike_hourly_lags.csv';r=rows(path)
        names=[f'cnt_lag_{h}h' for h in [1,2,3,24,48,168]];cats=['hr','weekday','mnth','holiday','workingday','season']
        values=np.array([[float(v[c]) for c in names] for v in r]);target=np.array([float(v['target_cnt']) for v in r])
        context=np.empty((len(r),0));cat=np.array([[v[c] for c in cats] for v in r]);split=np.array([SPLITS[v['benchmark_split']] for v in r],np.int8)
        ids=np.array([v['record_id'] for v in r]);groups=ids.copy()
        meta=dict(name='UCI Bike Sharing derived lag table',task_kind='regression',domain='general',units=['rental count']*len(names),
          integer_columns=names,lower_bounds={n:0 for n in names},upper_bounds={},protected_numeric_fields=[],protected_categorical_fields=cats,
          protected_fields=['record_id','timestamp','target_cnt','benchmark_split',*cats],
          rcv_reference_field='cnt_lag_2h',rcv_target_field='cnt_lag_1h',
          source_url='https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
          selection='all legacy exact-lag eligible rows from 17379 raw hourly records, after missing-lag exclusions and 168h split embargo',
          split_policy='legacy chronological boundaries 2012-03-01/05-01/07-01 with 168h embargo',
          watermark_object='materialized six-field lag feature table; not original hourly record release',
          cross_row_lag_consistency_enforced=False,sequence_length=None,
          historical_change='same legacy derived-table object and split; now fixed-model phase-input inference rather than retraining on marked train rows',
          scope_limit='repeated copies of a source hour in different derived records can receive different modifications; no original-series release claim')
        paths=[path,*[p for p in (ROOT/'data/raw/uci_bike_sharing_275').iterdir() if p.is_file()]]
    else:
        assert did=='D08';raw=ROOT/'data/raw/wine_quality_186';r=[];colors=[]
        for color in ('red','white'):
            part=rows(raw/f'winequality-{color}.csv',';');r.extend(part);colors.extend([color]*len(part))
        names=list(r[0])[:-1];values=np.array([[float(v[c]) for c in names] for v in r]);target=np.array([float(v['quality']) for v in r])
        old=ROOT/'data/processed/benchmark/dataset_expansion_v1/D08.npz'
        with np.load(old,allow_pickle=False) as f:
            split=np.array([SPLITS[v] for v in f['split'].astype(str)],np.int8);ids=f['row_ids'].astype(str).copy();old_ticks=f['values'].copy();q=f['physical_quantum'].copy()
            assert np.array_equal(np.rint(values/q).astype(np.int64),old_ticks)
        context=np.empty((len(r),0));cat=np.array(colors)[:,None];groups=np.array([hashlib.sha256(t.tobytes()+c.encode()).hexdigest() for t,c in zip(old_ticks,colors)])
        meta=dict(name='UCI Wine Quality red and white',task_kind='regression',domain='general',units=['source field unit']*len(names),
          integer_columns=[],lower_bounds={n:0 for n in names},upper_bounds={},protected_numeric_fields=[],protected_categorical_fields=['wine_type'],
          protected_fields=['quality','wine_type','row_ids','split'],rcv_reference_field='free sulfur dioxide',rcv_target_field='total sulfur dioxide',
          source_url='https://archive.ics.uci.edu/dataset/186/wine+quality',selection='all 1599 red plus 4898 white rows; original physical values preserved',
          split_policy='unchanged legacy grouping by quantized eleven predictors and protected color; group split 40/15/25/20',
          legacy_analysis_quantum=q.tolist(),legacy_quantized_grouping_only=True,
          historical_change='legacy grouping kept; old fixed analysis ticks replaced by original source float values; fixed-model inference replaces train-data retraining',
          scope_limit='red and white are one dataset family; source decimal precision is not an instrument accuracy or task tolerance')
        paths=[old,*[p for p in raw.iterdir() if p.is_file()]]
    assert np.isfinite(values).all() and np.isfinite(target).all()
    return dict(values=values,field_names=np.array(names),split=split,eligible=np.ones(len(values),bool),row_ids=ids,target=target,
                protected_numeric=context,protected_categorical=cat,group_ids=groups),meta,paths

def regression_metrics(y,p):
    error=p-y;den=float(np.sum((y-y.mean())**2))
    return dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),r2=1-float(error@error)/den if den else None)
def feature_matrix(a,x,model):
    numeric=np.column_stack([x,a['protected_numeric']]);return np.column_stack([np.ones(len(x)),(numeric-model['mean'])/model['std'],model['one_hot']])
@lru_cache(None)
def load(folder):
    folder=Path(folder)
    with np.load(folder/'prepared.npz',allow_pickle=False) as f:a=dict(f)
    with np.load(folder/'model.npz',allow_pickle=False) as f:m=dict(f)
    meta=json.loads((folder/'metadata.json').read_text());return a,m,meta

def evaluate(folder,values,phase='validation'):
    a,m,meta=load(str(Path(folder).resolve()));x=np.asarray(values,float)
    if x.shape!=a['values'].shape or not np.isfinite(x).all():raise ValueError('Candidate shape/nonfinite mismatch')
    idx=np.flatnonzero((a['split']==PHASES[phase])&a['eligible']);features=feature_matrix({k:v[idx] if isinstance(v,np.ndarray) and len(v)==len(x) else v for k,v in a.items()},x[idx],{**m,'one_hot':m['one_hot'][idx]})
    p=features@m['weights'];y=a['target'][idx]
    if meta['task_kind']=='binary_classification':
        p=expit(p);metrics=binary_metrics(y,p)
    else:metrics=regression_metrics(y,p)
    return dict(prediction=p,truth=y,row_indices=idx,metrics=metrics,
                task_constraints=dict(finite_predictions=bool(np.isfinite(p).all()),negative_predictions=int(np.sum(p<0)) if meta['task_kind']=='regression' else 0,
                judgment='not_assigned_without_registered_use_requirements',fixed_model=True,protected_targets=True))

def prepare(did):
    folder=BASE/did
    if (folder/'metadata.json').exists():
        a,_,meta=load(str(folder));print(json.dumps(dict(dataset=did,reuse=True,shape=list(a['values'].shape),baseline=meta['baselines']),ensure_ascii=False),flush=True);return
    folder.mkdir(parents=True,exist_ok=True);a,meta,paths=read_inputs(did);train=a['split']==0
    # Check duplicate group assignment before fitting; groups are protected.
    mapping={}
    for g,s in zip(a['group_ids'],a['split']):
        if g in mapping and mapping[g]!=s:raise AssertionError('Group crosses split')
        mapping[g]=s
    numeric=np.column_stack([a['values'],a['protected_numeric']]);mean=numeric[train].mean(0);std=numeric[train].std(0);std[std==0]=1
    blocks=[];vocab={}
    for j,name in enumerate(meta['protected_categorical_fields']):
        known=np.unique(a['protected_categorical'][train,j]);vocab[name]=known.tolist();c=a['protected_categorical'][:,j]
        blocks.extend([(c[:,None]==known[None,:]).astype(float),(~np.isin(c,known)).astype(float)[:,None]])
    one_hot=np.column_stack(blocks) if blocks else np.empty((len(numeric),0));model=dict(mean=mean,std=std,one_hot=one_hot)
    xx=feature_matrix(a,a['values'],model)[train];yy=a['target'][train];penalty=np.r_[0.,np.ones(xx.shape[1]-1)]
    if meta['task_kind']=='binary_classification':
        def objective(w):
            z=xx@w;return np.logaddexp(0,z).sum()-yy@z+.5*np.sum(penalty*w*w),xx.T@(expit(z)-yy)+penalty*w
        result=minimize(objective,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-12))
        if not result.success:raise RuntimeError('Training did not converge: '+str(result.message))
        weights=result.x;meta['optimizer']=dict(success=True,iterations=int(result.nit),objective=float(result.fun),gradient_inf=float(abs(result.jac).max()),maxiter=3000)
    else:weights=np.linalg.solve(xx.T@xx+np.diag(penalty),xx.T@yy)
    model['weights']=weights;np.savez_compressed(folder/'prepared.npz',**a);np.savez_compressed(folder/'model.npz',**model)
    meta.update(id=did,version='legacy-uniform-v4',shape=list(a['values'].shape),field_names=a['field_names'].tolist(),
       integer_fields=meta['integer_columns'],integer_column_indices=[a['field_names'].tolist().index(n) for n in meta['integer_columns']],
       phase_counts={k:int((a['split']==v).sum()) for k,v in PHASES.items()},training_only=True,fixed_threshold=.5 if did=='D01' else None,
       model='L2=1 logistic regression' if did=='D01' else 'L2=1 ridge regression',standardization='original training only',categorical_vocabulary=vocab,
       task_scenario='fixed clean training model; candidate phase input inference; target/context unchanged',
       source_files={str(p.relative_to(ROOT)):sha(p) for p in paths},split_sha256=fingerprint(a['split']),row_ids_sha256=fingerprint(a['row_ids']),
       group_sha256=fingerprint(a['group_ids']),prepared_sha256=sha(folder/'prepared.npz'),model_sha256=sha(folder/'model.npz'),
       code_sha256=sha(Path(__file__)),duplicate_groups_crossing_split=0,created_date_Asia_Shanghai='2026-10-23')
    if did=='D03':
        meta['raw_source_support_overlap']={};r=rows(ROOT/'data/processed/benchmark/D03_bike_hourly_lags.csv');times=np.array([np.datetime64(v['timestamp'],'h').astype(int) for v in r]);supports={k:set((times[a['split']==v,None]-np.array([0,1,2,3,24,48,168])).ravel().tolist()) for k,v in PHASES.items()}
        for i,k in enumerate(PHASES):
            for j,l in enumerate(PHASES):
                if i<j:meta['raw_source_support_overlap'][k+'|'+l]=len(supports[k]&supports[l])
        assert not any(meta['raw_source_support_overlap'].values())
    write(folder/'metadata.json',meta);load.cache_clear();baselines={};controls={}
    for phase in PHASES:
        result=evaluate(folder,a['values'],phase);baselines[phase]=result['metrics'];idx=result['row_indices'];y=result['truth']
        if did=='D01':constant=np.full(len(idx),a['target'][train].mean());dummy=binary_metrics(y,constant)
        else:constant=np.full(len(idx),a['target'][train].mean());dummy=regression_metrics(y,constant)
        baselines[phase]['constant_baseline']=dummy
        controls.update({phase+'_prediction':result['prediction'],phase+'_truth':y,phase+'_row_indices':idx})
    np.savez_compressed(folder/'baseline_predictions.npz',**controls);meta['baselines']=baselines;meta['baseline_predictions_sha256']=sha(folder/'baseline_predictions.npz');write(folder/'metadata.json',meta);load.cache_clear()
    print(json.dumps(dict(dataset=did,shape=meta['shape'],phase_counts=meta['phase_counts'],validation=baselines['validation']),ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['D01','D03','D08']);args=p.parse_args()
    for did in args.datasets:prepare(did)
