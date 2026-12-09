"""Three scientific datasets and expanded support; frozen per-dataset protocols."""
from pathlib import Path
import argparse,hashlib,importlib,json,sys,time,traceback
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_batch_v1 as old
from scripts.rp1.numerical_methods_v2 import clean,write,read,sha
from watermark.benchmark.legacy_adapters_v4 import fit_representation,make_method,NAMES
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
from watermark.benchmark.common import Incompatible
OUT=ROOT/'results/rp1_legacy_uniform_v4';CONFIG=ROOT/'configs/rp1/legacy_uniform_v4'
IDS=('D01','D03','D04','D07','D08','D09','D10');PHASES=old.PHASES
MODULES={'D01':'prepare_legacy_tables_v4','D03':'prepare_legacy_tables_v4','D08':'prepare_legacy_tables_v4','D09':'prepare_legacy_series_v4','D10':'prepare_legacy_series_v4','D04':'prepare_legacy_grids_v4','D07':'prepare_legacy_grids_v4'}
CACHE={}

def entry(did):return ROOT/'data/derived/legacy_uniform_v4'/did
@lru_cache(None)
def load(did):
    with np.load(entry(did)/'prepared.npz',allow_pickle=False) as f:a=dict(f)
    return a,read(entry(did)/'metadata.json')
def evaluate(did,values,phase):
    return importlib.import_module('scripts.rp1.'+MODULES[did]).evaluate(entry(did),values,phase=phase)
def constraints(metadata,names):
    ints,lo,hi=old.constraints(metadata,names)
    declared=metadata.get('constraints',{})
    if not isinstance(declared,dict):declared={}
    for field,bounds in declared.get('bounds',{}).items():
        j=names.index(field)
        if bounds[0] is not None:lo[j]=bounds[0]
        if bounds[1] is not None:hi[j]=bounds[1]
    return ints,lo,hi

@lru_cache(None)
def training(did):
    a,m=load(did);x=a['values'];names=a['field_names'].astype(str).tolist();ints,lo,hi=constraints(m,names)
    train=x[(a['split']==0)&a.get('eligible',np.ones(len(x),bool))]
    rep=fit_representation(train,names,ints,tuple(np.flatnonzero(lo==0)),dict(m,_field_bounds=(lo,hi)));flat=train.reshape(-1,len(names))
    fit=rep.encode(np.stack([flat.min(0),flat.max(0)]))
    return rep,fit,ints,lo,hi

def support_indices(did,a,phase):
    # All original phase rows are needed when lagged task inputs refer to history.
    if did in ('D09','D10'):return np.flatnonzero(a['split']==PHASES[phase])
    return np.flatnonzero((a['split']==PHASES[phase])&a.get('eligible',np.ones(len(a['split']),bool)))

def context(did,phase):
    tag=(did,phase)
    if tag in CACHE:return CACHE[tag]
    a,m=load(did);x=a['values'];rep,fit,ints,lo,hi=training(did);idx=support_indices(did,a,phase);raw=x[idx]
    if not len(idx):raise ValueError('Empty support')
    ticks=rep.encode(raw);represented=rep.decode(ticks).astype(x.dtype);matrix=ticks.reshape(-1,x.shape[-1])
    seq=x.shape[-2] if x.ndim>=3 else None;times=a['sample_index'][idx] if 'sample_index' in a else None
    if 'entity' in a:m=dict(m,_entity=a['entity'][idx])
    inner=int(np.prod(x.shape[1:-1])) if x.ndim>2 else 1
    ids=np.array([f'{did}/{a["row_ids"][i]}/{j}' for i in idx for j in range(inner)])
    result=(a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi);CACHE[tag]=result;return result

def prepare(did):
    path=CONFIG/f'{did}.json'
    if path.exists():lock(read(path));print('REUSE_FROZEN',did,flush=True);return
    phases={}
    for phase in ('development','calibration','validation'):
        a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
        same=a['values'].copy();same[idx]=represented;tr0=evaluate(did,a['values'],phase);tr1=evaluate(did,same,phase)
        if not np.isfinite(tr0['prediction']).all() or not np.isfinite(tr1['prediction']).all():raise ValueError('Nonfinite baseline')
        folder=OUT/'baselines'/did/phase;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'controls.npz',indices=idx,represented=represented,ticks=ticks,clean_prediction=tr0['prediction'],represented_prediction=tr1['prediction'])
        sd=rep.std.copy();sd[sd==0]=1;mask=(a['split']==PHASES[phase])&a.get('eligible',np.ones(len(a['split']),bool))
        record=dict(raw_field_violations=int(np.count_nonzero((raw<lo)|(raw>hi))),represented_field_violations=int(np.count_nonzero((represented<lo)|(represented>hi))),dataset=did,phase=phase,support_samples=len(idx),support_cells=raw.size,support_indices=idx,
            phase_samples=int((a['split']==PHASES[phase]).sum()),phase_eligible_samples=int(mask.sum()),shape=list(raw.shape),sequence_length=seq,
            sample_interval_seconds=m.get('sample_interval_seconds',{'D14':.02,'D15':1,'D16':600}.get(did)),representation=rep.to_dict(),native_quantum_override=m.get('native_quantum'),
            clean_task=tr0['metrics'],represented_task=tr1['metrics'],clean_task_constraints=tr0.get('task_constraints',tr0.get('constraints',{})),
            represented_task_constraints=tr1.get('task_constraints',tr1.get('constraints',{})),
            representation_normalized_rmse=float(np.sqrt(np.mean(((represented-raw)/sd)**2))),controls_sha256=sha(folder/'controls.npz'))
        write(folder/'record.json',record);phases[phase]=record
    sources=set((ROOT/'src/watermark').rglob('*.py'))|set((ROOT/'SciWaterBench/owb').glob('*.py'))|set((ROOT/'SciWaterBench/owb').glob('*.so'))
    sources.update([Path(__file__),ROOT/'scripts/rp1/numerical_batch_v1.py',ROOT/'scripts/rp1/numerical_methods_v2.py',ROOT/'scripts/rp1/tabularmark_v3.py'])
    excluded=tuple(MODULES.values())+('report_legacy_uniform_v4','verify_legacy_uniform_v4')
    sources={p for p in sources if not p.stem.startswith(excluded)}
    if did in MODULES:sources.add(ROOT/'scripts/rp1'/f'{MODULES[did]}.py')
    files={str(p.relative_to(ROOT)):sha(p) for p in entry(did).iterdir() if p.suffix in ('.npz','.npy','.json','.pkl','.joblib')}
    manifest=m.get('source_manifest')
    if isinstance(manifest,str) and (ROOT/manifest).is_file():files[manifest]=sha(ROOT/manifest)
    raw_name=None
    if raw_name:
        for source_manifest in (ROOT/'data/raw/scientific_expansion_v3'/raw_name).glob('*manifest*.json'):
            files[str(source_manifest.relative_to(ROOT))]=sha(source_manifest)
    cfg=dict(version='legacy-uniform-v4',dataset=did,methods=list(NAMES),phases=phases,budget_ticks=10,physical_budget_fraction=.01,
        representation='training-SD/1000 except registered native ADC quantum; integers unit lattice',
        support_policy='all registered phase inputs; series include complete phase history; prepared grid scope explicitly registered',
        repeats=dict(development=1,calibration=3,validation=3),negative_families=dict(calibration=99,validation=199),false_rate_target=.05,
        seed='rp1-legacy-uniform-v4',code={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)},files=files,
        scope='fixed-model inference or frozen scientific task; 1% extra watermark budget versus bounded represented control; not population FPR; no attacks',
        revision='bounded-lattice-v4; historical tasks and old v2/v3 retained separately; no silently pooled repeats')
    write(path,cfg);print('PREPARED',did,flush=True)

def lock(cfg):
    for rel,h in {**cfg['code'],**cfg['files']}.items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen dependency changed: '+rel)
    for phase,r in cfg['phases'].items():
        if sha(OUT/'baselines'/cfg['dataset']/phase/'controls.npz')!=r['controls_sha256']:raise ValueError('Baseline controls changed')

def one(cfg,name,phase,r):
    started=time.monotonic();did=cfg['dataset'];folder=OUT/'execution'/did/name/phase/f'r{r}';path=folder/'record.json';digest=sha(CONFIG/f'{did}.json')
    if path.exists():
        rec=read(path)
        if rec['configuration_sha256']!=digest:raise ValueError('Protocol mismatch on resume')
        for rel,h in {**rec.get('artifacts',{}),**rec.get('calibration_records',{})}.items():
            if sha(ROOT/rel)!=h:raise ValueError('Artifact mismatch '+rel)
        return rec
    folder.mkdir(parents=True,exist_ok=True);rec=dict(dataset=did,method=name,phase=phase,repeat=r,configuration_sha256=digest)
    try:
        a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
        method=make_method(name,matrix,ids,a['field_names'],did+'/v4/'+phase,fit,m,budget_ticks=cfg['budget_ticks'],sequence_length=seq,sample_index=times)
        root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{r}'
        key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
        proposed,side,diag=method.embed(matrix,key,payload);projected=rep.project(proposed.reshape(ticks.shape),ticks,cfg['budget_ticks']);candidate=rep.decode(projected).astype(a['values'].dtype)
        np.savez_compressed(folder/'candidate.npz',indices=idx,values=candidate);write(folder/'side.json',side)
        with np.load(folder/'candidate.npz',allow_pickle=False) as f:candidate=f['values'].copy()
        side=read(folder/'side.json');decoded=rep.encode(candidate).reshape(matrix.shape)
        positive=detect_case(method,matrix,decoded,side,key,payload);control=detect_case(method,matrix,matrix,side,key,payload)
        saved=a['values'].copy();saved[idx]=candidate;task=evaluate(did,saved,phase);np.savez_compressed(folder/'prediction.npz',prediction=task['prediction'])
        sd=rep.std.copy();sd[sd==0]=1;flat=candidate.reshape(-1,candidate.shape[-1]);bound=np.minimum(cfg['budget_ticks'],np.floor(.01*rep.std/rep.quantum+1e-10));delta=abs(decoded-matrix)
        field_ok=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
        rec.update(positive=positive,unmarked_control=control,task_metrics=task['metrics'],task_constraints=task.get('task_constraints',task.get('constraints',task.get('domain_diagnostics',{}))),
            diagnostics=diag,information_bits=method.information_bits,method_parameters=method.p,method_capability=method.capability,original_required=method.capability['original_access'],side_bytes=(folder/'side.json').stat().st_size,
            field_constraints_pass=field_ok,budget_pass=bool((delta<=bound).all()),max_tick_change=float(delta.max()),representation_roundtrip_max_ticks=float(abs(decoded-projected.reshape(matrix.shape)).max()),
            watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/sd)**2))),total_normalized_rmse=float(np.sqrt(np.mean(((candidate-raw)/sd)**2))),
            changed_scalar_cells=int(np.count_nonzero(candidate!=represented)),support_cells=raw.size,changed_input_samples=int(np.any(candidate!=represented,axis=tuple(range(1,candidate.ndim))).sum()),
            support_samples=len(idx),phase_cells=int(a['values'][a['split']==PHASES[phase]].size),task_evaluation_scope='full phase with explicit support and affected-input analysis')
        if phase!='development':rec['null_trials']=key_trials(method,matrix,decoded,side,payload,root,label+'/'+name+'/null',cfg['negative_families'][phase])
        if phase=='validation':
            paths=[OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json' for i in range(3)];cal=[read(p) for p in paths]
            if not all(c['configuration_sha256']==digest and 'null_trials' in c for c in cal):raise ValueError('Incomplete or mismatched calibration')
            rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],freeze_threshold(cal),cfg['false_rate_target'])
            rec['calibration_records']={str(p.relative_to(ROOT)):sha(p) for p in paths}
        rec['status']='validation_complete_including_failures' if phase=='validation' else 'completed'
        rec['artifacts']={str(p.relative_to(ROOT)):sha(p) for p in folder.iterdir() if p.name!='record.json'}
    except Exception as e:rec.update(status='incompatible' if isinstance(e,Incompatible) else 'execution_error',error_type=type(e).__name__,reason=str(e),traceback=traceback.format_exc())
    rec['seconds']=time.monotonic()-started;write(path,rec);return clean(rec)

def combo(did,name):
    cfg=read(CONFIG/f'{did}.json');rows=[]
    for phase in ('development','calibration','validation'):
        for r in range(cfg['repeats'][phase]):
            rec=one(cfg,name,phase,r);rows.append(rec)
            if rec['status'] in ('incompatible','execution_error'):return dict(dataset=did,method=name,status=rec['status'],reason=rec.get('reason'))
    return dict(dataset=did,method=name,status='complete',detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in rows if r['phase']=='validation'))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','development']);p.add_argument('--datasets',nargs='+',default=list(IDS));p.add_argument('--methods',nargs='+',default=list(NAMES));p.add_argument('--workers',type=int,default=18);args=p.parse_args()
    if args.action=='prepare':
        for did in args.datasets:prepare(did)
        return
    for did in args.datasets:lock(read(CONFIG/f'{did}.json'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(one,read(CONFIG/f'{d}.json'),m,'development',0) for d in args.datasets for m in args.methods] if args.action=='development' else [pool.submit(combo,d,m) for d in args.datasets for m in args.methods]
        for f in as_completed(fs):
            r=f.result();print(json.dumps({k:r[k] for k in ('dataset','method','status','reason','detection_pass','seconds') if k in r},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
