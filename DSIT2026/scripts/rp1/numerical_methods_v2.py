"""Frozen fixed-point numerical-method comparison; original models remain unchanged."""
from pathlib import Path
import sys, json, hashlib, time, traceback, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_batch_v1 as base
from watermark.benchmark.numerical_adapters_v2 import Representation, make_method, NAMES
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials, freeze_threshold, summarize_validation
from watermark.benchmark.common import Incompatible
OUT=ROOT/'results/rp1_numerical_methods_v2'
CONFIG=ROOT/'configs/rp1/numerical_methods_v2/protocol.json'
read,write,sha,clean=base.read,base.write,base.sha,base.clean
def clean(o):
    if isinstance(o,set): return [clean(v) for v in sorted(o)]
    if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [clean(v) for v in o]
    return base.clean(o)
def write(path,obj): return base.write(path,clean(obj))
CACHE={}

def context(did,phase):
    tag=(did,phase)
    if tag in CACHE:return CACHE[tag]
    a,m=base.load(did);x=a['values'];cols=a['field_names'].astype(str).tolist()
    ints,lo,hi=base.constraints(m,cols)
    # Existing preparation metadata explicitly registers integer fields.
    train_mask=(a['split']==0)
    if 'eligible' in a: train_mask &= a['eligible'].astype(bool)
    train=x[train_mask]
    rep=Representation.fit(train,cols,ints,tuple(np.flatnonzero(lo==0)))
    mask=(a['split']==base.PHASES[phase])
    if 'eligible' in a:mask &= a['eligible'].astype(bool)
    candidates=np.flatnonzero(mask)
    cells_per_row=int(np.prod(x.shape[1:]))
    count=min(len(candidates),max(1,8192//cells_per_row) if x.ndim==3 or did=='D16' else 2048)
    # A contiguous block for genuine chronological series; whole windows otherwise.
    if did=='D16':
        cuts=np.split(candidates,np.flatnonzero(np.diff(candidates)!=1)+1)
        eligible=[v for v in cuts if len(v)>=count]
        if not eligible:raise Incompatible('No contiguous sequence for support')
        indices=eligible[0][:count]
    else:
        order=sorted(candidates,key=lambda i:hashlib.sha256(f'support-v2/{did}/{phase}/{i}'.encode()).digest())
        indices=np.sort(order[:count])
    raw=x[indices];ticks=rep.encode(raw);represented=rep.decode(ticks).astype(x.dtype)
    matrix=ticks.reshape(-1,x.shape[-1])
    seq_len=x.shape[1] if x.ndim==3 else (len(matrix) if did=='D16' else None)
    ids=np.array([f'{did}/{phase}/row/{i}' for i in range(len(matrix))])
    out=(a,m,rep,indices,raw,ticks,represented,matrix,seq_len,ids,lo,hi,ints)
    CACHE[tag]=out
    return out

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    datasets=[]
    for did in base.IDS:
        phases={}
        for phase in ('development','calibration','validation'):
            a,m,rep,idx,raw,ticks,represented,matrix,seq,ids,lo,hi,ints=context(did,phase)
            original=a['values'];same=original.copy();same[idx]=represented
            tr0=base.task(did,original,phase);tr1=base.task(did,same,phase)
            scale=rep.std.copy();scale[scale==0]=1
            directory=OUT/'baselines'/did/phase;directory.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(directory/'controls.npz',indices=idx,represented=represented,ticks=ticks,
                clean_prediction=tr0['prediction'],represented_prediction=tr1['prediction'])
            record=dict(dataset=did,phase=phase,support_indices=idx,support_cells=raw.size,
                phase_samples=int((a['split']==base.PHASES[phase]).sum()),
                phase_eligible_samples=int(((a['split']==base.PHASES[phase]) & a.get('eligible',np.ones(len(original),bool))).sum()),support_samples=len(idx),
                sample_interval_seconds={'D14':.02,'D15':1.,'D16':600.}.get(did),
                representation=rep.to_dict(),clean_task=tr0['metrics'],represented_task=tr1['metrics'],
                representation_normalized_rmse=float(np.sqrt(np.mean(((represented-raw)/scale)**2))),
                original_dtype=str(original.dtype),sequence_length=seq,
                controls_sha256=sha(directory/'controls.npz'))
            write(directory/'record.json',record);phases[phase]=record
        datasets.append(dict(id=did,phases=phases,files={str(p.relative_to(ROOT)):sha(p) for p in base.entry(did).glob('*.npz')}))
    # Lock local implementation and actual legacy source; no code changes during run.
    paths=set((ROOT/'src/watermark').rglob('*.py'))|set((ROOT/'SciWaterBench/owb').glob('*.py'))
    paths.update([Path(__file__),ROOT/'scripts/rp1/numerical_batch_v1.py',ROOT/'scripts/rp1/prepare_numerical_materials_v1.py'])
    paths.update((ROOT/'scripts/rp1').glob('*.py'))
    paths.update((ROOT/'SciWaterBench/owb').glob('*.so'))
    cfg=dict(version='numerical-methods-v2',methods=list(NAMES),datasets=datasets,budget_ticks=10,
        representation='common train-fitted per-field fixed-point; same represented clean control',
        support='tables: at most 2048 records; raw sequences: at most 8192 scalar cells in whole windows; deterministic identities; full task evaluated',
        repeats=dict(development=1,calibration=3,validation=3),
        negative_families=dict(calibration=99,validation=199),false_rate_target=.05,
        seed='rp1-numerical-methods-v2',code={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        protocol_scope='fixed clean task models; native dtype saved roundtrip; no attacks/retraining/population-FPR claim')
    write(CONFIG,cfg);print('PREPARED',len(datasets),len(NAMES),flush=True)

def lock(cfg):
    for rel,h in cfg['code'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen code changed: '+rel)
    for d in cfg['datasets']:
        for rel,h in d['files'].items():
            if sha(ROOT/rel)!=h:raise ValueError('Frozen data changed: '+rel)

def run_one(cfg,did,name,phase,r):
    start=time.monotonic();directory=OUT/'execution'/did/name/phase/f'r{r}'
    rp=directory/'record.json';digest=sha(CONFIG)
    if rp.exists():
        old=read(rp)
        assert old['configuration_sha256'] in [digest,*cfg.get('compatible_configuration_sha256',[])]
        for rel,h in old.get('artifacts',{}).items():assert sha(ROOT/rel)==h
        return old
    directory.mkdir(parents=True,exist_ok=True)
    rec=dict(dataset=did,method=name,phase=phase,repeat=r,configuration_sha256=digest)
    try:
        a,m,rep,idx,raw,ticks,represented,matrix,seq,ids,lo,hi,ints=context(did,phase)
        train_mask=(a['split']==0) & a.get('eligible',np.ones(len(a['split']),bool))
        fit=rep.encode(a['values'][train_mask]).reshape(-1,matrix.shape[-1])
        method=make_method(name,matrix,ids,a['field_names'],did+'/v2/'+phase,fit,
                           budget_ticks=cfg['budget_ticks'],sequence_length=seq)
        root=hashlib.sha256(cfg['seed'].encode()).digest()
        label=f'{did}/{phase}/r{r}'
        key=hashlib.sha256(root+label.encode()+b'/key').digest()
        payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
        proposed,side,diag=method.embed(matrix,key,payload)
        projected=rep.project(proposed.reshape(ticks.shape),ticks,cfg['budget_ticks'])
        if isinstance(projected,tuple):projected=projected[0]
        native=rep.decode(projected).astype(a['values'].dtype)
        np.savez_compressed(directory/'candidate.npz',indices=idx,values=native)
        write(directory/'side.json',side)
        with np.load(directory/'candidate.npz',allow_pickle=False) as f:
            saved=a['values'].copy();saved[f['indices']]=f['values']
            candidate=f['values'].copy()
        side=read(directory/'side.json')
        decoded=rep.encode(candidate).reshape(matrix.shape)
        positive=detect_case(method,matrix,decoded,side,key,payload)
        control=detect_case(method,matrix,matrix,side,key,payload)
        task=base.task(did,saved,phase)
        np.savez_compressed(directory/'prediction.npz',prediction=task['prediction'])
        original=a['values'];std=rep.std.copy();std[std==0]=1
        flat=candidate.reshape(-1,candidate.shape[-1])
        constraints=bool(np.isfinite(flat).all() and np.all(flat>=lo) and np.all(flat<=hi)
             and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
        rec.update(positive=positive,unmarked_control=control,task_metrics=task['metrics'],
            task_constraints=task.get('constraints',task.get('domain_diagnostics',{})),
            diagnostics=diag,information_bits=method.information_bits,
            method_parameters=method.p,method_capability=method.capability,
            original_required=method.capability['original_access'],side_bytes=(directory/'side.json').stat().st_size,
            field_constraints_pass=constraints,
            representation_roundtrip_max_ticks=float(np.max(abs(decoded-projected.reshape(matrix.shape)))),
            watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/std)**2))),
            total_normalized_rmse=float(np.sqrt(np.mean(((candidate-raw)/std)**2))),
            max_tick_change=float(np.max(abs(decoded-matrix))),
            budget_pass=bool(np.max(abs(decoded-matrix))<=cfg['budget_ticks']),
            changed_scalar_cells=int(np.count_nonzero(candidate!=represented)),
            support_cells=raw.size,phase_cells=int(original[a['split']==base.PHASES[phase]].size),
            task_evaluation_scope='full selected phase; common sparse watermark support')
        if phase!='development':
            rec['null_trials']=key_trials(method,matrix,decoded,side,payload,root,label+'/'+name+'/null',cfg['negative_families'][phase])
        if phase=='validation':
            calpaths=[OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json' for i in range(3)]
            cal=[read(p) for p in calpaths]
            if not all('null_trials' in c for c in cal):raise Incompatible('Calibration not complete for this configuration')
            threshold=freeze_threshold(cal)
            rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],threshold,cfg['false_rate_target'])
            rec['calibration_records']={str(p.relative_to(ROOT)):sha(p) for p in calpaths}
        rec['status']='validation_complete_including_failures' if phase=='validation' else 'completed'
        rec['artifacts']={str(p.relative_to(ROOT)):sha(p) for p in directory.iterdir() if p.name!='record.json'}
    except Exception as e:
        rec.update(status='incompatible' if isinstance(e,Incompatible) else 'execution_error',
                   error_type=type(e).__name__,reason=str(e),traceback=traceback.format_exc())
    rec['seconds']=time.monotonic()-start;write(rp,rec);return clean(rec)

def combo(did,name):
    cfg=read(CONFIG)
    rows=[]
    for phase in ('development','calibration','validation'):
        for r in range(cfg['repeats'][phase]):
            rec=run_one(cfg,did,name,phase,r);rows.append(rec)
            if rec['status'] in ('incompatible','execution_error'):
                # Same structural failure is not multiplied into fake repeat counts.
                return dict(dataset=did,method=name,status=rec['status'],reason=rec.get('reason'),records=len(rows))
    return dict(dataset=did,method=name,status='complete',validation_pass=sum(v['detection_validation']['detection_checks_pass'] for v in rows if v['phase']=='validation'),records=len(rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--datasets',nargs='*');p.add_argument('--methods',nargs='*');args=p.parse_args()
    if args.action=='prepare':prepare();return
    cfg=read(CONFIG);lock(cfg)
    jobs=[(d,m) for d in (args.datasets or base.IDS) for m in (args.methods or cfg['methods'])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(combo,*j) for j in jobs]
        for f in as_completed(fs):print(json.dumps(f.result(),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
