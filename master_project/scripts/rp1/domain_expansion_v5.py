"""Incremental174 numerical comparisons; preserves all306 frozen prior rows."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,json,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import legacy_uniform_v4 as v4,scientific_expansion_v3 as v3,numerical_methods_v2 as v2,numerical_batch_v1 as base
from scripts.rp1 import prepare_domain_expansion_v5 as prep
from watermark.benchmark import domain_methods_v5 as dm
from watermark.benchmark.common import Incompatible
from watermark.benchmark.legacy_adapters_v4 import fit_representation,make_method as make_old
from watermark.benchmark.runner import detect_case as normal_detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
read,write,sha=v2.read,v2.write,v2.sha
OUT=ROOT/'results/rp1_domain_expansion_v5';CONFIG=ROOT/'configs/rp1/domain_expansion_v5'
OLD_NAMES=v4.NAMES;NAMES=OLD_NAMES+dm.EXTRA;NEW=('D21','D22','D23')
PRIOR=read(ROOT/'results/rp1_legacy_uniform_v4/current_main_table.json')
IDS=tuple(sorted({r['dataset'] for r in PRIOR}))+NEW
CLASSES={'D01','D11','D12','D14','D15','D21','D22','D23'}

def detect_case(method,original,candidate,side,key,payload):
    if method.name!='Physics-aware':return normal_detect_case(method,original,candidate,side,key,payload)
    from watermark.neural_v12 import FIXED_BITS
    decoded=method.detect(candidate,key,side,original=None);bb=np.asarray(decoded['bits'])
    if bb.shape!=FIXED_BITS.shape:raise ValueError('Fixed100bit decoder shape mismatch')
    matched=bool(np.array_equal(bb,FIXED_BITS))
    return dict(decoded,score=float(np.mean(bb==FIXED_BITS)),claim_valid=matched,payload_match=matched,message_ber=float(np.mean(bb!=FIXED_BITS)),erased_bits=int((bb<0).sum()))

def directory(did):
    if did in NEW:return prep.DATA/did
    if did in v4.IDS:return v4.entry(did)
    return v3.entry(did)

@lru_cache(None)
def load(did):
    with np.load(directory(did)/'prepared.npz',allow_pickle=False) as f:a=dict(f)
    return a,read(directory(did)/'metadata.json')

def evaluate(did,values,phase):
    if did in NEW:return prep.evaluate(directory(did),values,phase)
    if did in v4.IDS:return v4.evaluate(did,values,phase)
    if did in v3.IDS:return v3.evaluate(did,values,phase)
    return base.task(did,values,phase)

@lru_cache(None)
def training(did):
    a,m=load(did);x=a['values'];names=a['field_names'].astype(str).tolist();ints,lo,hi=v4.constraints(m,names)
    train=x[(a['split']==0)&a.get('eligible',np.ones(len(x),bool))]
    if did in v4.IDS:rep,fit,ints,lo,hi=v4.training(did)
    elif did in v3.IDS:rep,fit,ints,lo,hi=v3.training(did)
    elif did not in NEW:
        _,_,rep,*_=v2.context(did,'development');flat=train.reshape(-1,len(names));fit=rep.encode(np.stack([flat.min(0),flat.max(0)]))
    else:
        rep=fit_representation(train,names,ints,tuple(np.flatnonzero(lo==0)),dict(m,_field_bounds=(lo,hi)));flat=train.reshape(-1,len(names));fit=rep.encode(np.stack([flat.min(0),flat.max(0)]))
    return rep,fit,ints,lo,hi

@lru_cache(None)
def context(did,phase):
    if did in v4.IDS:return v4.context(did,phase)
    if did in v3.IDS:return v3.context(did,phase)
    a,m=load(did);rep,fit,ints,lo,hi=training(did)
    if did not in NEW:
        _,_,_,idx,raw,ticks,represented,matrix,seq,ids,_,_,_=v2.context(did,phase);times=None
    else:
        candidates=np.flatnonzero(a['split']==base.PHASES[phase]);limit=min(2048,max(16,32768//a['values'].shape[-1]))
        order=sorted(candidates,key=lambda i:hashlib.sha256(f'v5/{did}/{a["row_ids"][i]}'.encode()).digest());idx=np.sort(order[:limit]);raw=a['values'][idx];ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype);matrix=ticks.reshape(-1,raw.shape[-1]);seq=None;times=None
        ids=np.array([f'{did}/{a["row_ids"][i]}' for i in idx])
    return a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi

@lru_cache(None)
def medical_training(did):
    if did not in CLASSES:raise Incompatible('Medical-CP needs an actual single-label classification task; continuous targets and multilabel ECG are not relabeled')
    path=OUT/'training'/did/'Medical-CP'/'fit.json'
    if path.exists():return read(path)
    a,m=load(did);rep,*_=training(did);ix=np.flatnonzero((a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool)))
    if a['values'].ndim not in (2,3):raise Incompatible('Medical-CP requires independent labeled records or complete labeled temporal windows')
    ix=ix[:min(len(ix),2048)]
    fit=dm.medical_fit(rep.encode(a['values'][ix]).reshape(len(ix),-1),a['target'][ix]);fit['training_rows']=ix.tolist();fit['prepared_sha256']=sha(directory(did)/'prepared.npz');write(path,fit);return fit

def make(name,did,phase):
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
    if name in OLD_NAMES:
        return make_old(name,matrix,ids,a['field_names'],did+'/v5/'+phase,fit,m,budget_ticks=10,sequence_length=seq,sample_index=times)
    if name=='HGW':return dm.HGW(matrix,did+'/'+phase)
    if name=='Medical-CP':return dm.WindowMedical(matrix,a['field_names'],did+'/'+phase,medical_training(did),seq)
    if name in ('ST-Mark','DEM-DCT'):return dm.Spatial(name,matrix,a,m,did,idx)
    from watermark.benchmark.domain_neural_v5 import Neural
    return Neural(name,matrix,a,m,did,idx,OUT/'training'/did/name/'checkpoint.pt',device='cuda:1')

def prepare(did):
    path=CONFIG/f'{did}.json'
    if path.exists():return read(path)
    phases={}
    for phase in ('development','calibration','validation'):
        a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
        original=evaluate(did,a['values'],phase);same=a['values'].copy();same[idx]=represented;control=evaluate(did,same,phase)
        folder=OUT/'baselines'/did/phase;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'controls.npz',indices=idx,ticks=ticks,represented=represented,clean_prediction=original['prediction'],represented_prediction=control['prediction'])
        record=dict(dataset=did,phase=phase,shape=list(raw.shape),support_samples=len(idx),support_cells=raw.size,phase_eligible_samples=int(((a['split']==base.PHASES[phase])&a.get('eligible',np.ones(len(a['split']),bool))).sum()),clean_task=original['metrics'],represented_task=control['metrics'],controls_sha256=sha(folder/'controls.npz'),prepared_sha256=sha(directory(did)/'prepared.npz'),representation=rep.to_dict())
        write(folder/'record.json',record);phases[phase]=record
    cfg=dict(version='domain-expansion-v5',dataset=did,methods=list(NAMES if did in NEW else dm.EXTRA),phases=phases,budget_ticks=10,physical_budget_fraction=.01,repeats=dict(development=1,calibration=3,validation=3),negative_families=dict(calibration=99,validation=199),false_rate_target=.05,seed='rp1-domain-expansion-v5',scope='Per-dataset engineering budget, frozen models and actual task definitions; prior306 rows keep protocol identity; no pooled universal ranking',files={str(p.relative_to(ROOT)):sha(p) for p in directory(did).iterdir() if p.suffix in ('.npz','.json')})
    write(path,cfg);print('PREPARED_PROTOCOL',did,flush=True);return cfg

def one(did,name,phase,r):
    started=time.monotonic();cfg=read(CONFIG/f'{did}.json');folder=OUT/'execution'/did/name/phase/f'r{r}';path=folder/'record.json';digest=sha(CONFIG/f'{did}.json')
    if path.exists():
        rec=read(path)
        if rec['configuration_sha256']!=digest:raise ValueError('Frozen protocol changed')
        for rel,h in rec.get('artifacts',{}).items():
            if sha(ROOT/rel)!=h:raise ValueError('Artifact hash changed')
        return rec
    folder.mkdir(parents=True,exist_ok=True);rec=dict(dataset=did,method=name,phase=phase,repeat=r,configuration_sha256=digest)
    try:
        a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase);method=make(name,did,phase)
        root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{r}';key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
        payload=payload[:method.information_bits//8] if method.information_bits else payload
        if name=='Physics-aware':
            from watermark.neural_v12 import FIXED_PAYLOAD
            payload=FIXED_PAYLOAD
        proposed,side,diag=method.embed(matrix,key,payload);projected=rep.project(proposed.reshape(ticks.shape),ticks,10);candidate=rep.decode(projected).astype(a['values'].dtype)
        np.savez_compressed(folder/'candidate.npz',indices=idx,values=candidate);write(folder/'side.json',side)
        with np.load(folder/'candidate.npz',allow_pickle=False) as f:candidate=f['values'].copy()
        side=read(folder/'side.json');decoded=rep.encode(candidate).reshape(matrix.shape)
        positive=detect_case(method,matrix,decoded,side,key,payload);control=detect_case(method,matrix,matrix,side,key,payload)
        saved=a['values'].copy();saved[idx]=candidate;task=evaluate(did,saved,phase);np.savez_compressed(folder/'prediction.npz',prediction=task['prediction'])
        sd=rep.std.copy();sd[sd==0]=1;flat=candidate.reshape(-1,candidate.shape[-1]);bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));delta=abs(decoded-matrix)
        rec.update(positive=positive,unmarked_control=control,task_metrics=task['metrics'],task_constraints=task.get('task_constraints',task.get('constraints',task.get('domain_diagnostics',{}))),diagnostics=diag,information_bits=method.information_bits,method_parameters=method.p,method_capability=method.capability,original_required=method.capability['original_access'],side_bytes=(folder/'side.json').stat().st_size,field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints])))),budget_pass=bool((delta<=bound).all()),max_tick_change=float(delta.max()),representation_roundtrip_max_ticks=float(abs(decoded-projected.reshape(matrix.shape)).max()),watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/sd)**2))),total_normalized_rmse=float(np.sqrt(np.mean(((candidate-raw)/sd)**2))),changed_scalar_cells=int(np.count_nonzero(candidate!=represented)),support_cells=raw.size,changed_input_samples=int(np.any(candidate!=represented,axis=tuple(range(1,candidate.ndim))).sum()),support_samples=len(idx),phase_cells=int(a['values'][a['split']==base.PHASES[phase]].size),code_snapshot_sha256=sha(OUT/'code_snapshot.json'))
        if phase!='development' and name!='Physics-aware':rec['null_trials']=key_trials(method,matrix,decoded,side,payload,root,label+'/'+name+'/null',cfg['negative_families'][phase])
        if phase=='validation':
            paths=[OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json' for i in range(3)];cal=[read(p) for p in paths]
            if name=='Physics-aware':
                threshold=float(np.nextafter(max(c['unmarked_control']['score'] for c in cal),np.inf))
                rec['detection_validation']=dict(threshold=threshold,positive_accepted=bool(positive['score']>=threshold and positive['claim_valid']),presence_separation_pass=bool(positive['score']>=threshold and control['score']<threshold),detection_checks_pass=False,conditional_rate_supported=False,scope='Public fixed-message/model separation only; no secret ownership key, no independent wrong-key false-rate claim')
            else:
                rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],freeze_threshold(cal),.05)
                if name=='ST-Mark':rec['detection_validation']['scope']='Conditional alternative-public-reference diagnostic, not secret-key ownership or population FPR'
            rec['calibration_records']={str(p.relative_to(ROOT)):sha(p) for p in paths}
        rec['status']='validation_complete_including_failures' if phase=='validation' else 'completed'
        rec['artifacts']={str(p.relative_to(ROOT)):sha(p) for p in folder.iterdir() if p.name!='record.json'}
    except Exception as e:rec.update(status='incompatible' if isinstance(e,Incompatible) else 'execution_error',error_type=type(e).__name__,reason=str(e),traceback=traceback.format_exc())
    rec['seconds']=time.monotonic()-started;write(path,rec);return rec

def combo(did,name):
    for phase,count in [('development',1),('calibration',3),('validation',3)]:
        for r in range(count):
            rec=one(did,name,phase,r)
            if rec['status'] in ('incompatible','execution_error'):return dict(dataset=did,method=name,status=rec['status'],reason=rec.get('reason'))
    return dict(dataset=did,method=name,status='complete')

def snapshot():
    paths=[Path(__file__),ROOT/'scripts/rp1/prepare_domain_expansion_v5.py',ROOT/'scripts/rp1/train_domain_neural_v5.py',ROOT/'src/watermark/benchmark/domain_methods_v5.py',ROOT/'src/watermark/benchmark/domain_neural_v5.py']
    record={str(p.relative_to(ROOT)):sha(p) for p in paths};path=OUT/'code_snapshot.json'
    if path.exists() and read(path)!=record:raise ValueError('Frozen v5 source changed; create a versioned repair instead')
    write(path,record)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','development']);p.add_argument('--datasets',nargs='+',default=list(IDS));p.add_argument('--methods',nargs='+');p.add_argument('--workers',type=int,default=16);args=p.parse_args()
    if args.action=='prepare':
        for did in args.datasets:prepare(did)
        return
    snapshot()
    pairs=[(d,n) for d in args.datasets for n in (args.methods or (NAMES if d in NEW else dm.EXTRA))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one,d,n,'development',0) if args.action=='development' else pool.submit(combo,d,n) for d,n in pairs]
        for f in as_completed(futures):
            r=f.result();print(json.dumps({k:r[k] for k in ('dataset','method','status','reason','seconds') if k in r},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
