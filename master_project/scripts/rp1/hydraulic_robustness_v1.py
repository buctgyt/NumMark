"""Single-dataset robustness completion using immutable watermarked artifacts."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, hashlib, sys, time, traceback, copy
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import budget_processing_v6 as prior, coverage_scale_v1 as cov
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import accepts, upper_binomial
from watermark.benchmark.classic_execution_v2 import CachedLi2005
from watermark.benchmark.numerical_timeseries_v1 import class_metrics
from watermark.benchmark import literature_adapters_v8 as lm
read,write,sha=cov.read,cov.write,cov.sha
DID='D15';OPS=('q2','q4','keep75','keep50')
NEW3=('HGW','Medical-CP','Energy-frequency-NN');LIT3=('SelfID','MomentCorr','SensorStream')
OLD16=('AK','QIM','TabularMark','Sion','WATERMILL','Shehab','NSHGW','SDHSW','B2Mark','Farfoura-PEE','GAHSW','SCPW','PKF','RCV','Dataset-DWT','Ontology-guided')
METHODS=OLD16+NEW3+LIT3+('Li2005-adapted',)
OUT=ROOT/'results/rp1_hydraulic_robustness_v1';CFG=ROOT/'configs/rp1/hydraulic_robustness_v1/protocol.json'

def rel(p):return str(p.relative_to(ROOT))
def seed(*parts):return hashlib.sha256(('/'.join(map(str,('hydraulic-robustness-v1',)+parts))).encode()).digest()
def readnp(p):return prior.readnp(p)

def source(name,r):
    if name in OLD16:base=ROOT/'results/rp1_scientific_expansion_v3/execution'/DID/name
    elif name in NEW3:base=ROOT/'results/rp1_domain_expansion_v5/execution'/DID/name
    elif name in LIT3:base=cov.v9.OUT/'execution'/DID/name
    else:base=cov.profile(DID,name)
    return base/'validation'/f'r{r}'/'record.json'

@lru_cache(None)
def context(name):
    full=prior.v3.context(DID,'validation')
    a,m,rep,fit,fullidx,raw,ticks,represented,x,seq,ids,times,ints,lo,hi=full
    if name in LIT3 or name=='Li2005-adapted':
        c=dict(cov.context(DID,'validation'));idx=c['idx'];neg=c['neg'];raw=c['raw'];represented=c['represented'];x=c['x'];ids=c['ids']
        control=cov.control_path(DID,'validation',0);cr=read(control/'record.json');arr=readnp(control/'arrays.npz')
        cp=arr['represented_prediction'];clean=arr['original_prediction']
        negpool='disjoint validation cycles from the existing v9 negative partition'
    else:
        idx=fullidx;neg=np.flatnonzero((a['split']==0)&a['eligible'])[:len(idx)]
        version='v5' if name in NEW3 else 'v3'
        control=ROOT/f'results/rp1_{"domain" if version=="v5" else "scientific"}_expansion_{version}/baselines'/DID/'validation'
        cr=read(control/'record.json');arr=readnp(control/'controls.npz');cp=arr['represented_prediction'];clean=arr['clean_prediction']
        negpool='fixed disjoint training cycles, only as different-content detection diagnostic; never threshold fitting'
    assert not set(idx)&set(neg)
    return dict(a=a,m=m,rep=rep,fit=fit,fullidx=fullidx,idx=idx,neg=neg,raw=raw,represented=represented,x=x,seq=seq,ids=ids,times=times,
        ints=ints,lo=lo,hi=hi,control=control,control_record=cr,control_prediction=cp,clean_prediction=clean,negative_pool=negpool)

def credentials(name,r,record):
    if 'key_hex' in record:return bytes.fromhex(record['key_hex']),bytes.fromhex(record['payload_hex'])
    cfg=read(ROOT/f'configs/rp1/{"domain_expansion_v5" if name in NEW3 else "scientific_expansion_v3"}/D15.json')
    root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'D15/validation/r{r}'.encode()
    key=hashlib.sha256(root+label+b'/key').digest();payload=hashlib.sha256(root+label+b'/payload').digest()[:8]
    if record['information_bits']:payload=payload[:record['information_bits']//8]
    return key,payload

@lru_cache(None)
def method(name):
    if name in NEW3:return prior.v5.make(name,DID,'validation')
    if name in LIT3:return cov.v9.instance(name,DID,'validation')
    if name=='Li2005-adapted':return CachedLi2005(context(name)['ids'])
    c=context(name)
    return prior.v3.make_method(name,c['x'],c['ids'],c['a']['field_names'],DID+'/v3/validation',c['fit'],c['m'],
        budget_ticks=10,sequence_length=c['seq'],sample_index=c['times'])

def receiver(name,positions):
    c=context(name);meth=method(name)
    if len(positions)==len(c['idx']):return meth,'original receiver'
    rows=(positions[:,None]*c['raw'].shape[1]+np.arange(c['raw'].shape[1])[None,:]).ravel()
    if name=='AK':
        # Only public identity metadata changes. Same algorithm, parameters, key and side.
        aligned=copy.copy(meth);aligned.method=copy.copy(meth.method)
        aligned.method.rows=np.asarray(c['ids'])[rows]
        return aligned,'original AK receiver with retained public numeric row IDs'
    if name=='Li2005-adapted':return CachedLi2005(np.asarray(c['ids'])[rows]),'original fingerprint receiver with retained public IDs'
    if name=='SensorStream':
        *_,segments,center,scale=cov.v9.context(DID,'validation')
        seq=c['raw'].shape[1];segments=[(i*seq,(i+1)*seq) for i in range(len(positions))]
        return lm.make(name,center=center,scale=scale,segments=segments),'original interval detector with retained complete-cycle boundaries'
    return meth,'native compact-input receiver; no positional side-information repair or padding'

def detect(name,meth,original,candidate,side,key,payload):
    return meth.detect(candidate,key,payload,side) if name in LIT3 else detect_case(meth,original,candidate,side,key,payload)

def accepted(name,result,threshold):
    return bool(result['score']>=threshold) if name in LIT3 or name=='Li2005-adapted' else accepts(result,threshold)

def positions(c,op):
    pos=np.arange(len(c['idx']))
    if op.startswith('keep'):
        order=sorted(pos,key=lambda j:hashlib.sha256(f'v6/retain/D15/{c["a"]["row_ids"][c["idx"][j]]}'.encode()).digest())
        pos=np.sort(order[:int(np.floor(int(op[4:])/100*len(pos)))])
    return pos

def transform(x,c,op,pos):
    if op.startswith('q'):
        factor=int(op[1:]);return (np.rint((x/c['rep'].quantum)/factor)*factor*c['rep'].quantum).astype(c['raw'].dtype)
    return x[pos].copy()

def prepare():
    if CFG.exists():return lock()
    assert len(METHODS)==23 and DID=='D15'
    files={rel(Path(__file__)):sha(Path(__file__))}
    # Freeze actual existing source implementation, prepared data, classifier and parameters.
    for p in (ROOT/'src/watermark').rglob('*.py'):files[rel(p)]=sha(p)
    for mod in (prior,cov,cov.v9,prior.v3,prior.v5):files[rel(Path(mod.__file__))]=sha(Path(mod.__file__))
    for p in prior.v3.entry(DID).iterdir():
        if p.suffix in ('.npz','.json'):files[rel(p)]=sha(p)
    for p in (ROOT/'configs/rp1/scientific_expansion_v3/D15.json',ROOT/'configs/rp1/domain_expansion_v5/D15.json'):
        files[rel(p)]=sha(p)
    for p in (ROOT/'results/rp1_domain_expansion_v5/training/D15').rglob('*'):
        if p.is_file():files[rel(p)]=sha(p)
    receipts=[]
    for name in METHODS:
        c=context(name)
        for f in c['control'].iterdir():
            if f.suffix in ('.npz','.json'):files[rel(f)]=sha(f)
        for r in range(3):
            p=source(name,r);old=read(p);files[rel(p)]=sha(p)
            for f in p.parent.iterdir():
                if f.suffix in ('.npz','.json'):files[rel(f)]=sha(f)
            stored=readnp(p.parent/'candidate.npz');assert np.array_equal(stored['indices'],c['idx'])
            assert stored['values'].shape==c['raw'].shape
            key,payload=credentials(name,r,old);side=read(p.parent/'side.json')
            positive=detect(name,method(name),c['x'],c['rep'].encode(stored['values']).reshape(c['x'].shape),side,key,payload)
            assert positive['score']==old['positive']['score'],(name,r,'source detector mismatch')
            if 'bits' in positive:assert positive['bits']==old['positive']['bits']
            receipts.append(dict(method=name,repeat=r,source=rel(p),positive_replayed=True))
        if name in ('QIM','Dataset-DWT'):
            for op in OPS:
                for r in range(3):
                    p=prior.OUT/'processing'/DID/name/op/f'r{r}'/'record.json';rec=prior.verify_record(p)
                    files[rel(p)]=sha(p);files.update(rec['artifacts'])
    write(OUT/'source_replay.json',receipts);files[rel(OUT/'source_replay.json')]=sha(OUT/'source_replay.json')
    write(CFG,dict(version='hydraulic-robustness-v1',datasets=[DID],methods=METHODS,excluded_structural=['ST-Mark','DEM-DCT','ECGMetadata'],
        operations=OPS,repeats=3,source_files=files,selection='Hydraulic chosen for 23 compatible methods and independent complete-cycle task, not watermark outcomes',
        reuse='69 saved source publications; no embedding or training; reuse 24 v6 processing records and predictions, add only other-content control',
        processing='q2/q4 nearest-even quantization in physical units; no repair. keep75/50 deterministic whole-cycle subsets, public IDs preserved. Save and read back.',
        detector='Original frozen calibration thresholds. 59 new paired conditional wrong-key families, SelfID alternative public message; Li also wrong recipient. Reused QIM/DWT retain 199 original families.',
        auxiliary='Source keys, messages, side information, pretrained model fixed. Original-access detectors receive aligned processed original control as in v6. Native receiver incompatibility recorded separately.',
        alignment='AK/Li public IDs selected with cycles; SensorStream complete-cycle boundaries reconstructed from published shape. Other receivers run their native compact-input behavior; no secret positional repairs.',
        negative='Different content with claimed nominal IDs: v9 disjoint validation partition for 64-cycle profiles; training cycles for legacy169-cycle profiles. Conditional diagnostic, not new independent population FPR.',
        task='Same retained targets for watermarked vs processed unmarked. Full-phase scores additionally for precision; no predictions for removed inputs. Reuse fixed classifier.',
        scope='Single dataset and existing bounded-budget candidates only. Different input/message/auxiliary profiles retained, no pooled method ranking.',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('ROBUST_PROTOCOL_FROZEN',len(files),flush=True)

def lock():
    cfg=read(CFG);assert cfg['datasets']==['D15']
    for p,h in cfg['source_files'].items():assert sha(ROOT/p)==h,p
    return cfg

def task(c,name,op,pos,mv,cv,source_path):
    idx=c['idx'][pos];fullidx=c['fullidx'];locations=np.searchsorted(fullidx,idx)
    cp0=c['control_prediction'];clean=c['clean_prediction']
    if op.startswith('keep'):
        mp=readnp(source_path.parent/'prediction.npz')['prediction'][locations];cp=cp0[locations]
    else:
        full=c['a']['values'].copy();full[c['idx']]=mv;mt=prior.v3.evaluate(DID,full,'validation');mp=mt['prediction'][locations]
        full[c['idx']]=cv;ct=prior.v3.evaluate(DID,full,'validation');cp=ct['prediction'][locations]
    rp=cp0[locations];cl=clean[locations];target=c['a']['target'][idx]
    classes=readnp(prior.v3.entry(DID)/'model.npz')['classes']
    metrics=lambda v:class_metrics(target,v,classes)
    result=dict(task_metrics=metrics(mp),processed_control_task_metrics=metrics(cp),represented_control_task_metrics=metrics(rp),clean_task_metrics=metrics(cl),
        scored_samples=len(idx),prediction_changed_vs_processed_control=int(np.count_nonzero(mp!=cp)),prediction_changed_processing_alone=int(np.count_nonzero(cp!=rp)),
        task_evaluation_scope='identical retained support targets; fixed independent cycle classifier',target_indices=idx.tolist())
    if not op.startswith('keep'):result.update(full_phase_task_metrics=mt['metrics'],full_phase_processed_control_task_metrics=ct['metrics'])
    return result,dict(marked_prediction=mp,processed_control_prediction=cp,represented_control_prediction=rp,target=target)

def one(name,op,r):
    assert name in METHODS and op in OPS
    folder=OUT/'processing'/DID/name/op/f'r{r}';dest=folder/'record.json'
    if dest.exists():
        rec=read(dest);assert rec['protocol_sha256']==sha(CFG)
        for p,h in rec['artifacts'].items():assert sha(ROOT/p)==h
        return rec
    started=time.monotonic();c=context(name);sp=source(name,r);old=read(sp)
    side=read(sp.parent/'side.json');key,payload=credentials(name,r,old);pos=positions(c,op)
    marked=readnp(sp.parent/'candidate.npz')['values'];mv=transform(marked,c,op,pos);cv=transform(c['represented'],c,op,pos)
    ov=transform(c['rep'].decode(c['rep'].encode(c['a']['values'][c['neg']])).astype(c['raw'].dtype),c,op,pos)
    folder.mkdir(parents=True,exist_ok=True)
    reused=None
    if name in ('QIM','Dataset-DWT'):
        rp=prior.OUT/'processing'/DID/name/op/f'r{r}'/'record.json';reused=prior.verify_record(rp)
        arr=readnp(rp.parent/'processed.npz');assert np.array_equal(arr['marked'],mv) and np.array_equal(arr['unmarked'],cv)
        # Shared immutable processed arrays are referenced, not copied.
        processed_path=rp.parent/'processed.npz'
    else:
        processed_path=folder/'processed.npz';np.savez_compressed(processed_path,indices=c['idx'][pos],public_ids=c['a']['row_ids'][c['idx'][pos]],positions=pos,marked=mv,unmarked=cv)
    stored=readnp(processed_path);mv,cv=stored['marked'],stored['unmarked']
    cc=np.rint(cv/c['rep'].quantum).reshape(-1,c['x'].shape[-1]);mc=np.rint(mv/c['rep'].quantum).reshape(cc.shape);oc=np.rint(ov/c['rep'].quantum).reshape(cc.shape)
    threshold=old.get('detection_validation',old.get('validation'))['threshold']
    meth,policy=receiver(name,pos)
    rec=dict(dataset=DID,method=name,operation=op,repeat=r,phase='validation',protocol_sha256=sha(CFG),source_record=rel(sp),source_record_sha256=sha(sp),
        new_embedding=False,threshold=threshold,source_detection_validation=old.get('detection_validation',old.get('validation')),
        information_bits=old['information_bits'],side_bytes=old['side_bytes'],source_support_samples=len(c['idx']),retained_samples=len(pos),
        original_required=old.get('original_required',old.get('capability',{}).get('original_access',False)),
        source_capability=old.get('method_capability',old.get('capability',{'null_kind':old.get('null_kind')})),
        source_parameters=old.get('method_parameters',old.get('parameters')),receiver_policy=policy,side_unchanged=True,negative_pool=c['negative_pool'],
        processed_path=rel(processed_path),reuse_record=rel(rp) if reused else None)
    try:
        if reused and reused['detection_status']=='unsupported_compact_subset':
            raise ValueError('reused native receiver limitation: '+str(reused['detector_limitation']))
        if reused:
            positive=reused['positive'];control=reused['unmarked_control'];trials=reused['null_trials'];validation=reused['detection_validation']
            false=validation['false_families'];count=validation['families']
        else:
            positive=detect(name,meth,cc,mc,side,key,payload);control=detect(name,meth,cc,cc,side,key,payload)
            trials=[];false=0;count=59
            for k in range(count):
                bad=seed(name,r,'wrong-key',k);badpayload=seed(name,r,'wrong-message',k)[:len(payload)] if name=='SelfID' else payload
                dr=[detect(name,meth,cc,xx,side,bad,badpayload) for xx in (cc,mc)]
                accepted_family=any(accepted(name,d,threshold) for d in dr)
                row=dict(family=k,unmarked_score=dr[0]['score'],marked_score=dr[1]['score'],accepted=accepted_family)
                if name=='Li2005-adapted':
                    wrong=np.unpackbits(np.frombuffer(seed(name,r,'wrong-recipient',k)[:8],np.uint8));ws=float(np.mean(np.asarray(positive['bits'])==wrong))
                    row['wrong_recipient_score']=ws;accepted_family=accepted_family or ws>=threshold;row['accepted']=accepted_family
                trials.append(row);false+=int(accepted_family)
        other=detect(name,meth,cc,oc,side,key,payload)
        posaccept=accepted(name,positive,threshold);claccept=accepted(name,control,threshold);otaccept=accepted(name,other,threshold)
        upper=upper_binomial(false,count)
        rec.update(detection_status='evaluated_native_receiver',positive=positive,unmarked_control=control,other_data=other,null_trials=trials,
            validation=dict(positive_accepted=posaccept,unmarked_accepted=claccept,other_accepted=otaccept,wrong_family_false_count=false,
                wrong_family_count=count,conditional_upper95=upper,detection_checks_pass=posaccept and not claccept and not otaccept and upper<=.05,
                scope='per fixed artifact and retained calibration threshold; conditional key/message diagnostics only'))
    except (IndexError,ValueError,RuntimeError) as e:
        if not op.startswith('keep'):raise
        rec.update(detection_status='unsupported_compact_subset',validation=None,receiver_limitation=dict(type=type(e).__name__,reason=str(e)))
    if reused:
        # All source scores are over the same169 independent cycles / retained subset.
        predictions=readnp(rp.parent/'prediction.npz');target=c['a']['target'][c['idx'][pos]]
        np.savez_compressed(folder/'prediction.npz',**predictions,target=target)
        for k in ('task_metrics','processed_control_task_metrics','represented_control_task_metrics','clean_task_metrics',
                  'prediction_changed_vs_processed_control','prediction_changed_processing_alone'):
            rec[k]=reused[k]
        rec.update(scored_samples=len(pos),target_indices=c['idx'][pos].tolist(),task_evaluation_scope='reused same-target fixed cycle classifier')
    else:
        task_record,predictions=task(c,name,op,pos,mv,cv,sp);rec.update(task_record);np.savez_compressed(folder/'prediction.npz',**predictions)
    flat=mv.reshape(-1,mv.shape[-1]);controlflat=cv.reshape(flat.shape);sd=np.where(c['rep'].std>0,c['rep'].std,1)
    rec.update(field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all()),
        processed_control_field_constraints_pass=bool((controlflat>=c['lo']).all() and (controlflat<=c['hi']).all()),
        watermark_vs_processed_control_normalized_rmse=float(np.sqrt(np.mean(((mv-cv)/sd)**2))),
        processing_control_normalized_rmse=float(np.sqrt(np.mean(((cv-c['represented'][pos])/sd)**2))),
        status='completed_including_receiver_limitations',seconds=time.monotonic()-started,
        artifacts={rel(processed_path):sha(processed_path),rel(folder/'prediction.npz'):sha(folder/'prediction.npz')})
    write(dest,rec);print('ROBUST',name,op,r,rec['detection_status'],rec['seconds'],flush=True);return rec

def pair(name):
    for op in OPS:
        for r in range(3):one(name,op,r)
    return name

def run(workers):
    lock();errors=[]
    # Spawn workers avoid CUDA-after-fork; one process keeps each method's receiver cache.
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        fs={pool.submit(pair,name):name for name in METHODS}
        for f in as_completed(fs):
            try:f.result()
            except Exception:errors.append(dict(method=fs[f],traceback=traceback.format_exc()));print(errors[-1],flush=True)
    if errors:write(OUT/'errors.json',errors);raise RuntimeError(f'{len(errors)} robustness methods failed')
    print('ROBUST_COMPLETED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    prepare() if a.action=='prepare' else run(a.workers)
