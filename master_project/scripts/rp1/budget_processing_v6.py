"""Registered E1 budget and E2 saved-data processing experiments. Never writes prior runs."""
from pathlib import Path
import argparse, hashlib, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import legacy_uniform_v4 as v4, scientific_expansion_v3 as v3, domain_expansion_v5 as v5
from scripts.rp1.numerical_methods_v2 import read,write,sha,clean
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
OUT=ROOT/'results/rp1_budget_processing_v6'
CONFIG=ROOT/'configs/rp1/budget_processing_v6/protocol.json'
DS=('D01','D04','D15','D18')
METHODS=('QIM','WATERMILL','HGW')
PAIRS=(('D01','QIM'),('D01','WATERMILL'),('D04','QIM'),('D04','HGW'),('D15','QIM'),('D15','Dataset-DWT'))
@lru_cache(None)
def source(did,name):
    rows=read(ROOT/'results/rp1_domain_expansion_v5/current_main_table.json')
    row=next(r for r in rows if r['dataset']==did and r['method']==name)
    cfg=read(ROOT/row['protocol_path'])
    paths={}
    for rel in row['records_paths']:
        r=read(ROOT/rel);paths[(r['phase'],r['repeat'])]=ROOT/rel
    base=ROOT/row['protocol_path'].replace('configs/rp1/','results/rp1_').rsplit('/',1)[0]
    return row,cfg,paths,base
def context(did,phase):return (v4 if did in ('D01','D04') else v3).context(did,phase)
def evaluate(did,x,phase):return (v4 if did in ('D01','D04') else v3).evaluate(did,x,phase)
def method(did,name,phase,cap):
    if name=='HGW':return v5.make(name,did,phase)
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
    mod=v4 if did in ('D01','D04') else v3
    version='v4' if mod is v4 else 'v3'
    return mod.make_method(name,matrix,ids,a['field_names'],did+'/'+version+'/'+phase,fit,m,budget_ticks=cap,sequence_length=seq,sample_index=times)
def keys(did,name,phase,r):
    cfg=source(did,name)[1];root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{r}'
    return root,label,hashlib.sha256(root+label.encode()+b'/key').digest(),hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
def readnp(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def rel(p):return str(p.relative_to(ROOT))
def fp(x):return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+np.ascontiguousarray(x).tobytes()).hexdigest()
def verify_record(path):
    rec=read(path)
    for p,h in {**rec.get('artifacts',{}),**rec.get('calibration_records',{})}.items():
        if sha(ROOT/p)!=h:raise AssertionError('Changed prior artifact '+p)
    return rec
def baseline(did,name,phase):
    return source(did,name)[3]/'baselines'/did/phase
def audit_source(did,name):
    row,cfg,paths,base=source(did,name);receipts=[];files={}
    for p in (ROOT/row['protocol_path'],ROOT/'results/rp1_domain_expansion_v5/current_main_table.json'):
        files[rel(p)]=sha(p)
    # Hash actual immutable dataset, model, task adapter and original method code.
    for p,h in {**cfg['files'],**cfg.get('code',{})}.items():
        if not (ROOT/p).is_file():raise AssertionError('Missing frozen source '+p)
        if sha(ROOT/p)!=h:raise AssertionError('Changed frozen dependency '+p)
        files[p]=h
    for (phase,r),path in sorted(paths.items()):
        rec=verify_record(path);files[rel(path)]=sha(path);files.update(rec.get('artifacts',{}))
        a,m,rep,fit,idx,raw,ticks,represented,matrix,*_=context(did,phase)
        control_path=baseline(did,name,phase)/'controls.npz'
        control=readnp(control_path)
        assert np.array_equal(control['indices'],idx) and np.array_equal(control['ticks'],ticks) and np.array_equal(control['represented'],represented)
        files[rel(control_path)]=sha(control_path)
        bpath=control_path.parent/'record.json';files[rel(bpath)]=sha(bpath)
        old=readnp(path.parent/'candidate.npz')
        assert np.array_equal(idx,old['indices'])
        meth=method(did,name,phase,10);_,_,key,payload=keys(did,name,phase,r)
        proposed,side,diag=meth.embed(matrix,key,payload)
        candidate=rep.decode(rep.project(proposed.reshape(ticks.shape),ticks,10)).astype(a['values'].dtype)
        assert np.array_equal(candidate,old['values']), (did,name,phase,r,'candidate identity')
        assert clean(side)==read(path.parent/'side.json'),(did,name,'side identity')
        assert clean(meth.p)==rec['method_parameters'] and clean(meth.capability)==rec['method_capability']
        same=[]
        if name=='HGW':
            for cap in (2,5):
                alt=rep.decode(rep.project(proposed.reshape(ticks.shape),ticks,cap)).astype(a['values'].dtype)
                assert np.array_equal(alt,candidate),(did,phase,r,'HGW budget active')
                same.append(cap)
        receipts.append(dict(phase=phase,repeat=r,source_record=rel(path),candidate_array_sha256=fp(candidate),
                             exact_cap10_reproduction=True,side_and_method_identity=True,equivalent_caps=same))
    return dict(dataset=did,method=name,records=receipts,files=files)

def prepare(workers):
    if CONFIG.exists():lock();print('FROZEN_PROTOCOL_REUSED',flush=True);return
    OUT.mkdir(parents=True,exist_ok=True);receipts=[]
    pairs=sorted(set((d,m) for d in DS for m in METHODS)|set(PAIRS))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(audit_source,*p) for p in pairs]
        for f in as_completed(fs):
            r=f.result();receipts.append(r);print('IDENTITY_OK',r['dataset'],r['method'],len(r['records']),flush=True)
    files={}
    for r in receipts:
        for p,h in r.pop('files').items():
            if p in files and files[p]!=h:raise AssertionError('Conflicting dependency identity '+p)
            files[p]=h
    files[rel(Path(__file__))]=sha(Path(__file__))
    write(OUT/'source_identity_audit.json',dict(pairs=receipts,all_exact=True))
    files[rel(OUT/'source_identity_audit.json')]=sha(OUT/'source_identity_audit.json')
    cfg=dict(version='budget-processing-v6',source_files=files,budget_datasets=DS,budget_methods=METHODS,caps=[2,5,10],
       repeats=dict(development=1,calibration=3,validation=3),negative_families=dict(calibration=99,validation=199),
       budget_rule='min(cap, floor(0.01 * training SD / original quantum + 1e-10)); original quantum unchanged',
       reuse='cap10 exact replay checked in all seven source records; HGW caps2/5 byte-identical to cap10 in all phases; no duplicate null trials',
       processing_pairs=PAIRS,precision_factors=[2,4],retention_fractions=[.75,.5],
       retention_selection='SHA256(v6/retain/dataset/public_row_id); first floor(fraction*n) then original order, same subset across methods/repeats',
       processing_detector='unchanged source detector on compact retained matrix; QIM n-dependent index schedule has no identity resynchronization; WATERMILL pair indices and Dataset-DWT block indices require original layout; incompatible errors recorded, never zero-padded with original values',
       processing_quantization='round to nearest even at factor*original quantum; saved and reread; no post-processing budget or boundary projection',
       processing_threshold='unchanged original calibration threshold; 199 paired conditional wrong-key families if native receiver can run',
       subset_task='score only retained targets; independent fixed row/window model; no invented predictions for deleted records',
       statistics='descriptive three paired repeats; no population FPR or universal utility threshold; no validation-selected recommendation',
       created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write(CONFIG,cfg);print('PROTOCOL_FROZEN',len(files),flush=True)
def lock():
    cfg=read(CONFIG)
    for p,h in cfg['source_files'].items():
        if sha(ROOT/p)!=h:raise AssertionError('Frozen dependency changed '+p)
    return cfg

def saved_record(path):
    if not path.exists():return None
    r=verify_record(path)
    assert r['configuration_sha256']==sha(CONFIG)
    return r
def artifacts(folder):return {rel(p):sha(p) for p in folder.iterdir() if p.name!='record.json'}
def budget_one(did,name,cap,phase,r):
    folder=OUT/'budget'/did/name/f'cap{cap}'/phase/f'r{r}';path=folder/'record.json'
    previous=saved_record(path)
    if previous:return previous
    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
    meth=method(did,name,phase,cap);root,label,key,payload=keys(did,name,phase,r)
    proposed,side,diag=meth.embed(matrix,key,payload);projected=rep.project(proposed.reshape(ticks.shape),ticks,cap)
    candidate=rep.decode(projected).astype(a['values'].dtype)
    np.savez_compressed(folder/'candidate.npz',indices=idx,values=candidate);write(folder/'side.json',side)
    candidate=readnp(folder/'candidate.npz')['values'];side=read(folder/'side.json')
    decoded=rep.encode(candidate).reshape(matrix.shape)
    positive=detect_case(meth,matrix,decoded,side,key,payload);control=detect_case(meth,matrix,matrix,side,key,payload)
    full=a['values'].copy();full[idx]=candidate;task=evaluate(did,full,phase)
    np.savez_compressed(folder/'prediction.npz',prediction=task['prediction'])
    sd=np.where(rep.std==0,1,rep.std);flat=candidate.reshape(-1,candidate.shape[-1]);bound=np.minimum(cap,np.floor(.01*rep.std/rep.quantum+1e-10));delta=abs(decoded-matrix)
    rec=dict(dataset=did,method=name,budget_cap=cap,phase=phase,repeat=r,configuration_sha256=sha(CONFIG),
        source_protocol=source(did,name)[0]['protocol_path'],source_seed=source(did,name)[1]['seed'],
        positive=positive,unmarked_control=control,task_metrics=task['metrics'],task_constraints=task.get('task_constraints',task.get('constraints',task.get('domain_diagnostics',{}))),
        diagnostics=diag,information_bits=meth.information_bits,method_parameters=meth.p,method_capability=meth.capability,
        original_required=meth.capability['original_access'],side_bytes=(folder/'side.json').stat().st_size,
        field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints])))),
        budget_pass=bool((delta<=bound).all()),max_tick_change=float(delta.max()),
        representation_roundtrip_max_ticks=float(abs(decoded-projected.reshape(matrix.shape)).max()),
        watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/sd)**2))),
        total_normalized_rmse=float(np.sqrt(np.mean(((candidate-raw)/sd)**2))),changed_scalar_cells=int(np.count_nonzero(candidate!=represented)),
        support_cells=raw.size,support_samples=len(idx),changed_input_samples=int(np.any(candidate!=represented,axis=tuple(range(1,candidate.ndim))).sum()))
    if phase!='development':rec['null_trials']=key_trials(meth,matrix,decoded,side,payload,root,label+'/'+name+'/null',99 if phase=='calibration' else 199)
    if phase=='validation':
        cps=[folder.parents[1]/'calibration'/f'r{i}'/'record.json' for i in range(3)]
        cal=[read(p) for p in cps]
        assert all(c['configuration_sha256']==sha(CONFIG) and c['budget_cap']==cap for c in cal)
        rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],freeze_threshold(cal))
        rec['calibration_records']={rel(p):sha(p) for p in cps}
    rec.update(status='validation_complete_including_failures' if phase=='validation' else 'completed',seconds=time.monotonic()-start,artifacts=artifacts(folder))
    write(path,rec);return rec
def budget_combo(did,name,cap):
    if cap==10 or name=='HGW':
        records=[dict(phase=p,repeat=r,path=rel(path),sha256=sha(path)) for (p,r),path in sorted(source(did,name)[2].items())]
        receipt=dict(dataset=did,method=name,budget_cap=cap,configuration_sha256=sha(CONFIG),status='reused',
           reason='exact original cap10' if cap==10 else 'HGW inactive budget; all seven artifacts verified equal',records=records)
        write(OUT/'budget'/did/name/f'cap{cap}'/'reuse.json',receipt);return receipt
    rows=[]
    for phase,n in [('development',1),('calibration',3),('validation',3)]:
        for r in range(n):rows.append(budget_one(did,name,cap,phase,r))
    return dict(dataset=did,method=name,budget_cap=cap,status='completed',detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in rows if r['phase']=='validation'))

def selected_metrics(did,a,pred,positions,idx):
    y=a['target'][idx][positions]
    if did=='D01':
        from scripts.rp1.prepare_legacy_tables_v4 import binary_metrics
        return binary_metrics(y,pred[positions])
    from watermark.benchmark.numerical_timeseries_v1 import class_metrics
    with np.load(v3.entry(did)/'model.npz') as f:classes=f['classes']
    return class_metrics(y,pred[positions],classes)
def process_one(did,name,op,r):
    folder=OUT/'processing'/did/name/op/f'r{r}';path=folder/'record.json'
    previous=saved_record(path)
    if previous:return previous
    folder.mkdir(parents=True,exist_ok=True);started=time.monotonic();phase='validation'
    source_path=source(did,name)[2][(phase,r)];old=verify_record(source_path)
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=context(did,phase)
    marked=readnp(source_path.parent/'candidate.npz')['values'];side=read(source_path.parent/'side.json')
    original_controls=readnp(baseline(did,name,phase)/'controls.npz')
    positions=np.arange(len(idx))
    if op.startswith('q'):
        factor=int(op[1:])
        cv=(np.rint((represented/rep.quantum)/factor)*factor*rep.quantum).astype(a['values'].dtype)
        mv=(np.rint((marked/rep.quantum)/factor)*factor*rep.quantum).astype(a['values'].dtype)
    else:
        fraction=int(op[4:])/100
        order=sorted(positions,key=lambda j:hashlib.sha256(f'v6/retain/{did}/{a["row_ids"][idx[j]]}'.encode()).digest())
        positions=np.sort(order[:int(np.floor(fraction*len(idx)))]);cv=represented[positions];mv=marked[positions]
    retained=idx[positions]
    np.savez_compressed(folder/'processed.npz',indices=retained,public_ids=a['row_ids'][retained],positions=positions,unmarked=cv,marked=mv)
    stored=readnp(folder/'processed.npz');cv,mv=stored['unmarked'],stored['marked']
    # Do not use bounded encode: downstream quantization is measured without a repair.
    cc=np.rint(cv/rep.quantum).reshape(-1,matrix.shape[-1]);mc=np.rint(mv/rep.quantum).reshape(cc.shape)
    meth=method(did,name,phase,10);root,label,key,payload=keys(did,name,phase,r)
    rec=dict(dataset=did,method=name,operation=op,phase=phase,repeat=r,configuration_sha256=sha(CONFIG),
        source_record=rel(source_path),source_record_sha256=sha(source_path),original_detection_validation=old['detection_validation'],
        information_bits=old['information_bits'],method_parameters=old['method_parameters'],method_capability=old['method_capability'],
        original_required=old['original_required'],side_bytes=old['side_bytes'],side_unchanged=True,
        retained_samples=len(retained),original_samples=len(idx),retained_fraction=len(retained)/len(idx),
        threshold_source=old['calibration_records'],new_embedding=False)
    try:
        positive=detect_case(meth,cc,mc,side,key,payload)
        control=detect_case(meth,cc,cc,side,key,payload)
    except (IndexError,ValueError) as e:
        if not op.startswith('keep'):raise
        rec.update(detection_status='unsupported_compact_subset',detection_validation=None,
            detector_limitation=dict(type=type(e).__name__,reason=str(e),original_indices_not_remapped=True))
    else:
        trials=key_trials(meth,cc,mc,side,payload,root,label+'/'+name+'/null',199)
        rec.update(positive=positive,unmarked_control=control,null_trials=trials,
           detection_status='evaluated_native_receiver',
           detection_validation=summarize_validation(positive,control,trials,old['detection_validation']['threshold']))
        if op.startswith('keep'):rec['receiver_boundary']='native QIM rebuilds scalar schedules from compact size; no index resynchronization'
    if op.startswith('keep'):
        # Source fixed classifier is row/window independent. Exact retained outputs;
        # no fabricated inputs or scores for removed rows.
        markedpred=readnp(source_path.parent/'prediction.npz')['prediction']
        controlpred=original_controls['represented_prediction'];cleanpred=original_controls['clean_prediction']
        assert len(markedpred)==len(idx)
        tm=selected_metrics(did,a,markedpred,positions,idx);tc=selected_metrics(did,a,controlpred,positions,idx)
        tr=tc;cleanmetrics=selected_metrics(did,a,cleanpred,positions,idx)
        mp,cp,rp=markedpred[positions],controlpred[positions],controlpred[positions]
        taskscope='retained same targets; exact source independent row/window predictions; deletion changes coverage only'
    else:
        fm=a['values'].copy();fm[retained]=mv;fc=a['values'].copy();fc[retained]=cv
        mt=evaluate(did,fm,phase);ct=evaluate(did,fc,phase)
        tm,tc=mt['metrics'],ct['metrics'];mp,cp=mt['prediction'],ct['prediction'];rp=original_controls['represented_prediction']
        br=read(baseline(did,name,phase)/'record.json');tr=br['represented_task'];cleanmetrics=br['clean_task']
        taskscope='same full phase and original task positions; processing applied only to original support'
    np.savez_compressed(folder/'prediction.npz',marked_prediction=mp,processed_control_prediction=cp,represented_control_prediction=rp)
    sd=np.where(rep.std==0,1,rep.std);flat=mv.reshape(-1,mv.shape[-1]);cflat=cv.reshape(-1,cv.shape[-1])
    rec.update(task_metrics=tm,processed_control_task_metrics=tc,represented_control_task_metrics=tr,clean_task_metrics=cleanmetrics,
        task_evaluation_scope=taskscope,prediction_changed_vs_processed_control=int(np.count_nonzero(mp!=cp)),
        prediction_changed_processing_alone=int(np.count_nonzero(cp!=rp)),
        field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints])))),
        processed_control_field_constraints_pass=bool((cflat>=lo).all() and (cflat<=hi).all()),
        processing_control_normalized_rmse=float(np.sqrt(np.mean(((cv-represented[positions])/sd)**2))),
        watermark_vs_processed_control_normalized_rmse=float(np.sqrt(np.mean(((mv-cv)/sd)**2))),
        total_vs_represented_normalized_rmse=float(np.sqrt(np.mean(((mv-represented[positions])/sd)**2))),
        status='completed_including_receiver_limitations',seconds=time.monotonic()-started,artifacts=artifacts(folder))
    write(path,rec);return rec

def run(workers,which):
    lock()
    jobs=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if which in ('all','budget'):
            jobs += [pool.submit(budget_combo,d,m,c) for d in DS for m in METHODS for c in (2,5,10)]
        if which in ('all','processing'):
            jobs += [pool.submit(process_one,d,m,op,r) for d,m in PAIRS for op in (['q2','q4']+(['keep75','keep50'] if d!='D04' else [])) for r in range(3)]
        errors=[]
        for f in as_completed(jobs):
            try:
                r=f.result()
                print(json.dumps({k:r[k] for k in ('dataset','method','budget_cap','operation','repeat','status','detection_status','detection_pass','seconds') if k in r}),flush=True)
            except Exception:
                error=traceback.format_exc();errors.append(error);print(error,flush=True)
    if errors:write(OUT/'execution_errors.json',errors);raise RuntimeError(f'{len(errors)} experiment jobs failed')
    print('ALL_REQUESTED_JOBS_COMPLETED',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=12);p.add_argument('--which',choices=['all','budget','processing'],default='all');args=p.parse_args()
    if args.action=='prepare':prepare(args.workers)
    else:run(args.workers,args.which)
