"""Fresh-key confirmation of Hydraulic/QIM cap2 under retained and reduced precision."""
from pathlib import Path
import argparse,hashlib,json,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import budget_processing_v6 as old
from scripts.rp1.numerical_methods_v2 import read,write,sha,clean
from watermark.benchmark.runner import derive,detect_case
from watermark.benchmark.detection_protocol import freeze_threshold,key_trials,summarize_validation
OUT=ROOT/'results/rp1_low_budget_precision_v7'
CONFIG=ROOT/'configs/rp1/low_budget_precision_v7/protocol.json'
REPORT=ROOT/'reports/rp1_low_budget_precision_v7'
DID='D15';NAME='QIM';CAP=2;OPS=('none','q2','q4')
SEED='rp1-low-budget-precision-v7/D15/QIM/cap2/fresh-confirmation'
def rel(p):return str(p.relative_to(ROOT))
def keys(r):
    root=hashlib.sha256(SEED.encode()).digest();label=f'D15/validation/r{r}'
    key=hashlib.sha256(root+label.encode()+b'/key').digest()
    payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    return root,label,key,payload
def process(x,q,op):
    return x.copy() if op=='none' else (np.rint(x/q/int(op[1:]))*int(op[1:])*q).astype(x.dtype)
def fields(x,ints,lo,hi):
    flat=x.reshape(-1,x.shape[-1])
    return bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and
        (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
def verify_files(files):
    for p,h in files.items():
        if sha(ROOT/p)!=h:raise AssertionError('Changed frozen file '+p)
def lock():
    cfg=read(CONFIG);verify_files(cfg['source_files'])
    for item in cfg['controls'].values():verify_files(item['files'])
    return cfg
def prepare():
    if CONFIG.exists():
        cfg=lock();print('REUSE_FROZEN_PROTOCOL',cfg['threshold'],flush=True);return
    prior=old.lock();manifest=ROOT/'reports/rp1_budget_processing_v6/delivery_manifest.json'
    verify_files(read(manifest)['files'])
    source_files={**prior['source_files'],**read(manifest)['files'],rel(manifest):sha(manifest)}
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=old.context(DID,'validation')
    ref=old.OUT/'budget'/DID/NAME/'cap2'
    calpaths=[ref/'calibration'/f'r{r}'/'record.json' for r in range(3)]
    calibration=[old.verify_record(p) for p in calpaths];threshold=freeze_threshold(calibration)
    for p in calpaths:source_files[rel(p)]=sha(p)
    source_record=old.verify_record(ref/'validation/r0/record.json')
    assert threshold==source_record['detection_validation']['threshold']
    meth=old.method(DID,NAME,'validation',CAP)
    assert clean(meth.p)==source_record['method_parameters']
    assert clean(meth.capability)==source_record['method_capability']
    _,_,k,payload=old.keys(DID,NAME,'validation',0)
    proposed,side,_=meth.embed(matrix,k,payload)
    replay=rep.decode(rep.project(proposed.reshape(ticks.shape),ticks,CAP)).astype(a['values'].dtype)
    oldcandidate=old.readnp(ref/'validation/r0/candidate.npz')
    assert np.array_equal(idx,oldcandidate['indices']) and np.array_equal(replay,oldcandidate['values'])
    assert clean(side)==read(ref/'validation/r0/side.json')
    previous_keys=set();previous_payloads=set();previous_nulls=set()
    for phase,n in [('development',1),('calibration',3),('validation',3)]:
        for r in range(n):
            _,_,key,msg=old.keys(DID,NAME,phase,r)
            previous_keys.add(hashlib.sha256(key).hexdigest());previous_payloads.add(hashlib.sha256(msg).hexdigest())
            rec=read(ref/phase/f'r{r}'/'record.json')
            previous_nulls.update(t['key_sha256'] for t in rec.get('null_trials',[]))
    registry=[];new_keys=set();new_payloads=set();new_nulls=set()
    for r in range(5):
        root,label,key,msg=keys(r);kh=hashlib.sha256(key).hexdigest();mh=hashlib.sha256(msg).hexdigest()
        nh=[hashlib.sha256(derive(root,label+'/'+NAME+'/null/'+str(i))).hexdigest() for i in range(199)]
        assert kh not in previous_keys|previous_nulls|new_keys|new_nulls
        assert mh not in previous_payloads|new_payloads
        assert not set(nh)&(previous_keys|previous_nulls|new_keys|new_nulls|{kh})
        new_keys.add(kh);new_payloads.add(mh);new_nulls.update(nh)
        registry.append(dict(repeat=r,key_sha256=kh,message_sha256=mh,null_key_sha256=nh))
    controls={}
    priorbase=old.baseline(DID,NAME,'validation')
    baseline=old.readnp(priorbase/'controls.npz')
    assert np.array_equal(baseline['indices'],idx) and np.array_equal(baseline['represented'],represented)
    for op in OPS:
        values=process(represented,rep.quantum,op)
        if op=='none':
            pred=baseline['represented_prediction'];metrics=read(priorbase/'record.json')['represented_task']
            sp=priorbase/'controls.npz';sr=priorbase/'record.json'
        else:
            folder=old.OUT/'processing'/DID/NAME/op/'r0'
            stored=old.readnp(folder/'processed.npz');assert np.array_equal(stored['unmarked'],values) and np.array_equal(stored['indices'],idx)
            pred=old.readnp(folder/'prediction.npz')['processed_control_prediction'];metrics=read(folder/'record.json')['processed_control_task_metrics']
            sp=folder/'processed.npz';sr=folder/'record.json'
        # Deterministic control inference verified before any new marked candidate.
        full=a['values'].copy();full[idx]=values;task=old.evaluate(DID,full,'validation')
        assert np.array_equal(pred,task['prediction'])
        folder=OUT/'controls'/op;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'control.npz',indices=idx,values=values,prediction=pred,truth=a['target'][idx])
        write(folder/'record.json',dict(operation=op,task_metrics=metrics,source_array=rel(sp),source_record=rel(sr),
            source_array_sha256=sha(sp),source_record_sha256=sha(sr),reused=True,task_replay_exact=True,
            field_constraints_pass=fields(values,ints,lo,hi),n_scored=len(pred)))
        controls[op]=dict(path=rel(folder/'control.npz'),record=rel(folder/'record.json'),
             files={rel(p):sha(p) for p in folder.iterdir()})
    write(OUT/'preflight.json',dict(status='pass',prior_cap2_candidate_and_side_exact=True,prior_method_identity_exact=True,
        controls_inference_exact=True,fresh_positive_keys=5,fresh_messages=5,fresh_null_families=995,
        same_wrong_keys_paired_across_operations=True,old_key_collisions=0,calibration_threshold=threshold))
    source_files[rel(OUT/'preflight.json')]=sha(OUT/'preflight.json')
    source_files[rel(Path(__file__))]=sha(Path(__file__))
    cfg=dict(version='low-budget-precision-v7',dataset=DID,method=NAME,budget_cap=CAP,information_bits=64,
        research_question='Does registered cap2 QIM preserve detection and fixed classifier decisions after 2q/4q requantization?',
        source_files=source_files,source_selection_report='reports/rp1_budget_processing_v6/report.md',
        threshold=threshold,calibration_records={rel(p):sha(p) for p in calpaths},
        seed=SEED,repeats=5,operations=list(OPS),key_registry=registry,negative_families=199,
        controls=controls,method_parameters=meth.p,method_capability=meth.capability,
        budget_rule='min(2,floor(0.01*training_std/original_quantum+1e-10)); only embedding is projected',
        precision_rule='zero-origin nearest-even rounding to2q/4q; original dtype save and reread; no repair or reembedding',
        science_requirement='fixed cooler-state classifier outputs and accuracy unchanged on all169 eligible validation windows; engineering task preservation, not general scientific usability',
        joint_rule=['detection_checks_pass','embedding_budget_pass','marked_fields_pass','processed_control_fields_pass',
          'accuracy_equals_represented_control','labels_equal_represented_control','labels_equal_processed_control'],
        independent_axes='new key/message and new wrong-key families only; same data/model/support and old calibration; no dataset-generalization claim',
        stop_rule='exactly5 repeats and3 operations; retain failures; no threshold tuning or extra repeats',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write(CONFIG,cfg);print(json.dumps(dict(status='frozen',threshold=threshold,source_files=len(source_files),repeats=5,validation_records=15)),flush=True)
@lru_cache(None)
def control(op):return old.readnp(ROOT/read(CONFIG)['controls'][op]['path'])
def artifacts(folder):return {rel(p):sha(p) for p in folder.iterdir() if p.name!='record.json'}
def embed_repeat(r):
    cfg=read(CONFIG);folder=OUT/'embedding'/f'r{r}';path=folder/'record.json'
    if path.exists():
        rec=read(path);assert rec['configuration_sha256']==sha(CONFIG);verify_files(rec['artifacts']);return rec
    start=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=old.context(DID,'validation')
    meth=old.method(DID,NAME,'validation',CAP);root,label,key,payload=keys(r)
    proposed,side,diag=meth.embed(matrix,key,payload)
    projected=rep.project(proposed.reshape(ticks.shape),ticks,CAP);candidate=rep.decode(projected).astype(a['values'].dtype)
    np.savez_compressed(folder/'candidate.npz',indices=idx,values=candidate);write(folder/'side.json',side)
    candidate=old.readnp(folder/'candidate.npz')['values'];decoded=rep.encode(candidate).reshape(matrix.shape)
    bound=np.minimum(CAP,np.floor(.01*rep.std/rep.quantum+1e-10));sd=np.where(rep.std==0,1,rep.std)
    rec=dict(dataset=DID,method=NAME,repeat=r,configuration_sha256=sha(CONFIG),key_sha256=hashlib.sha256(key).hexdigest(),
        message_sha256=hashlib.sha256(payload).hexdigest(),information_bits=64,method_parameters=meth.p,method_capability=meth.capability,
        budget_cap=CAP,budget_pass=bool((abs(decoded-matrix)<=bound).all()),max_tick_change=float(abs(decoded-matrix).max()),
        normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/sd)**2))),field_constraints_pass=fields(candidate,ints,lo,hi),
        diagnostics=diag,side_bytes=(folder/'side.json').stat().st_size,seconds=time.monotonic()-start,
        new_embedding=True,status='completed',artifacts=artifacts(folder))
    write(path,rec);return rec
def one(r,op):
    cfg=read(CONFIG);folder=OUT/'validation'/f'r{r}'/op;path=folder/'record.json'
    if path.exists():
        rec=read(path);assert rec['configuration_sha256']==sha(CONFIG);verify_files(rec['artifacts']);return rec
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
    epath=OUT/'embedding'/f'r{r}'/'record.json';embedding=read(epath)
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=old.context(DID,'validation')
    unprocessed=old.readnp(epath.parent/'candidate.npz')['values'];side=read(epath.parent/'side.json')
    values=process(unprocessed,rep.quantum,op)
    np.savez_compressed(folder/'candidate.npz',indices=idx,values=values)
    values=old.readnp(folder/'candidate.npz')['values'];cv=control(op)['values'];basepred=control('none')['prediction']
    cp=control(op)['prediction'];cc=np.rint(cv/rep.quantum).reshape(matrix.shape);mc=np.rint(values/rep.quantum).reshape(matrix.shape)
    meth=old.method(DID,NAME,'validation',CAP);root,label,key,payload=keys(r)
    dt=time.monotonic();positive=detect_case(meth,cc,mc,side,key,payload);unmarked=detect_case(meth,cc,cc,side,key,payload)
    trials=key_trials(meth,cc,mc,side,payload,root,label+'/'+NAME+'/null',199)
    validation=summarize_validation(positive,unmarked,trials,cfg['threshold']);detect_seconds=time.monotonic()-dt
    full=a['values'].copy();full[idx]=values;task=old.evaluate(DID,full,'validation');pred=task['prediction']
    np.savez_compressed(folder/'prediction.npz',prediction=pred,truth=control(op)['truth'],indices=idx)
    bm=read(ROOT/cfg['controls']['none']['record'])['task_metrics'];cm=read(ROOT/cfg['controls'][op]['record'])['task_metrics']
    exact_labels=bool(np.array_equal(pred,basepred));processed_labels=bool(np.array_equal(pred,cp))
    marked_ok=fields(values,ints,lo,hi);control_ok=fields(cv,ints,lo,hi);same_acc=task['metrics']['accuracy']==bm['accuracy']
    joint=bool(validation['detection_checks_pass'] and embedding['budget_pass'] and marked_ok and control_ok and same_acc and exact_labels and processed_labels)
    sd=np.where(rep.std==0,1,rep.std)
    rec=dict(dataset=DID,method=NAME,repeat=r,operation=op,configuration_sha256=sha(CONFIG),
       embedding_record=rel(epath),embedding_record_sha256=sha(epath),processed_control=cfg['controls'][op],
       calibration_records=cfg['calibration_records'],key_sha256=hashlib.sha256(key).hexdigest(),
       message_sha256=hashlib.sha256(payload).hexdigest(),information_bits=64,method_parameters=meth.p,
       method_capability=meth.capability,original_required=meth.capability['original_access'],side_bytes=embedding['side_bytes'],
       positive=positive,unmarked_control=unmarked,null_trials=trials,detection_validation=validation,
       task_metrics=task['metrics'],represented_control_task_metrics=bm,processed_control_task_metrics=cm,
       accuracy_change_vs_represented_pp=100*(task['metrics']['accuracy']-bm['accuracy']),
       accuracy_change_vs_processed_pp=100*(task['metrics']['accuracy']-cm['accuracy']),
       labels_changed_vs_represented=int(np.count_nonzero(pred!=basepred)),
       labels_changed_vs_processed=int(np.count_nonzero(pred!=cp)),
       labels_changed_processing_alone=int(np.count_nonzero(cp!=basepred)),scored_windows=len(pred),
       field_constraints_pass=marked_ok,processed_control_field_constraints_pass=control_ok,embedding_budget_pass=embedding['budget_pass'],
       watermark_vs_processed_control_normalized_rmse=float(np.sqrt(np.mean(((values-cv)/sd)**2))),
       processing_alone_normalized_rmse=float(np.sqrt(np.mean(((cv-represented)/sd)**2))),
       total_vs_represented_normalized_rmse=float(np.sqrt(np.mean(((values-represented)/sd)**2))),
       final_max_ticks_vs_represented=float(abs(mc-matrix).max()),joint_requirement_pass=joint,
       method_settings_unchanged=True,detection_seconds=detect_seconds,seconds=time.monotonic()-started,
       status='completed_including_detection_failures',artifacts=artifacts(folder))
    write(path,rec);return rec
def repeat(r):
    embed_repeat(r);rows=[]
    for op in OPS:
        rec=one(r,op);rows.append(rec)
        print(json.dumps(dict(repeat=r,operation=op,detection=rec['detection_validation']['detection_checks_pass'],
            accuracy=rec['task_metrics']['accuracy'],joint=rec['joint_requirement_pass'])),flush=True)
    return rows
def run(workers):
    cfg=lock()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(repeat,r) for r in range(cfg['repeats'])]
        for f in as_completed(fs):f.result()
    print('ALL15_CONFIRMATIONS_COMPLETED',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=5);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:run(args.workers)
