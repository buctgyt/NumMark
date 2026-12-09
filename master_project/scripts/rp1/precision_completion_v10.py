"""Gap-only precision evaluation: 12 existing candidates, 24 processed states."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as old
from scripts.rp1.report_budget_processing_v6 import comparison
from watermark.benchmark.detection_protocol import upper_binomial
OUT=ROOT/'results/rp1_evidence_completion_v10'
CFG=ROOT/'configs/rp1/evidence_completion_v10/precision_protocol.json'
DATASETS=('D04','D19');METHODS=('SelfID','SensorStream');OPS=(2,4)
read,write,sha=old.read,old.write,old.sha

def rel(p):return str(p.resolve().relative_to(ROOT))
def fingerprint(obj):return hashlib.sha256(json.dumps(old.clean(obj),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def arrhash(x):return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+np.ascontiguousarray(x).tobytes()).hexdigest()
def process(x,q,factor):return (np.rint((x/q)/factor)*factor*q).astype(x.dtype)
def ticks(x,q):return np.rint(x/q) # deliberately no bound repair after real processing

def fields(x,did):
    ints,lo,hi=old.old.training(did)[2:];f=x.reshape(-1,x.shape[-1])
    return bool(np.isfinite(f).all() and (f>=lo).all() and (f<=hi).all() and (not ints or np.array_equal(f[:,ints],np.rint(f[:,ints]))))

def source(did,name,repeat):return old.OUT/'execution'/did/name/'validation'/f'r{repeat}'
def artifacts(folder):return {rel(p):sha(p) for p in folder.iterdir() if p.is_file() and p.name!='record.json'}
def verify_record(path):
    r=read(path)
    for p,h in r['artifacts'].items():assert sha(ROOT/p)==h
    return r

def lock():
    p=read(CFG)
    for path,h in p['files'].items():assert sha(ROOT/path)==h, path
    return p

def prepare():
    if CFG.exists():lock();return
    old.check_frozen()
    files=[Path(__file__),Path(old.methods.__file__),ROOT/'scripts/rp1/report_budget_processing_v6.py',ROOT/'tests/test_evidence_completion_v10.py']
    files += [ROOT/'configs/rp1/literature_comparison_v9/protocol.json',ROOT/'configs/rp1/literature_adaptation_v8/protocol.json']
    jobs=[]
    for did in DATASETS:
        a,m,rep,idx,neg,raw,orig,represented,x,*_=old.context(did,'validation')
        assert len(idx)==64 and not np.intersect1d(idx,neg).size
        files += list(old.old.directory(did).glob('*.npz'))+list(old.old.directory(did).glob('*.json'))
        files += list((old.OUT/'controls'/did/'validation').glob('*'))
        for name in METHODS:
            for repeat in range(3):
                folder=source(did,name,repeat);rec=read(folder/'record.json')
                for p,h in rec['artifacts'].items():assert sha(folder/p)==h
                files += [p for p in folder.iterdir() if p.is_file()]
                for factor in OPS:
                    identity=dict(dataset=did,prepared=sha(old.old.directory(did)/'prepared.npz'),model=sha(old.old.directory(did)/'model.npz'),
                      source_record=sha(folder/'record.json'),candidate=sha(folder/'candidate.npz'),side=sha(folder/'side.json'),
                      method=name,method_code=sha(Path(old.methods.__file__)),representation=rep.to_dict(),
                      threshold=rec['validation']['threshold'],key=rec['key_hex'],payload=rec['payload_hex'],
                      operation=f'q{factor}',support=idx.tolist(),null_policy='same59 source families; marked and unmarked both processed',task='frozen full phase plus affected positions')
                    jobs.append(dict(dataset=did,method=name,repeat=repeat,factor=factor,evaluation_id=fingerprint(identity),identity=identity))
    assert len(jobs)==len({j['evaluation_id'] for j in jobs})==24
    # Earlier processing tables contain no matching method identity.
    import csv
    with (ROOT/'reports/rp1_budget_processing_v6/processing_records.csv').open() as f:
        earlier=list(csv.DictReader(f))
    assert not any(r['method'] in METHODS for r in earlier)
    protocol=dict(version='precision-completion-v10',jobs=jobs,new_embeddings=0,new_models=0,
      purpose='Fill missing processing evidence for four method-dataset combinations',
      scope='Previously exposed validation data; paired processing sensitivity, not independent new-data confirmation',
      operation='round-to-nearest-even at2q/4q; publish/read back; no projection or clipping afterwards',
      controls='four shared processed-unmarked task controls; process same disjoint other-data negatives',
      calibration='reuse original unprocessed calibration threshold; never recalibrate for operation',
      files={rel(p):sha(p) for p in files if p.is_file()})
    write(CFG,protocol)
    write(OUT/'precision_execution_plan.json',dict(jobs=jobs,reused_unprocessed_candidates=12,shared_controls=4,
      existing_v6_method_overlap=0,unchanged_configs='v6/v7/v8/v9 not rerun',new_embeddings=0))
    for did in DATASETS:
        a,m,rep,idx,neg,raw,orig,represented,x,*_=old.context(did,'validation')
        for factor in OPS:
            folder=OUT/'controls'/did/f'q{factor}';folder.mkdir(parents=True,exist_ok=True)
            if (folder/'record.json').exists():verify_record(folder/'record.json');continue
            control=process(represented,rep.quantum,factor)
            other=process(rep.decode(rep.encode(a['values'][neg])).astype(raw.dtype),rep.quantum,factor)
            full=a['values'].copy();full[idx]=control;task=old.old.evaluate(did,full,'validation')
            np.savez_compressed(folder/'arrays.npz',values=control,other=other,indices=idx,negative_indices=neg,prediction=task['prediction'])
            write(folder/'record.json',dict(dataset=did,factor=factor,task_metrics=task['metrics'],task_constraints=task.get('task_constraints',{}),
                field_constraints_pass=fields(control,did),values_sha256=arrhash(control),new_task_training=False,artifacts=artifacts(folder)))
    print('PREPARED_24_JOBS_4_CONTROLS',flush=True)

def decision(positive,unmarked,other,trials,threshold):
    false=sum(any(t['score']>=threshold for t in trials if t['family']==k) for k in range(59))
    upper=upper_binomial(false,59)
    return dict(threshold=threshold,positive_accepted=bool(positive['score']>=threshold),
      unmarked_accepted=bool(unmarked['score']>=threshold),other_data_accepted=bool(other['score']>=threshold),
      false_families=false,families=59,conditional_upper95=upper,
      detection_checks_pass=bool(positive['score']>=threshold and unmarked['score']<threshold and other['score']<threshold and upper<=.05))

def one(job):
    did,name,repeat,factor=[job[k] for k in ('dataset','method','repeat','factor')]
    folder=OUT/'precision'/did/name/f'q{factor}'/f'r{repeat}';path=folder/'record.json'
    if path.exists():
        rec=verify_record(path);assert rec['evaluation_id']==job['evaluation_id'];return rec
    start=time.monotonic();sf=source(did,name,repeat);sr=read(sf/'record.json')
    a,m,rep,idx,neg,raw,orig,represented,x,*_=old.context(did,'validation')
    method=old.instance(name,did,'validation');key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex'])
    with np.load(sf/'candidate.npz',allow_pickle=False) as z:marked=z['values']
    candidate=process(marked,rep.quantum,factor);side=read(sf/'side.json')
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'processed.npz',values=candidate,indices=idx)
    candidate=np.load(folder/'processed.npz',allow_pickle=False)['values']
    cp=OUT/'controls'/did/f'q{factor}';cr=verify_record(cp/'record.json')
    with np.load(cp/'arrays.npz',allow_pickle=False) as z:cv,other,controlpred=z['values'],z['other'],z['prediction']
    mc,cc,oc=[ticks(v,rep.quantum).reshape(x.shape) for v in (candidate,cv,other)]
    positive,unmarked,negative=[method.detect(v,key,payload,side) for v in (mc,cc,oc)]
    trials=[]
    for k in range(59):
        badkey=old.seed(did,name,'validation',repeat,'null-key',k)
        badpayload=old.seed(did,name,'validation',repeat,'null-message',k)[:len(payload)] if name=='SelfID' else payload
        for label,v in [('marked',mc),('unmarked',cc)]:
            trials.append(dict(family=k,input=label,score=method.detect(v,badkey,badpayload,side)['score']))
    validation=decision(positive,unmarked,negative,trials,sr['validation']['threshold'])
    full=a['values'].copy();full[idx]=candidate;task=old.old.evaluate(did,full,'validation')
    pred=task['prediction'];np.savez_compressed(folder/'prediction.npz',prediction=pred)
    with np.load(old.OUT/'controls'/did/'validation/arrays.npz',allow_pickle=False) as z:basepred=z['represented_prediction']
    score_idx=np.flatnonzero((a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool)));affected=np.isin(score_idx,idx)
    assert np.array_equal(pred[~affected],basepred[~affected]) and np.array_equal(controlpred[~affected],basepred[~affected])
    paired={scope:{'processing_alone':comparison(did,basepred[mask],controlpred[mask]),
       'watermark_increment':comparison(did,controlpred[mask],pred[mask]),
       'total':comparison(did,basepred[mask],pred[mask])} for scope,mask in [('full',np.ones(len(pred),bool)),('affected',affected)]}
    sd=np.where(rep.std>0,rep.std,1)
    rec=dict(dataset=did,method=name,repeat=repeat,operation=f'q{factor}',evaluation_id=job['evaluation_id'],
      protocol_sha256=sha(CFG),source_record=rel(sf/'record.json'),source_record_sha256=sha(sf/'record.json'),
      control_record=rel(cp/'record.json'),control_record_sha256=sha(cp/'record.json'),
      positive=positive,unmarked=unmarked,other_data=negative,null_trials=trials,validation=validation,
      original_validation=sr['validation'],information_bits=sr['information_bits'],side_bytes=sr['side_bytes'],
      embedding_budget_pass=sr['budget_pass'],field_constraints_pass=fields(candidate,did),
      processed_control_field_constraints_pass=cr['field_constraints_pass'],task_metrics=task['metrics'],
      processed_control_task_metrics=cr['task_metrics'],task_constraints=task.get('task_constraints',{}),paired=paired,
      affected_score_samples=int(affected.sum()),total_score_samples=len(pred),support_cells=candidate.size,
      processing_normalized_rmse=float(np.sqrt(np.mean(((cv-represented)/sd)**2))),
      watermark_increment_normalized_rmse=float(np.sqrt(np.mean(((candidate-cv)/sd)**2))),
      values_sha256=arrhash(candidate),precision_effective=bool(not np.array_equal(candidate,marked)),
      bytes=(folder/'processed.npz').stat().st_size,new_embedding=False,new_training=False,
      usability_judgment='task changes reported; no application tolerance supplied',seconds=time.monotonic()-start,artifacts=artifacts(folder))
    write(path,rec);print('PRECISION_DONE',did,name,factor,repeat,validation['detection_checks_pass'],flush=True);return rec

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        cfg=lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(one,j) for j in cfg['jobs']]):f.result()
