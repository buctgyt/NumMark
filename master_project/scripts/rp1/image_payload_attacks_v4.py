"""Reuse the existing60 Hydraulic processing controls for five new methods."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import image_payload_v4 as run, image_payload_attacks_v3 as old
OUT=run.OUT/'robustness';CFG=run.CFG/'robustness_protocol.json'
ATTACKS,LEVELS=old.ATTACKS,old.LEVELS
read,write,sha=run.read,run.write,run.sha


def prepare():
    if CFG.exists():return lock()
    run.lock();old.lock();files={str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    files.update(read(run.CFG/'protocol.json')['frozen_files'])
    files[str((run.CFG/'protocol.json').relative_to(ROOT))]=sha(run.CFG/'protocol.json')
    for a in ATTACKS:
        for level in LEVELS:
            for j in range(3):
                cp=old.control_path(a,level,j)
                for name in ('record.json','arrays.npz'):files[str((cp/name).relative_to(ROOT))]=sha(cp/name)
    for name in run.NAMES:
        for j in range(3):
            p=run.location('D15',name,'validation',j)
            for f in p.iterdir():
                if f.is_file():files[str(f.relative_to(ROOT))]=sha(f)
            assert (p/'record.json').exists()
    write(CFG,dict(version='image-payload-v4-hydraulic',dataset='D15',methods=run.NAMES,
        attacks=ATTACKS,levels=LEVELS,repeats=3,new_embeddings=0,new_controls=0,
        source_controls='results/rp1_image_payload_v3/robustness/controls',
        processing='exact same masks, donors, IDs, labels and processing values; no repair',
        receiver='source side.json retained, including initial centers and original DCT group count',
        threshold='inherit source calibration threshold; native/postprocessing views calibrated separately before attacks',
        negatives='59 source validation wrong-key/message families, same processed controls; conditional not population claim',
        claims='conventional attacks only; no Zhou TTP ownership or additive-attack claim',files=files))
    print('FROZEN_ATTACKS',len(files),'dependencies; reused60 controls',flush=True)


def lock():
    p=read(CFG)
    for f,h in p['files'].items():assert sha(ROOT/f)==h,f
    return p


def one(name,a,level,j):
    path=OUT/'execution'/name/a/str(level)/f'r{j}'
    if (path/'record.json').exists():
        r=read(path/'record.json');assert r['protocol_sha256']==sha(CFG)
        for f,h in r['artifacts'].items():assert sha(path/f)==h
        return r
    start=time.monotonic();c=old.context();cp=old.control_path(a,level,j)
    cr=read(cp/'record.json');assert sha(cp/'arrays.npz')==cr['arrays_sha256']
    z=dict(np.load(cp/'arrays.npz',allow_pickle=False));pos=z['positions']
    source=run.location('D15',name,'validation',j)/'record.json';sr=read(source)
    side=read(source.parent/'side.json');marked=np.load(source.parent/'candidate.npz',allow_pickle=False)['values']
    values=old.transform(marked,a,z);path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'candidate.npz',values=values,indices=c['idx'][pos])
    values=np.load(path/'candidate.npz',allow_pickle=False)['values']
    ids=c['ids'].reshape(len(c['idx']),-1)[pos].ravel();method=run.instance(name,c,ids=ids)
    matrices=[c['rep'].encode(v).reshape(-1,4) for v in (values,z['unmarked'],z['other'])]
    key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex'])
    positive,clean,other=[run.detect_case(method,None,v,side,key,payload) for v in matrices]
    null=[]
    for k in range(59):
        bad=run.seed('D15','validation',j,'wrong-key',k)
        dec=[run.detect_case(method,None,v,side,bad,payload) for v in (matrices[1],matrices[0])]
        wrong=np.unpackbits(np.frombuffer(run.seed('D15','validation',j,'wrong-message',k)[:8],np.uint8))
        scores=[d['score'] for d in dec]+[float(np.mean(np.asarray(positive['bits'])==wrong))]
        native=[d['paper_score'] for d in dec]+[float(np.mean(np.asarray(positive['paper_bits'])==wrong))]
        null.append(dict(family=k,score=max(scores),paper_score=max(native),wrong_key_clean=scores[0],wrong_key_marked=scores[1],wrong_message=scores[2]))
    decision=run.base.existing.decisions(positive,clean,other,null,sr['validation']['threshold'])
    nv=run.base.existing.decisions(*[dict(d,score=d['paper_score']) for d in (positive,clean,other)],
        [dict(n,score=n['paper_score']) for n in null],sr['paper_validation']['threshold'])
    pred=old.prediction(values,pos);np.savez_compressed(path/'prediction.npz',prediction=pred)
    classes=np.load(run.base.prior.directory('D15')/'model.npz',allow_pickle=False)['classes']
    std=np.where(c['rep'].std>0,c['rep'].std,1)
    r=dict(dataset='D15',method=name,attack=a,level=level,repeat=j,status='evaluated_including_failures',
        source_record=str(source.relative_to(ROOT)),source_sha256=sha(source),source_side_sha256=sha(source.parent/'side.json'),
        protocol_sha256=sha(CFG),control_record=str((cp/'record.json').relative_to(ROOT)),control_sha256=sha(cp/'record.json'),
        information_bits=64,coded_bits=112 if name==run.methods.ZHOU else 64,new_embedding=False,
        positive=positive,unmarked=clean,other_data=other,null_trials=null,validation=decision,paper_validation=nv,
        source_validation=sr['validation'],task_marked=old.class_metrics(z['target'],pred,classes),
        task_control=old.class_metrics(z['target'],z['prediction'],classes),class_flips=int(np.count_nonzero(pred!=z['prediction'])),
        stats_marked=old.stats(values),selected_units=cr['selected_units'],rate_denominator=cr['rate_denominator'],retained_cycles=len(pos),
        watermark_nrmse=float(np.sqrt(np.mean(((values-z['unmarked'])/std)**2))),
        processing_nrmse=float(np.sqrt(np.mean(((z['unmarked']-c['represented'][pos])/std)**2))),
        seconds=time.monotonic()-start,artifacts={f.name:sha(f) for f in path.glob('*.npz')})
    write(path/'record.json',r)
    print(name,a,level,j,'detect',decision['detection_checks_pass'],'full',positive['payload_match'],flush=True)
    return r


def job(name,a):
    for level in LEVELS:
        for j in range(3):one(name,a,level,j)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(job,n,a) for n in run.NAMES for a in ATTACKS]):f.result()
