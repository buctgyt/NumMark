"""Minimal Hydraulic robustness contrast; existing attacks and controls reused."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,argparse,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import parameter_anomaly_v1 as batch
from scripts.rp1 import hydraulic_attacks_v2 as old, image_payload_attacks_v3 as image
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import accepts,upper_binomial
from watermark.benchmark.numerical_timeseries_v1 import sequence_features,predict,class_metrics
read,write,sha,rel=batch.read,batch.write,batch.sha,batch.rel
OUT=batch.OUT/'robustness';CFG=batch.CFG.parent/'robustness_protocol.json'


def selected(): return [p for p in batch.profiles() if p['method'] in ('QIM','ATBaM-adapted')]


def old_path(p,attack,level,r):
    root=old.OUT if p['method']=='QIM' else image.OUT
    return root/'execution'/p['method']/attack/str(level)/f'r{r}'/'record.json'


def control_path(p,attack,level,r):
    return old_path(p,attack,level,r).parent/'arrays.npz' if p['method']=='QIM' else image.control_path(attack,level,r)/'arrays.npz'


def reuse(p):return (p['method']=='QIM' and p['value']==10) or (p['method']=='ATBaM-adapted' and p['value']==1)


def prepare():
    if CFG.exists():return lock()
    batch.lock();files={}
    for p in selected():
        for r in range(3):
            sp=batch.record_path(p,'validation',r)
            for f in sp.parent.iterdir():
                if f.is_file():files[rel(f)]=sha(f)
            for attack in ('delete','update','replace','zero'):
                for level in (30,70):
                    cp=control_path(p,attack,level,r);op=old_path(p,attack,level,r)
                    for f in (cp,op,op.parent/'prediction.npz'):files[rel(f)]=sha(f)
                    if reuse(p):
                        rec=read(op)
                        assert rec['source_record']==rel(sp)
                        assert rec['source_sha256']==sha(sp)
    for f in [Path(__file__),batch.CFG,Path(old.__file__),Path(image.__file__)]:files[rel(f)]=sha(f)
    write(CFG,dict(parent_protocol=rel(batch.CFG),files=files,profiles=6,observations=144,
        reuse_observations=48,new_observations=96,new_embeddings=0,
        scoring='frozen unprocessed thresholds and original per-method59 wrong-credential families',
        task='three-class classifier from existing experiment, paired processed unmarked controls; no anomaly attack expansion',
        controls='original controls, masks, donors and targets reused exactly; public IDs retained'))
    print('ROBUSTNESS_FROZEN',len(files),flush=True)


def lock():
    cfg=read(CFG)
    for f,h in cfg['files'].items():assert sha(ROOT/f)==h,f
    return cfg


def one(p,attack,level,r):
    if reuse(p):return old_path(p,attack,level,r)
    dest=OUT/p['method']/str(p['value'])/attack/str(level)/f'r{r}'/'record.json'
    if dest.exists():
        rec=read(dest);assert rec['protocol_sha256']==sha(CFG)
        for f,h in rec['artifacts'].items():assert sha(dest.parent/f)==h
        return dest
    start=time.monotonic();c=batch.context(p,'validation');sp=batch.record_path(p,'validation',r);original=read(sp)
    saved=batch.util.npload(sp.parent/'candidate.npz',original)
    cp=control_path(p,attack,level,r);ca=batch.util.npload(cp)
    pos=ca['positions'];mask=ca['mask'];marked=saved['values'].copy()
    # QIM controls store transformed arrays; all replacement values can be
    # read directly from their unmarked control at the prescribed mask.
    if attack=='delete':marked=marked[pos].copy()
    elif attack=='replace':marked[mask]=ca['unmarked'][mask]
    else:marked.reshape(-1)[mask]=ca['unmarked'].reshape(-1)[mask]
    clean=ca['unmarked'];other=ca['other'];target=ca['target'];rep=c['rep']
    ids=c['ids'].reshape(len(c['idx']),-1)[pos].ravel()
    m=batch.instance(p,c,'validation',ids=ids if p['method']!='QIM' else None)
    _,_,key,payload=batch.credentials(p,'validation',r);side=read(sp.parent/'side.json')
    x=rep.encode(clean).reshape(-1,4);y=rep.encode(marked).reshape(-1,4);z=rep.encode(other).reshape(-1,4)
    decoder=detect_case if p['method']=='QIM' else batch.im3.detect_case
    positive,control,different=[decoder(m,x,v,side,key,payload) for v in (y,x,z)]
    threshold=original.get('detection_validation',original.get('validation'))['threshold'];trials=[]
    for k in range(59):
        bad=old.h.seed('QIM',r,'wrong-key',k) if p['method']=='QIM' else batch.im2.seed('D15','validation',r,'wrong-key',k)
        dd=[decoder(m,x,v,side,bad,payload) for v in (x,y)]
        if p['method']=='QIM':
            trials.append(dict(family=k,unmarked_score=dd[0]['score'],marked_score=dd[1]['score'],
                accepted=any(accepts(d,threshold) for d in dd)))
        else:
            wrong=np.unpackbits(np.frombuffer(batch.im2.seed('D15','validation',r,'wrong-message',k)[:8],np.uint8))
            trials.append(dict(family=k,score=max(dd[0]['score'],dd[1]['score'],float(np.mean(np.asarray(positive['bits'])==wrong))),
                paper_score=max(dd[0]['paper_score'],dd[1]['paper_score'],float(np.mean(np.asarray(positive['paper_bits'])==wrong)))))
    if p['method']=='QIM':
        false=sum(t['accepted'] for t in trials);upper=upper_binomial(false,59)
        pp,cc,oo=[accepts(d,threshold) for d in (positive,control,different)]
        decision=dict(threshold=threshold,positive_accepted=pp,unmarked_accepted=cc,other_accepted=oo,
            wrong_family_false_count=false,wrong_family_count=59,conditional_upper95=upper,detection_checks_pass=pp and not cc and not oo and upper<=.05)
        native=None
    else:
        decision=batch.im2.existing.decisions(positive,control,different,trials,threshold)
        nt=original['paper_validation']['threshold']
        native=batch.im2.existing.decisions(dict(positive,score=positive['paper_score']),dict(control,score=control['paper_score']),
            dict(different,score=different['paper_score']),[dict(t,score=t['paper_score']) for t in trials],nt)
    model=batch.util.npload(batch.DATA.parent/'model.npz');mp=predict(sequence_features(marked),model)
    if p['method']=='QIM':bp=batch.util.npload(old_path(p,attack,level,r).parent/'prediction.npz')['unmarked']
    else:bp=ca['prediction']
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest.parent/'arrays.npz',marked=marked,indices=c['idx'][pos],positions=pos)
    np.savez_compressed(dest.parent/'prediction.npz',marked=mp,unmarked=bp,target=target)
    rec=dict(dataset='D15',method=p['method'],parameter_value=p['value'],attack=attack,level=level,repeat=r,
        source_record=rel(sp),source_sha256=sha(sp),control_record=rel(cp),control_sha256=sha(cp),protocol_sha256=sha(CFG),
        positive=positive,unmarked_control=control,other_data=different,validation=decision,paper_validation=native,null_trials=trials,
        task_marked=class_metrics(target,mp,model['classes']),task_control=class_metrics(target,bp,model['classes']),
        class_flips=int(np.count_nonzero(mp!=bp)),watermark_nrmse=float(np.sqrt(np.mean(((marked-clean)/rep.std)**2))),
        processing_nrmse=float(np.sqrt(np.mean(((clean-c['represented'][pos])/rep.std)**2))),
        retained_cycles=len(pos),selected_units=len(c['idx'])-len(pos) if attack=='delete' else len(mask),
        rate_denominator=len(c['idx']) if attack in ('delete','replace') else c['raw'].size,
        new_embedding=False,seconds=time.monotonic()-start,
        artifacts={f.name:sha(f) for f in dest.parent.glob('*.npz')})
    write(dest,rec);return dest


def job(p,attack):
    return [rel(one(p,attack,level,r)) for level in (30,70) for r in range(3)]


def run(workers):
    lock();rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs={pool.submit(job,p,a):(p,a) for p in selected() for a in ('delete','update','replace','zero')}
        for f in as_completed(fs):
            p,a=fs[f];paths=f.result()
            for path in paths:rows.append(dict(method=p['method'],parameter_value=p['value'],record=path,sha256=sha(ROOT/path),reused=reuse(p)))
            print('ROBUST_DONE',batch.tag(p),a,flush=True)
    write(OUT/'index.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    prepare() if a.action=='prepare' else run(a.workers)
