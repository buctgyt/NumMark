"""Match the zero-attack negative credential cohort to v2/v3 processed inputs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import argparse,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import hydraulic_joint_v3 as joint
h,v2=joint.h,joint.v2
read,write,sha=joint.read,joint.write,joint.sha
OUT=joint.OUT/'matched_reference';CFG=ROOT/'configs/rp1/hydraulic_joint_v3/matched_reference.json'
def rel(p):return str(p.relative_to(ROOT))
def prepare():
    if CFG.exists():return lock()
    write(CFG,dict(dataset='D15',methods=h.METHODS,repeats=3,wrong_families=59,
        purpose='Separate attack effects from the historical 199-versus59 and different wrong-key cohort. Same unprocessed candidates, no threshold tuning.',
        source_files={rel(Path(__file__)):sha(Path(__file__)),rel(joint.CFG):sha(joint.CFG),rel(v2.OUT/'unprocessed_reference.json'):sha(v2.OUT/'unprocessed_reference.json')}))
def lock():
    joint.lock();cfg=read(CFG)
    for p,d in cfg['source_files'].items():assert sha(ROOT/p)==d,p
    return cfg
def job(name):
    refs={(r['method'],r['repeat']):r for r in read(v2.OUT/'unprocessed_reference.json')}
    for r in range(3):
        dest=OUT/name/f'r{r}'/'record.json'
        if dest.exists():
            assert read(dest)['protocol_sha256']==sha(CFG)
            continue
        c,old,sp,pos,y,mv,cv,ov,mask,donors=v2.attacked(name,'update',0,r)
        cc=np.rint(cv/c['rep'].quantum).reshape(-1,4);mc=np.rint(mv/c['rep'].quantum).reshape(-1,4);oc=np.rint(ov/c['rep'].quantum).reshape(-1,4)
        meth,_=v2.fix.receiver(name,pos);key,payload=h.credentials(name,r,old);side=read(sp.parent/'side.json')
        threshold=old.get('detection_validation',old.get('validation'))['threshold']
        results=[h.detect(name,meth,cc,x,side,key,payload) for x in (mc,cc,oc)]
        assert results[0]['score']==old['positive']['score']
        trials=[]
        for k in range(59):
            bad=h.seed(name,r,'wrong-key',k);bp=h.seed(name,r,'wrong-message',k)[:len(payload)] if name=='SelfID' else payload
            rr=[h.detect(name,meth,cc,x,side,bad,bp) for x in (cc,mc)]
            accepted=any(h.accepted(name,x,threshold) for x in rr)
            item=dict(family=k,unmarked_score=rr[0]['score'],marked_score=rr[1]['score'])
            if name=='Li2005-adapted':
                wrong=np.unpackbits(np.frombuffer(h.seed(name,r,'wrong-recipient',k)[:8],np.uint8))
                score=float(np.mean(np.asarray(results[0]['bits'])==wrong));item['wrong_recipient_score']=score;accepted=accepted or score>=threshold
            item['accepted']=accepted;trials.append(item)
        pp,cl,ot=[h.accepted(name,x,threshold) for x in results];false=sum(t['accepted'] for t in trials);upper=v2.upper_binomial(false,59)
        ref=refs[(name,r)]
        write(dest,dict(dataset='D15',method=name,repeat=r,protocol_sha256=sha(CFG),source_record=rel(sp),source_sha256=sha(sp),threshold=threshold,
            positive=results[0],unmarked_control=results[1],other_data=results[2],null_trials=trials,
            detection_pass=bool(pp and not cl and not ot and upper<=.05),historical_reference_pass=ref['detection_pass'],
            source_validation=ref['source_validation'],other_accepted=ot,
            validation=dict(positive_accepted=pp,unmarked_accepted=cl,other_accepted=ot,wrong_family_false_count=false,wrong_family_count=59,
                conditional_upper95=upper,detection_checks_pass=bool(pp and not cl and not ot and upper<=.05)),
            reuse='same saved unprocessed input; only aligned negative cohort; no embedding,training or threshold calibration'))
    return name
def run():
    cfg=lock()
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        for n in pool.map(job,cfg['methods']):print('REFERENCE',n,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();globals()[a.action]()
