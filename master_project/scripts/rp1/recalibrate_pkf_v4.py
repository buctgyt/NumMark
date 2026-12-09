"""PKF: larger independently seeded calibration, fresh holdout negatives, unchanged detector.

v3's20-family max was inadequate. v4 fixes200 calibration and60 fresh holdout
families before running either; no threshold is chosen from validation or science.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,hmac,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import daily_remaining_v2 as m
import expanded_methods_v5 as impl

def family(arg):
    stage,i=arg;key=KEY if stage=='positive' else hmac.new(SECRET,f'RP1-PKF-v4/{WHICH}/{stage}/{i:03d}'.encode(),hashlib.sha256).digest();rows=[]
    for host,x in ORIGINAL.items():
        k=m.yearkey(key,host) if WHICH=='daily' else key;n=x.shape[1]//2*2;oo=impl.pkf_score(x[:,:n],k,.05)
        for pid in POINTS:
            aa=impl.pkf_score(ARRAYS[pid,host][:,:n],k,.05)
            for label,r in [('Original',oo),('marked',aa)]:rows.append(dict(stage=stage,key_index=i,point=pid,host=host,label=label,**r))
    return rows

def run(which):
    global WHICH,SECRET,KEY,ORIGINAL,ARRAYS,POINTS
    WHICH=which;SECRET=m.old.read_hex_root(m.ROOT/'keys/watermark_v1.key');KEY=m.old.manifest_key(SECRET,'embed_001');POINTS=[f'pkf_{a}' for a in [.001,.01,.1,.3,1.,3.]];ORIGINAL={};ARRAYS={}
    if which=='weekly':
        import weekly_detection_repair_v3 as w
        base=w.OUT
        for start in range(w.p.START,w.p.STOP,52):
            d=w.p.old.load_data(start,start+52);ORIGINAL[start]=d['x'];w.b.START,w.b.STOP=start,start+52
            for pid in POINTS:ARRAYS[pid,start]=w.b.read_nc(base/'candidates'/f'{pid}_{start}.nc',d)
    else:
        import daily_ss_pkf_v3 as d
        d.configure();base=d.OUT;_,_,dates,_,x,_=m.load();years=dates.astype('datetime64[Y]').astype(int)+1970
        allarrays={pid:m.candidate(pid).T.copy() for pid in POINTS}
        for yr in range(2013,2022):
            sel=years==yr;ORIGINAL[yr]=x[sel].T.copy()
            for pid in POINTS:ARRAYS[pid,yr]=allarrays[pid][:,sel].copy()
    out=base/'pkf_detection_v4';out.mkdir(exist_ok=True);reg=out/'configuration.json'
    if not reg.exists():m.dump(reg,dict(calibration_families=200,validation_families=60,points=POINTS,hosts=list(ORIGINAL),script_sha256=m.sha(__file__),implementation_sha256=m.sha(impl.__file__),candidates_sha256=m.sha(base/'candidates.json'),
        rule='perpoint threshold=nextafter(max(correct-keyOriginal scores,all200 calibration-family Original/marked scores)). Freeze threshold before inspecting fresh60 validation families.',
        history='v3 20 calibration families yielded heldout false positives. Preservev3; thisv4 is an independently seeded confirmation, not reclassification of its holdout.',scope='One embedding key; absence of FPs is not proof of zero population FPR.'))
    else:assert m.read(reg)['script_sha256']==m.sha(__file__)
    if not(out/'positive.json').exists():m.dump(out/'positive.json',family(('positive',0)))
    pos=m.read(out/'positive.json');thresholds={}
    for stage,count in [('calibration',200),('validation',60)]:
        missing=[i for i in range(count) if not(out/f'{stage}_{i:03d}.json').exists()]
        with ProcessPoolExecutor(max_workers=16) as pool:
            for i,r in zip(missing,pool.map(family,[(stage,i) for i in missing])):
                m.dump(out/f'{stage}_{i:03d}.json',r)
                if (i+1)%10==0:print(which,stage,i+1,flush=True)
        if stage=='calibration':
            cal=[r for i in range(count) for r in m.read(out/f'{stage}_{i:03d}.json')]
            thresholds={pid:float(np.nextafter(max(r['score'] for r in pos+cal if r['point']==pid and (r['stage']=='calibration' or r['label']=='Original')),np.inf)) for pid in POINTS};m.dump(out/'thresholds.json',thresholds)
    nulls=[r for i in range(60) for r in m.read(out/f'validation_{i:03d}.json')];summ=[]
    for r in pos+nulls:r['accepted']=bool(r['score']>=thresholds[r['point']])
    for pid in POINTS:
        pp=[r for r in pos if r['point']==pid and r['label']=='marked'];ff=sum(any(r['accepted'] for r in nulls if r['point']==pid and r['key_index']==i) for i in range(60))
        summ.append(dict(point=pid,positive_blocks=sum(r['accepted'] for r in pp),total_blocks=len(pp),threshold=thresholds[pid],Original_false_accepts=sum(r['accepted'] for r in pos if r['point']==pid and r['label']=='Original'),validation_false_families=ff,validation_families=60))
    m.dump(out/'summary.json',dict(status='COMPLETE',points=summ,positive=pos,nulls=nulls,configuration_sha256=m.sha(reg)));print(which,'COMPLETE',summ,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('which',choices=['weekly','daily']);a=p.parse_args();run(a.which)
