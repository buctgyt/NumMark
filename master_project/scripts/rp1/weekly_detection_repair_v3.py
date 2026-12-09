"""SS/PKF expanded amplitude experiment; same frozen 364-week event evaluation.
Large amplitudes are mechanism tests, not scientific tolerances. Retain failures.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import json,hmac,hashlib
from pathlib import Path
from datetime import date
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import weekly_b2_completion_v3 as base
from owb.methods import ScalarMethod
from owb.payload import result,evaluate
from run_daily_watermarks_v1 import PAYLOAD
c=base.coverage;p=base.p;b=base.b;ROOT=base.ROOT;impl=base.impl
OUT=ROOT/'results/rp1_weekly_detection_repair_v3';REG=ROOT/'configs/rp1/rp1_weekly_detection_repair_v3.json'
POINTS=[dict(point_id=f'ss_{a}',method='SS',parameters=dict(strength=a)) for a in [.3,1.,3.]]+[dict(point_id=f'pkf_{a}',method='PKF-adapted',parameters=dict(amplitude=a,width=.05)) for a in [.001,.01,.1,.3,1.,3.]]
def family(arg):
    stage,i=arg;key=KEY if stage=='positive' else hmac.new(SECRET,f'RP1-SS-PKF-v3/{stage}/{i:03d}'.encode(),hashlib.sha256).digest();rows=[]
    sm=ScalarMethod('SS').prepare(DS[p.START]['x'].size,key);bits,aux=sm._maps;counts=np.bincount(bits,minlength=240)
    def score_ss(x):
        x=x.ravel();means=np.bincount(bits,weights=x,minlength=240)/counts;v=x-means[bits]
        num=np.bincount(bits,weights=v*aux,minlength=240);energy=np.bincount(bits,weights=v*v,minlength=240)
        scores=np.divide(num,np.sqrt(energy*counts),out=np.zeros(240),where=energy>0);rr=result(scores);ee=evaluate(rr,PAYLOAD)
        return dict(score=1-ee['coded_BER'],BER=ee['coded_BER'],native_accept=bool(rr['crc_pass'] and ee['payload_recovered'] and np.all(energy>0)))
    for start,d in DS.items():
        so=score_ss(d['x']);po=impl.pkf_score(d['x'],key,.05)
        for q in POINTS:
            pid=q['point_id'];ss=q['method']=='SS';oo=so if ss else dict(po,native_accept=True);aa=score_ss(ARRAYS[pid,start]) if ss else dict(impl.pkf_score(ARRAYS[pid,start],key,.05),native_accept=True)
            for host,s in [('Original',oo),('marked',aa)]:rows.append(dict(stage=stage,key_index=i,point=pid,host=start,label=host,**s))
    return rows

def run():
    global SECRET,KEY,DS,ARRAYS
    OUT.mkdir(exist_ok=True);SECRET=b.read_hex_root(ROOT/'keys/watermark_v1.key');KEY=b.manifest_key(SECRET,'embed_001')
    if not REG.exists():b.dump(REG,dict(points=POINTS,hosts=[[a,a+52] for a in range(p.START,p.STOP,52)],script_sha256=b.sha(__file__),
      implementation_sha256={str(Path(f).relative_to(ROOT)):b.sha(f) for f in [impl.__file__,ROOT/'SciWaterBench/owb/methods.py']},
      detection='Correct-key Original plus20 calibration key families, disjoint60 validation families; SS exact payload andCRC required; PKF keyed frequency score. One embedding key.',
      rationale='SS earlier7 amplitudes<=.1 failed; test .3,1,3. PKF retain .001,.01,.1 and extend .3,1,3 at unchanged width .05; no host normalization or posthoc selection.',
      science='All saved candidates, irrespective of detection, same seven regions and five weekly events',RP2=False))
    else:assert p.read(REG)['script_sha256']==b.sha(__file__)
    DS={a:p.old.load_data(a,a+52) for a in range(p.START,p.STOP,52)};ARRAYS={};pp=[];manifest=[];sm=ScalarMethod('SS').prepare(DS[p.START]['x'].size,KEY)
    for q in POINTS:
        sources=[];pid=q['point_id']
        for start,d in DS.items():
            b.START,b.STOP=start,start+52;path=OUT/'candidates'/f'{pid}_{start}.nc';path.parent.mkdir(exist_ok=True)
            if path.exists():y=b.read_nc(path,d);diag={'reused_saved_candidate':True}
            else:
                if q['method']=='SS':y=sm.embed(d['x'],PAYLOAD,KEY,q['parameters']);diag={}
                else:y,diag=impl.pkf_embed(d['x'],KEY,**q['parameters'])
                b.write_nc(path,y,d);np.testing.assert_array_equal(y,b.read_nc(path,d))
            ARRAYS[pid,start]=y;sources.append(dict(file=str(path.relative_to(ROOT)),sha256=b.sha(path),host=[start,start+52]))
            delta=y-d['x'];manifest.append(dict(point=pid,host=[start,start+52],file=str(path.relative_to(ROOT)),sha256=b.sha(path),rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),roundtrip_exact=True,diagnostics=diag))
        pp.append(dict(**q,sources=sources,science_dir=str((OUT/'science'/pid).relative_to(ROOT)),detection_by_host=[]));print('saved',pid,flush=True)
    b.dump(OUT/'candidates.json',manifest)
    f=OUT/'detection';f.mkdir(exist_ok=True)
    if not (f/'positive.json').exists():b.dump(f/'positive.json',family(('positive',0)))
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not(f/f'{stage}_{i:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i,rows in zip(todo,pool.map(family,[(stage,i) for i in todo])):
                b.dump(f/f'{stage}_{i:02d}.json',rows);print(stage,i+1,flush=True)
    positive=p.read(f/'positive.json');nulls=[r for stage,count in [('calibration',20),('validation',60)] for i in range(count) for r in p.read(f/f'{stage}_{i:02d}.json')]
    thresholds={q['point_id']:float(np.nextafter(max(r['score'] for r in positive+nulls if r['point']==q['point_id'] and (r['stage']=='calibration' or(r['stage']=='positive' and r['label']=='Original'))),np.inf)) for q in POINTS}
    for r in positive+nulls:r['accepted']=bool(r['native_accept'] and r['score']>=thresholds[r['point']])
    summaries=[];ref=p.read(p.OUT/'Original_reference.json');weeks=np.array(ref['iso_weeks']);dates=[date.fromisoformat(v) for v in ref['dates']]
    for q in pp:
        pid=q['point_id'];pos=[r for r in positive if r['point']==pid and r['label']=='marked'];q['detection_by_host']=[r['accepted'] for r in pos]
        summaries.append(dict(point=pid,positive_blocks=sum(q['detection_by_host']),total_blocks=7,threshold=thresholds[pid],native_positive_blocks=sum(r['native_accept'] for r in pos),validation_false_families=sum(any(r['accepted'] for r in nulls if r['point']==pid and r['stage']=='validation' and r['key_index']==i) for i in range(60))))
        series={r['id']:np.array(ref['regions'][r['id']]['series']) for r in p.REGIONS}
        for start,d in DS.items():
            for r in p.REGIONS:
                sel,w=p.weights(d,r);series[r['id']][start:start+52]+=w@(ARRAYS[pid,start][sel]-d['x'][sel])
        p.sup.START,p.sup.STOP=p.START,p.STOP
        for r in p.REGIONS:
            rr=ref['regions'][r['id']];a=np.array(rr['anomaly']);ca=p.sup.anomalies(series[r['id']],weeks,{int(k):v for k,v in rr['climatology'].items()});ev=p.old.ev.episode_details(p.sup.episode_metrics(a,ca,dates,weeks),dates[p.START:p.STOP])
            regional=dict(original_anomaly=a[p.START:p.STOP],candidate_anomaly=ca[p.START:p.STOP],original_regional_series=np.array(rr['series'])[p.START:p.STOP],candidate_regional_series=series[r['id']][p.START:p.STOP])
            b.dump(ROOT/q['science_dir']/(r['id']+'.json'),dict(point_id=pid,method=q['method'],region=r['id'],regional=regional,event=ev))
    b.dump(OUT/'points.json',pp);b.dump(OUT/'detection.json',dict(status='COMPLETE',points=summaries,positive=positive,nulls=nulls,validation_families=60))
    c.OUT=OUT/'events';c.OUT.mkdir(exist_ok=True);c.REG=ROOT/'configs/rp1/rp1_weekly_detection_repair_events_v3.json';c.catalog=lambda:pp;c.run();print('COMPLETE',summaries,flush=True)
if __name__=='__main__':run()
