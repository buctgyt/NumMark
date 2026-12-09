"""Complete B2Mark's existing three parameter choices on all 364 weeks and five events."""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='2'
import json,hmac,hashlib
from pathlib import Path
from datetime import date
import numpy as np
import event_state_coverage_v2 as coverage
import expanded_methods_v5 as impl
p=coverage.prior;b=coverage.b;ROOT=coverage.ROOT
OUT=ROOT/'results/rp1_weekly_b2_completion_v3';REG=ROOT/'configs/rp1/rp1_weekly_b2_completion_v3.json'
POINTS=[dict(point_id=f'b2_{k}',method='B2Mark-numeric-presence-adapted',parameters=dict(k=k,g=10,bounds=[-3.,45.])) for k in [100,1000,10000]]

def run():
    OUT.mkdir(exist_ok=True);root=b.read_hex_root(ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001')
    pp=[];manifest=[];ref=p.read(p.OUT/'Original_reference.json');weeks=np.array(ref['iso_weeks']);dates=[date.fromisoformat(v) for v in ref['dates']]
    if not REG.exists():b.dump(REG,dict(points=POINTS,hosts=[[a,a+52] for a in range(p.START,p.STOP,52)],reference='Frozen v1 event definitions; all original weeks/regions, no task expansion',
        script_sha256=b.sha(__file__),implementation_sha256=b.sha(impl.__file__),first_block='Reuse existing v5 candidates after hash verification; no regenerated replacement',
        detector='Same B2 numeric presence detector, >=.95 minimum,20 calibration/60 validation key families over all seven Original/marked hosts',RP2=False))
    else:assert p.read(REG)['script_sha256']==b.sha(__file__)
    ds={a:p.old.load_data(a,a+52) for a in range(p.START,p.STOP,52)};d=ds[p.START]
    coords=np.column_stack([d['lat'][d['idx']//360],d['lon'][d['idx']%360]])
    arrays={};nulls=[];thresholds={q['point_id']:.95 for q in POINTS}
    for q in POINTS:
        pid=q['point_id'];pars=q['parameters'];sources=[];arrays[pid]=[]
        for start,d in ds.items():
            b.START,b.STOP=start,start+52
            if start==p.START:
                row=next(r for r in p.read(ROOT/'results/rp1_method_expansion_v5/parameter_results.json') if r['id']==pid);path=ROOT/row['file'];assert b.sha(path)==row['sha256'];y=b.read_nc(path,d)
            else:
                path=OUT/'candidates'/f'{pid}_{start}.nc';path.parent.mkdir(exist_ok=True)
                y=impl.b2_embed(d['x'],coords,key,**pars)
                if not path.exists():b.write_nc(path,y,d)
                np.testing.assert_array_equal(y,b.read_nc(path,d))
            sources.append(dict(file=str(path.relative_to(ROOT)),sha256=b.sha(path),host=[start,start+52]));arrays[pid].append(y)
            delta=y-d['x'];manifest.append(dict(point=pid,host=[start,start+52],file=str(path.relative_to(ROOT)),sha256=b.sha(path),rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),roundtrip_exact=True))
        pp.append(dict(**q,sources=sources,science_dir=str((OUT/'science'/pid).relative_to(ROOT)),detection_by_host=[]))
        print('saved',pid,flush=True)
    b.dump(OUT/'candidates.json',manifest)
    for stage,count in [('calibration',20),('validation',60)]:
        for i in range(count):
            k=hmac.new(root,f'RP1-weekly-B2-v3/{stage}/{i:03d}'.encode(),hashlib.sha256).digest()
            for q in POINTS:
                pid=q['point_id']
                for j,(start,d) in enumerate(ds.items()):
                    for label,a in [('Original',d['x']),('marked',arrays[pid][j])]:
                        score=impl.b2_score(a,coords,k,**q['parameters'])['score']
                        if stage=='calibration':thresholds[pid]=max(thresholds[pid],float(np.nextafter(score,np.inf)))
                        nulls.append(dict(stage=stage,key_index=i,point=pid,host=start,label=label,score=score,accepted=score>=thresholds[pid] if stage=='validation' else None))
            if (i+1)%10==0:print(stage,i+1,flush=True)
        if stage=='calibration':b.dump(OUT/'thresholds.json',thresholds)
    positives=[]
    for q in pp:
        pid=q['point_id'];series={r['id']:np.array(ref['regions'][r['id']]['series']) for r in p.REGIONS}
        for j,(start,d) in enumerate(ds.items()):
            y=arrays[pid][j];s=impl.b2_score(y,coords,key,**q['parameters']);o=impl.b2_score(d['x'],coords,key,**q['parameters']);ok=s['score']>=thresholds[pid]
            q['detection_by_host'].append(ok);positives.append(dict(point=pid,host=start,positive=s,original=o,threshold=thresholds[pid],accepted=ok,original_accepted=o['score']>=thresholds[pid]))
            for r in p.REGIONS:
                sel,w=p.weights(d,r);series[r['id']][start:start+52]+=w@(y[sel]-d['x'][sel])
        p.sup.START,p.sup.STOP=p.START,p.STOP
        for r in p.REGIONS:
            rr=ref['regions'][r['id']];a=np.array(rr['anomaly']);ca=p.sup.anomalies(series[r['id']],weeks,{int(k):v for k,v in rr['climatology'].items()});ev=p.old.ev.episode_details(p.sup.episode_metrics(a,ca,dates,weeks),dates[p.START:p.STOP])
            regional=dict(original_anomaly=a[p.START:p.STOP],candidate_anomaly=ca[p.START:p.STOP],original_regional_series=np.array(rr['series'])[p.START:p.STOP],candidate_regional_series=series[r['id']][p.START:p.STOP])
            b.dump(ROOT/q['science_dir']/(r['id']+'.json'),dict(point_id=pid,method=q['method'],region=r['id'],regional=regional,event=ev))
    b.dump(OUT/'points.json',pp);b.dump(OUT/'positive_detection.json',positives);b.dump(OUT/'null_scores.json',nulls)
    false=sum(any(r['accepted'] for r in nulls if r['stage']=='validation' and r['key_index']==i) for i in range(60))
    b.dump(OUT/'detection.json',dict(status='COMPLETE',positive_files=sum(r['accepted'] for r in positives),files=21,Original_false_accepts=sum(r['original_accepted'] for r in positives),validation_false_families=false,validation_families=60,scope='one embedding key, seven hosts; no unconditional FPR'))
    # Reuse the exact v2 event scorer; only input catalog and new output paths change.
    coverage.OUT=OUT/'events';coverage.OUT.mkdir(exist_ok=True);coverage.REG=ROOT/'configs/rp1/rp1_weekly_b2_events_v3.json';coverage.catalog=lambda:pp
    coverage.run();print('B2 WEEKLY COMPLETE',flush=True)

if __name__=='__main__':run()
