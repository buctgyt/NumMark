#!/usr/bin/env python3
"""First v5 batch: six fixed parameter configurations, roundtrip and null checks."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='4'
import csv,json,time,hashlib,hmac
from pathlib import Path
import numpy as np
import run_method_expansion_v4 as prior
import expanded_methods_v5 as impl

b=prior.b;m=prior.m;OUT=m.ROOT/'results/rp1_method_expansion_v5';REG=m.ROOT/'configs/rp1/rp1_method_expansion_v5.json'


def run():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'verification.json').exists(),'Completed experiment must remain unchanged'
    points=[dict(id=f'b2_{k}',method='B2Mark-numeric-presence-adapted',k=k,g=10,bounds=[-3.,45.]) for k in [100,1000,10000]]
    points += [dict(id=f'pkf_{a}',method='PKF-paired-SST-adapted',amplitude_C=a,width_C=.05) for a in [.001,.01,.1]]
    source=json.loads((m.ROOT/'results/rp1_research_expansion_v4/sources/source_files.json').read_text())
    hashes={r['path']:r['sha256'] for r in source if '/b2mark/' in r['path'] or '/pkf/' in r['path']}
    assert all(b.sha(m.ROOT/p)==s for p,s in hashes.items())
    config=dict(points=points,host_indices=[1253,1305],created_utc=m.stamp(),sources=hashes,
        scripts={str(Path(p).relative_to(m.ROOT)):b.sha(p) for p in [__file__,impl.__file__]},
        B2='Author numeric presence mechanism only, not buyer tracing/multi-bit. Public range [-3,45] C; lat/lon first-two-digit row selection. Domain RNG and replacement RNG derived from key; no shared global RNG. Metadata unchanged.',
        PKF='Actual successive SST weeks form 2D record. Fixed orthogonal projection/bin/sine formulas from author TKDD code. Numpy floating-mean single-frequency Lomb-Scargle PSD replaces astropy calculation; analytic white-noise FAP not used. Pair alignment still requires original coordinates/time.',
        calibration='20 disjoint wrong-key families, every Original and marked file; B2 threshold max(.95,nextafter(max_null)); PKF max(1e-12,nextafter(max_null)) separately per configuration',
        validation='60 further disjoint wrong-key families; conditional single host and embedding key; not global FPR',
        detection='presence only, no payload BER; strict score > max null via nextafter threshold and >= decision',
        parameter_meaning='exploration choices, not paper defaults or scientific tolerances',RP2=False,science=False,downstream=False)
    if REG.exists():
        existing=m.read(REG);assert existing['points']==points and existing['sources']==hashes
        b.dump(OUT/'execution_fix.json',dict(reason='Initial run stopped at negative-key generation: manifest_key rejects unregistered ids. Use explicit HMAC-SHA256(root,registered stage/index label), as in earlier v4 experiments.',
            original_config_sha256=b.sha(REG),current_script_sha256=b.sha(__file__),parameters_changed=False,candidate_files_reused_unchanged=True))
    else:b.dump(REG,config)
    d=m.old.load_data(1253,1305);b.START,b.STOP=1253,1305
    coords=np.column_stack([d['lat'][d['idx']//360],d['lon'][d['idx']%360]])
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001')
    score=lambda p,x,k:impl.b2_score(x,coords,k,p['k'],p['g'],p['bounds']) if p['id'].startswith('b2') else impl.pkf_score(x,k,p['width_C'])
    arrays={};rows=[]
    for p in points:
        folder=OUT/p['id'];folder.mkdir(exist_ok=True);extra={}
        if p['id'].startswith('b2'):y=impl.b2_embed(d['x'],coords,key,p['k'],p['g'],p['bounds'])
        else:y,extra=impl.pkf_embed(d['x'],key,p['amplitude_C'],p['width_C'])
        path=folder/'candidate.nc'
        if not path.exists():b.write_nc(path,y,d)
        saved=b.read_nc(path,d);assert np.array_equal(saved,y)
        delta=y-d['x'];arrays[p['id']]=saved
        row=dict(**p,file=str(path.relative_to(m.ROOT)),sha256=b.sha(path),rms_C=float(np.sqrt(np.mean(delta**2))),
            max_abs_C=float(abs(delta).max()),modified_fraction=float(np.mean(delta!=0)),roundtrip_exact=True,
            positive=score(p,saved,key),Original=score(p,d['x'],key),**extra)
        rows.append(row);print('saved',p['id'],row['rms_C'],flush=True)
    nulls=[];thresholds={p['id']:(.95 if p['id'].startswith('b2') else 1e-12) for p in points}
    for stage,count in [('calibration',20),('validation',60)]:
        for i in range(count):
            k=hmac.new(root,f'rp1_v5_{stage}_{i:03d}'.encode(),hashlib.sha256).digest();family=False
            for p in points:
                pid=p['id']
                for label,x in [('Original',d['x']),('marked',arrays[pid])]:
                    s=score(p,x,k)['score']
                    if stage=='calibration':thresholds[pid]=max(thresholds[pid],float(np.nextafter(s,np.inf)))
                    accepted=s>=thresholds[pid] if stage=='validation' else None
                    family=family or bool(accepted)
                    nulls.append(dict(stage=stage,key_index=i,point=pid,host=label,score=s,accepted=accepted))
            if (i+1)%10==0:print(stage,i+1,flush=True)
        if stage=='calibration':b.dump(OUT/'thresholds.json',thresholds)
    for row in rows:
        t=thresholds[row['id']];row['threshold']=t
        for label in ['positive','Original']:row[label]['accepted']=row[label]['score']>=t
        row['scientific_status']='未评价';row['downstream_status']='未评价'
    b.dump(OUT/'parameter_results.json',rows);b.dump(OUT/'null_scores.json',nulls)
    with (OUT/'parameter_results.csv').open('w') as f:
        rr=[dict(id=r['id'],method=r['method'],rms_C=r['rms_C'],max_abs_C=r['max_abs_C'],modified_fraction=r['modified_fraction'],positive=r['positive']['accepted'],original_accepted=r['Original']['accepted'],threshold=r['threshold']) for r in rows]
        w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
    false=sum(any(r['accepted'] for r in nulls if r['stage']=='validation' and r['key_index']==i) for i in range(60))
    b.dump(OUT/'verification.json',dict(status='COMPLETE',config_sha256=b.sha(REG),candidate_count=len(rows),positive=sum(r['positive']['accepted'] for r in rows),original_false_accepts=sum(r['Original']['accepted'] for r in rows),validation_false_families=false,validation_families=60,zero_count_one_sided_95_upper=1-.05**(1/60) if not false else None,
        source_hashes_unchanged=all(b.sha(m.ROOT/p)==s for p,s in hashes.items()),scope='one host/embedding key, no science or downstream result',RP2=False))
    print('COMPLETE',flush=True)


if __name__=='__main__':run()
