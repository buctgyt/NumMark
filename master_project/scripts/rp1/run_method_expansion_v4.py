#!/usr/bin/env python3
"""Additive 52-week pilot: RCV, WGTD and Shehab adaptations, no RP2."""
import argparse
import csv
import hashlib
import hmac
from pathlib import Path
import expand_regions_events_v3 as m
import expanded_methods_v4 as e
from shehab_v083 import method as sh
import numpy as np
from scipy.stats import beta

b=m.b
OUT=m.ROOT/'results/rp1_method_expansion_v4'
REG=m.ROOT/'configs/rp1/rp1_method_expansion_registry_v4.json'
START,STOP=1253,1305
CLAIM=np.unpackbits(np.frombuffer(b.PAYLOAD,dtype=np.uint8))
SH_CLAIM=np.array([int(c) for c in '1011001010010110'])
PROFILE_PATH=m.ROOT/'SciWaterBench/results/shehab_v0.8.1/preregistration.json'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if REG.exists():
        assert b.sha(REG)==(OUT/'registry.sha256').read_text().strip()
        return
    pts=[dict(point_id=f'rcv{i+1:02d}',method='RCV-adapted',n_pairs=n,group_weeks=g)
         for i,(n,g) in enumerate([(512,13),(512,26),(512,52),(128,26)])]
    pts += [dict(point_id=f'wgtd{i+1:02d}',method='WGTD-float-adapted',m=n)
            for i,n in enumerate([10,50,100,500])]
    pts += [dict(point_id=f'shehab{i+1:02d}',method='Shehab-sparse-adapted',bound_C=v,n_selected=8192)
            for i,v in enumerate([.1,.3,1.,3.])]
    sources=[Path(__file__),Path(e.__file__),Path(sh.__file__),PROFILE_PATH,
             Path(m.__file__),Path(m.old.__file__),Path(b.__file__)]
    b.dump(REG,dict(created_at_utc=m.stamp(),host=[START,STOP],points=pts,
        objective='Method applicability, normal float64 save/read, detection and actual perturbation; not a final science or downstream judgment',
        source_sha256={str(p.relative_to(m.ROOT)):b.sha(p) for p in sources},
        storage='float64 NetCDF; no decimal rounding attack',RP2=False,
        key_schedule='existing embed_001/wrong_001; negatives HMAC-SHA256(root, rp1_v4_PHASE_INDEX), disjoint calibration/validation',
        calibration={'keys':20,'method':'WGTD only','rule':'max(0.95, nextafter(max Original/wrong green fractions across all WGTD points, +inf))'},
        validation={'keys':60,'family':'any false acceptance across all 12 points, Original and marked host',
                    'scope':'conditional on one marked host and embedding key; not general FPR or independent embedding-key replication'},
        RCV={'paper':'https://justc.ustc.edu.cn/article/pdf/preview/JUSTC-2023-0091.pdf',
             'changes':'real neighboring SST series as unchanged reference; keyed disjoint pairs; 13/26/52 weekly samples per group; spatial ID added to time-based bit assignment',
             'message_hex':b.PAYLOAD.hex(),'decision':'complete exact 64-bit recovery, ties/no votes are errors',
             'attempt_cap':64,'failure_rule':'retain original group, log embedding failure; no resampling of cells or keys',
             'verification_statistic':'keyed hash of sum(floor(physical SST in Celsius))',
             'detection':'blind after coordinate/time alignment; reference series not needed by detector'},
        WGTD={'changes':'physical fractional SST in [0,1); nearest green interval, uniform interior; no preprocessing jitter; empirically calibrated presence score',
              'decision':'green fraction >= frozen threshold; presence detection, no payload BER'},
        Shehab={'changes':'keyed 8192-cell subset of the full host, absolute per-cell bounds 0.1/0.3/1/3 C; same existing profile A solver and 128 partitions',
                'selection':'keyed sampling without replacement, fixed for all four strengths; other cells untouched',
                'decision':'exact 16-bit message with erasures counted as errors',
                'detection':'semi-blind: frozen embedding-time T_star sidecar required, Original not required',
                'bounds':'exploratory parameters, NOT scientific safety tolerances; no physical clipping or hidden budget gate'},
        prior_summary_sha256={str(p.relative_to(m.ROOT)):b.sha(p) for p in [
            m.OUT/'final_manifest.json',m.OUT/'scientific_summary.json',
            m.ROOT/'results/rp1_baseline_expansion_v3/final_manifest.json']}))
    (OUT/'registry.sha256').write_text(b.sha(REG)+'\n')


def selection(d,key,n):
    ids=np.sort(e.rng(key,'Shehab/v4/subset').choice(d['x'].size,n,replace=False))
    row,t=np.unravel_index(ids,d['x'].shape)
    pk=np.column_stack([t+START,d['idx'][row]//360,d['idx'][row]%360])
    return ids,pk


def green_hist(x,n):
    f=x-np.floor(x);bins=np.clip(np.floor(f*(2*n)).astype(int),0,2*n-1)
    return np.bincount(bins.ravel(),minlength=2*n)


def score_hist(hist,key,n,threshold):
    score=float(hist[2*np.arange(n)+e.green_bits(key,n)].sum()/hist.sum())
    return dict(score=score,threshold=threshold,accepted=score>=threshold)


def detect(p,x,d,key,side,threshold):
    if p['method']=='RCV-adapted':
        bits,votes=e.rcv_detect(x,d['idx'],d['times'],key,len(CLAIM),p['n_pairs'],p['group_weeks'])
        return dict(accepted=bool(np.array_equal(bits,CLAIM)),BER=float(np.mean(bits!=CLAIM)),
                    erasures=int(np.sum(bits<0)),bits=bits.tolist(),min_votes=int(votes.sum(axis=1).min()))
    if p['method']=='Shehab-sparse-adapted':
        ids,pk=selection(d,key,p['n_selected']);r=sh.detect(pk,x.ravel()[ids],key,side)
        v=sh.verify(r,SH_CLAIM)
        return dict(accepted=v['accept'],BER=v['BER_with_erasure_as_error'],erasures=v['erasures'],bits=r['bits'])
    return score_hist(green_hist(x,p['m']),key,p['m'],threshold)


def run():
    prepare();reg=m.read(REG)
    assert all(b.sha(m.ROOT/p)==s for p,s in reg['source_sha256'].items())
    if (OUT/'verification.json').exists():raise RuntimeError('completed pilot is immutable; use a new version')
    d=m.old.load_data(START,STOP);b.START,b.STOP=START,STOP
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001')
    wrong=b.manifest_key(root,'wrong_001');profile=m.read(PROFILE_PATH)['benchmark_fixed']['profiles']['A']
    candidates={};sides={};histograms={};rows=[];threshold=.95
    for p in reg['points']:
        pid=p['point_id'];folder=OUT/pid;folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():raise RuntimeError('partial pilot exists; inspect before resuming')
        side={};log={}
        if p['method']=='RCV-adapted':
            y,logs=e.rcv_embed(d['x'],d['idx'],d['times'],key,CLAIM,p['n_pairs'],p['group_weeks'],pid)
            log=dict(groups=logs,failed_groups=sum(not a['success'] for a in logs),total_groups=len(logs),
                     max_mean_error=max(a['mean_error'] for a in logs),max_variance_error=max(a['variance_error'] for a in logs),
                     max_covariance_error=max(a['covariance_error'] for a in logs))
        elif p['method']=='WGTD-float-adapted':
            y=e.wgtd_embed(d['x'],key,p['m'],pid)
        else:
            ids,pk=selection(d,key,p['n_selected'])
            z,side,log=sh.embed(pk,d['x'].ravel()[ids],SH_CLAIM,key,-p['bound_C'],p['bound_C'],profile)
            y=d['x'].copy();y.ravel()[ids]=z
        path=folder/'candidate.nc';b.write_nc(path,y,d);saved=b.read_nc(path,d)
        assert np.array_equal(y,saved)
        diff=saved-d['x'];changed=diff!=0
        row=dict(**p,file=str(path.relative_to(m.ROOT)),sha256=b.sha(path),roundtrip_exact=True,
            rms_C=float(np.sqrt(np.mean(diff**2))),mae_C=float(np.mean(abs(diff))),max_abs_C=float(abs(diff).max()),
            changed_cells=int(changed.sum()),total_cells=int(diff.size),changed_fraction=float(changed.mean()),
            modified_cell_rms_C=float(np.sqrt(np.mean(diff[changed]**2))) if changed.any() else 0.,
            sst_min_C=float(saved.min()),sst_max_C=float(saved.max()),
            positive=detect(p,saved,d,key,side,threshold),original=detect(p,d['x'],d,key,side,threshold),
            wrong=detect(p,saved,d,wrong,side,threshold),science='未评价',downstream='未评价')
        b.dump(folder/'sidecar.json',side);b.dump(folder/'embedding_log.json',log);b.dump(folder/'result.json',row)
        candidates[pid]=saved;sides[pid]=side;rows.append(row)
        if p['method']=='WGTD-float-adapted':
            histograms[pid]={label:green_hist(x,p['m']) for label,x in [('Original',d['x']),('wrong_key',saved)]}
        print(pid,'RMS',row['rms_C'],'max',row['max_abs_C'],'positive',row['positive'],'complete',flush=True)
    validation=[]
    for phase,n in [('calibration',20),('validation',60)]:
        phase_rows=[]
        for i in range(n):
            kk=hmac.new(root,f'rp1_v4_{phase}_{i:03d}'.encode(),hashlib.sha256).digest();checks=[]
            for p in reg['points']:
                pid=p['point_id']
                if phase=='calibration' and p['method']!='WGTD-float-adapted':continue
                for label,x in [('Original',d['x']),('wrong_key',candidates[pid])]:
                    result=(score_hist(histograms[pid][label],kk,p['m'],threshold) if p['method']=='WGTD-float-adapted'
                            else detect(p,x,d,kk,sides[pid],threshold))
                    checks.append(dict(point_id=pid,kind=label,**result))
            phase_rows.append(dict(draw=i,any_false_accept=any(a['accepted'] for a in checks),checks=checks))
        if phase=='calibration':
            threshold=max(.95,float(np.nextafter(max(c['score'] for r in phase_rows for c in r['checks']),np.inf)))
            b.dump(OUT/'threshold.json',dict(WGTD_green_fraction=threshold,calibration_keys=n))
            for row in rows:
                if row['method']=='WGTD-float-adapted':
                    for kind in ['positive','original','wrong']:
                        a=row[kind];a['threshold']=threshold;a['accepted']=a['score']>=threshold
                    b.dump(OUT/row['point_id']/'result.json',row)
        else:validation=phase_rows
        b.dump(OUT/(phase+'.json'),phase_rows)
        print(phase,'complete',n,'keys, WGTD threshold',threshold,flush=True)
    k=sum(r['any_false_accept'] for r in validation);upper=float(beta.ppf(.95,k+1,60-k)) if k<60 else 1.
    table=[]
    for row in rows:
        p=row['point_id'];f=sum(any(c['accepted'] for c in r['checks'] if c['point_id']==p) for r in validation)
        table.append(dict(point_id=p,method=row['method'],positive=row['positive']['accepted'],
                          BER=row['positive'].get('BER','NA_presence_test'),
                          Original_accepted=row['original']['accepted'],wrong_accepted=row['wrong']['accepted'],
                          negative_key_families_accepted=f,negative_key_families=60,
                          rms_C=row['rms_C'],max_abs_C=row['max_abs_C'],changed_fraction=row['changed_fraction'],
                          modified_cell_rms_C=row['modified_cell_rms_C'],science='未评价',downstream='未评价'))
    with (OUT/'parameter_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    assert all(b.sha(m.ROOT/p)==s for p,s in reg['prior_summary_sha256'].items())
    b.dump(OUT/'summary.json',dict(table=table,rows=rows,registry_sha256=b.sha(REG)))
    b.dump(OUT/'verification.json',dict(status='completed',points=len(rows),roundtrip_exact=all(r['roundtrip_exact'] for r in rows),
        positive_points=sum(r['positive']['accepted'] for r in rows),negative_families_accepted=k,validation_keys=60,
        conditional_family_FPR_upper95=upper,prior_summaries_unchanged=True,science_and_downstream_run=False,
        scope='single 52-week host and embedding key; not final acceptance, no robustness experiment'))
    b.dump(OUT/'manifest.json',{str(p.relative_to(OUT)):b.sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
    print('COMPLETE',m.read(OUT/'verification.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);a=ap.parse_args()
    prepare() if a.stage=='prepare' else run()
