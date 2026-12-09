"""Synthetic-only validation. Does not open any OISST file."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.hgw_adapter.core import (KEY,FILL,VMIN,VMAX,embed,extract,restore,
    verify,synthetic_host,group_ids,serialize,parameters,shift)
OUT=ROOT/'results/hgw_v1.18'


def corr(x,axis):
    a=np.take(x,range(x.shape[axis]-1),axis=axis).ravel()
    b=np.take(x,range(1,x.shape[axis]),axis=axis).ravel()
    valid=(a!=FILL)&(b!=FILL)
    if np.std(a[valid])==0 or np.std(b[valid])==0:return None
    return float(np.corrcoef(a[valid],b[valid])[0,1])


def stats(a,b):
    x=a[a!=FILL].astype(float)*.01; y=b[a!=FILL].astype(float)*.01; d=y-x
    bins=np.arange(VMIN,VMAX+2)
    h=np.histogram(a[a!=FILL],bins)[0]; h2=np.histogram(b[a!=FILL],bins)[0]
    return {'modified_fraction':float(np.mean(a[a!=FILL]!=b[a!=FILL])),
            'rmse_celsius':float(np.sqrt(np.mean(d*d))), 'max_delta_celsius':float(np.max(np.abs(d))),
            'mean_original_celsius':float(x.mean()),'mean_marked_celsius':float(y.mean()),
            'mean_change_celsius':float(y.mean()-x.mean()),
            'variance_original':float(x.var()),'variance_marked':float(y.var()),
            'variance_change_celsius2':float(y.var()-x.var()),
            'histogram_l1':float(np.abs(h-h2).sum()/len(x)),
            'lag1_correlations':{str(axis):{'original':corr(a,axis),'marked':corr(b,axis),
                'change':None if corr(a,axis) is None or corr(b,axis) is None else corr(b,axis)-corr(a,axis)} for axis in range(a.ndim)}}


def stress_host():
    # Each hash group gets identical magnitude counts independent of watermark bit.
    # H(1)=2,H(2)=10,H(3)=4, so p=2,left=0,cost_left=2<4.
    pk=np.arange(1024); gs=group_ids(pk,KEY,8); x=np.full(len(pk),1752,dtype=np.int64)
    pattern=np.array([-1,1]+[-2,2]*5+[-3,3]*2)
    for g in range(8):
        idx=np.flatnonzero(gs==g); x[idx]=1750+np.resize(pattern,len(idx))
        x[idx[-2:]]=[VMIN,VMAX] # fixes global predictor at 1750
    return x.reshape(8,8,16)


def branch_tests():
    rows=[]
    # p0 positive special, p1 forced right, left-zero collision,
    # right height-sum tie, left nonzero gap, range rejection.
    examples=[('p0',[0]*10+[-1,1]*2+[-3,3]),
              ('p1',[-1,1]*6+[-2,2]*2+[-4,4]),
              ('left_zero',[-1,1]+[-2,2]*5+[-3,3]*2),
              ('tie_right',[-1,1]+[-2,2]*5+[-3,3]),
              ('left_nonzero',[-3,3]+[-4,4]*5+[-5,5]*2)]
    for name,e in examples:
        x=np.array(e,dtype=np.int64)+1000; p=parameters(x,1000)
        for bit in (0,1):
            y=shift(x,1000,p,bit)
            side=[[int(i),int(np.sign(x[i]-1000))] for i in range(len(x)) if x[i]!=1000 and y[i]==1000]
            meta={'ng':1,'predictor':1000,'params':{'0':p},'collision_signs':side}
            z=restore(y,np.arange(len(x)),meta)
            assert np.array_equal(z,x),(name,bit)
            decoded=extract(y,np.arange(len(x)),meta)['bits'][0]
            assert decoded==bit,(name,bit,decoded)
            if name=='left_zero':
                assert p['direction']=='left' and p['gap']==0 and len(side)==2
                stripped=dict(meta,collision_signs=[])
                assert not np.array_equal(restore(y,np.arange(len(x)),stripped),x)
            if name in ('p0','p1','tie_right'): assert p['direction']=='right'
            if name=='left_nonzero': assert p['direction']=='left' and p['gap']==2
            rows.append({'case':name,'bit':bit,'params':p,'collision_count':len(side),'exact_restore':True})
    x=np.resize(np.array([VMIN,VMAX]),256); pk=np.arange(len(x))
    y,m,d=embed(x,pk,b'\x55',profile='B')
    assert not m['params'] and set(d['rejected_groups'].values())=={'range'}
    assert np.array_equal(y,x) and not verify(extract(y,pk,m),b'\x55')['accepted']
    rows.append({'case':'range_rejection','all_groups_rejected':True})
    try: embed(np.array([4001]),np.array([0]),b'a')
    except ValueError: rows.append({'case':'invalid_input','rejected':True})
    else: raise AssertionError('out of range not rejected')
    return rows


def evaluate(name,host,payload,profile):
    folder=OUT/f'{name}_{profile}'; folder.mkdir(parents=True,exist_ok=True)
    x=host.ravel(); pk=np.arange(len(x)); y,m,d=embed(x,pk,payload,profile=profile)
    metadata=serialize(m); (folder/'sidecar.json').write_bytes(metadata)
    np.savez(folder/'candidate.npz',values=y,pk=pk)
    # Separate decoder process: only candidate/PK, metadata and fixed key.
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'decode',str(folder)],check=True,timeout=30)
    decoded=json.loads((folder/'decoded.json').read_text()); z=np.load(folder/'restored.npy')
    positive=verify(decoded,payload); original=verify(extract(x,pk,m),payload)
    wrong=[verify(extract(y,pk,m,key=f'wrong-{i}'.encode()),payload)['accepted'] for i in range(32)]
    repeat,m2,d2=embed(x,pk,payload,profile=profile)
    assert np.array_equal(y,repeat) and metadata==serialize(m2) and d==d2
    assert np.array_equal(z,x),name
    assert np.array_equal(y[x==FILL],x[x==FILL])
    # PK-based sidecar must survive row permutation.
    order=np.random.default_rng(118).permutation(len(x))
    assert np.array_equal(restore(y[order],pk[order],m),x[order])
    assert extract(y[order],pk[order],m)==decoded
    collision_bytes=len(serialize(m['collision_signs'])) if m['collision_signs'] else 0
    removed=dict(m,collision_signs=[])
    without=restore(y,pk,removed)
    np.save(folder/'original.npy',x) # evaluator artifact, never passed to decoder
    return {'diagnostics':d,'positive':positive,'original':original,
            'wrong_key_rejections':sum(not w for w in wrong),'wrong_key_trials':len(wrong),
            'collision_rate_valid':d['actual_collision_count']/d['valid_count'],
            'potential_collision_rate_valid':d['potential_collision_count']/d['valid_count'],
            'sidecar_total_bytes':len(metadata),'collision_sidecar_bytes':collision_bytes,
            'exact_restoration':bool(np.array_equal(z,x)),
            'restored_valid_fraction':float(np.mean(z[x!=FILL]==x[x!=FILL])),
            'without_collision_map_mismatches':int(np.sum(without!=x)),
            'deterministic_rerun':True,'row_permutation':True,'fill_unchanged':True,
            'metrics':stats(host,y.reshape(host.shape))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks=branch_tests(); cases={}
    for seed in (118,119,120):
        host,_=synthetic_host(seed)
        for p in ('A','B'): cases[f'correlated_{seed}_{p}']=evaluate(f'correlated_{seed}',host,b'HGW1',p)
    for p in ('A','B'): cases[f'collision_stress_{p}']=evaluate('collision_stress',stress_host(),b'\x55',p)
    # A must reject collision-bearing groups; B must actually repair them.
    a,b=cases['collision_stress_A'],cases['collision_stress_B']
    assert a['diagnostics']['potential_collision_count']>0 and not a['positive']['accepted']
    assert b['diagnostics']['actual_collision_count']>0 and b['exact_restoration']
    assert b['without_collision_map_mismatches']>0
    r={'method':'HGW-OISST-adapted (restricted reversible)',
       'status':'restricted reversible only', 'scale_celsius':.01,
       'ownership_rule':'full-message exact match, erasure/tie => reject; no FPR calibration claim',
       'branch_tests':checks,'cases':cases,
       'environment':{'python':sys.version,'numpy':np.__version__},
       'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in [ROOT/'src/watermark/hgw_adapter/core.py',Path(__file__).resolve()]}}
    (OUT/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for name,v in cases.items():
        print(name,'accept',v['positive']['accepted'],'recover',v['positive']['correct_count'], '/',v['positive']['total_bits'],
              'restore',v['exact_restoration'],'collision',v['diagnostics']['actual_collision_count'],
              'wrong rejects',v['wrong_key_rejections'],'orig accept',v['original']['accepted'])

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='decode':
        folder=Path(sys.argv[2]); data=np.load(folder/'candidate.npz'); meta=json.loads((folder/'sidecar.json').read_text())
        (folder/'decoded.json').write_text(json.dumps(extract(data['values'],data['pk'],meta)))
        np.save(folder/'restored.npy',restore(data['values'],data['pk'],meta))
    else: main()
