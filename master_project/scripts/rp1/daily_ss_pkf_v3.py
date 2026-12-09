"""SS and PKF daily adapters, fixed amplitude grid, all candidates retained."""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import daily_remaining_v2 as m
import expanded_methods_v5 as impl
from owb.methods import ScalarMethod
from owb.payload import result,evaluate
OUT=m.ROOT/'results/rp1_daily_ss_pkf_v3';REG=m.ROOT/'configs/rp1/rp1_daily_ss_pkf_v3.json'
def points():return [dict(id=f'ss_{a}',method='SS',strength=a) for a in [.1,.3,1.,3.]]+[dict(id=f'pkf_{a}',method='PKF-adapted',amplitude=a,width=.05) for a in [.001,.01,.1,.3,1.,3.]]
def configure():m.OUT=OUT;m.REG=REG;m.points=points

def generate():
    configure();OUT.mkdir(exist_ok=True);cfg,ex,dates,packed,x,c=m.load()
    if not REG.exists():m.dump(REG,dict(points=points(),regions=cfg['regions'],evaluation_dates=cfg['evaluation_dates'],reference_config=str(m.old.REG.relative_to(m.ROOT)),reference_sha256=m.sha(m.old.REG),script_sha256=m.sha(__file__),
        definition='SS unchanged balanced spread-spectrum with240coded bits; PKF genuine adjacent daily SST pairs, same fixed width .05, final unpaired day unchanged; annual hosts2013-2021.',
        interpretation='Amplitude grid is a mechanism experiment, not a scientific safety tolerance. All candidates enter MHW/DHW irrespective of detector result.',detection='One embedding key; correct-key Original plus20 calibration/60 independent validation key families across9annual hosts.',RP2=False))
    else:assert m.read(REG)['script_sha256']==m.sha(__file__)
    key=m.key_for('positive');years=dates.astype('datetime64[Y]').astype(int)+1970;rows=[]
    for yr in range(2013,2022):
        sel=years==yr;dd=dates[sel];xx=np.ascontiguousarray(x[sel].T);k=m.yearkey(key,yr);sm=ScalarMethod('SS').prepare(xx.size,k)
        for p in points():
            folder=OUT/'candidates'/p['id'];folder.mkdir(parents=True,exist_ok=True);rec=folder/f'{yr}.json';path=folder/f'{yr}.nc'
            if rec.exists():
                r=m.read(rec);assert m.sha(path)==r['sha256'];rows.append(r);continue
            if p['method']=='SS':y=sm.embed(xx,m.PAYLOAD,k,p);diag={}
            else:
                n=xx.shape[1]//2*2;y=xx.copy();y[:,:n],diag=impl.pkf_embed(xx[:,:n],k,p['amplitude'],p['width']);diag['unchanged_tail_days']=xx.shape[1]-n
            m.old.write_nc(path,y.T,dd,c);delta=y-xx;r=dict(point=p['id'],method=p['method'],year=yr,path=str(path.relative_to(m.ROOT)),sha256=m.sha(path),roundtrip_exact=True,rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),changed=int(np.count_nonzero(delta)),values=int(delta.size),diagnostics=diag,side={});m.dump(rec,r);rows.append(r)
        print('saved',yr,flush=True)
    m.dump(OUT/'candidates.json',rows);m.dump(OUT/'generation.json',dict(status='COMPLETE',points=len(points()),files=len(rows),config_sha256=m.sha(REG),script_sha256=m.sha(__file__)))

def family(arg):
    stage,i=arg;key=m.key_for(stage,i);rows=[]
    for yr in range(2013,2022):
        sel=YEARS==yr;k=m.yearkey(key,yr);x=X[:,sel];sm=ScalarMethod('SS').prepare(x.size,k);bits,aux=sm._maps;counts=np.bincount(bits,minlength=240)
        def ss_score(a):
            v=a.ravel();mean=np.bincount(bits,weights=v,minlength=240)/counts;v=v-mean[bits];num=np.bincount(bits,weights=v*aux,minlength=240);energy=np.bincount(bits,weights=v*v,minlength=240);scores=np.divide(num,np.sqrt(energy*counts),out=np.zeros(240),where=energy>0);r=result(scores);ee=evaluate(r,m.PAYLOAD)
            return dict(score=1-ee['coded_BER'],BER=ee['coded_BER'],accepted=bool(r['crc_pass'] and ee['payload_recovered'] and np.all(energy>0)))
        n=x.shape[1]//2*2;oo_ss=ss_score(x);oo_pkf=dict(impl.pkf_score(x[:,:n],k,.05),accepted=True)
        for p in points():
            a=CACHE[p['id']][:,sel];ss=p['method']=='SS';aa=ss_score(a) if ss else dict(impl.pkf_score(a[:,:n],k,.05),accepted=True);oo=oo_ss if ss else oo_pkf
            for label,r in [('Original',oo),('marked',aa)]:rows.append(dict(stage=stage,key_index=i,point=p['id'],year=yr,host=label,**r))
    return rows

def detect():
    global X,YEARS,CACHE
    configure();_,_,dates,_,x,_=m.load();X=x.T.copy();YEARS=dates.astype('datetime64[Y]').astype(int)+1970;CACHE={p['id']:m.candidate(p['id']).T.copy() for p in points()}
    f=OUT/'detection';f.mkdir(exist_ok=True)
    if not(f/'positive.json').exists():m.dump(f/'positive.json',family(('positive',0)))
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not(f/f'{stage}_{i:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i,rows in zip(todo,pool.map(family,[(stage,i) for i in todo])):m.dump(f/f'{stage}_{i:02d}.json',rows);print(stage,i+1,flush=True)
    pos=m.read(f/'positive.json');nulls=[r for stage,n in [('calibration',20),('validation',60)] for i in range(n) for r in m.read(f/f'{stage}_{i:02d}.json')];summary=[]
    for p in points():
        pid=p['id'];neg=[r['score'] for r in pos+nulls if r['point']==pid and (r['stage']=='calibration' or(r['stage']=='positive' and r['host']=='Original'))];threshold=float(np.nextafter(max(neg),np.inf))
        for r in pos+nulls:
            if r['point']==pid:r['calibrated_accept']=bool(r['accepted'] and r['score']>=threshold)
        pp=[r for r in pos if r['point']==pid and r['host']=='marked'];nn=[r for r in nulls if r['point']==pid and r['stage']=='validation']
        summary.append(dict(id=pid,positive_blocks=sum(r['calibrated_accept'] for r in pp),total_blocks=9,threshold=threshold,native_positive_blocks=sum(r['accepted'] for r in pp) if p['method']=='SS' else None,
           max_positive_BER=max(r['BER'] for r in pp) if p['method']=='SS' else None,Original_false_accepts=sum(r['calibrated_accept'] for r in pos if r['point']==pid and r['host']=='Original'),validation_false_families=sum(any(r['calibrated_accept'] for r in nn if r['key_index']==i) for i in range(60))))
    m.dump(f/'summary.json',dict(status='COMPLETE',points=summary,positive=pos,nulls=nulls,validation_families=60,scope='One embedding key; PKF presence score, no message BER.'));print('COMPLETE',summary,flush=True)

def science():
    configure();import science_daily_remaining_v2 as s
    s.OUT=OUT;s.REG=REG
    refs={n:m.sha(s.REF/n) for n in ['mhw_climatology.npz','original_mhw_arrays.npz','original_events.json','dhw_climatology.npz','original_dhw_arrays.npz']}
    if not(OUT/'mhw_comparison.json').exists():s.mhw_compare()
    if not(OUT/'dhw_comparison.json').exists():s.dhw_compare()
    assert all(m.sha(s.REF/n)==h for n,h in refs.items());m.dump(OUT/'science.json',dict(status='COMPLETE',points=len(points()),reference_hashes=refs,candidates_sha256=m.sha(OUT/'candidates.json'),script_sha256=m.sha(__file__)))

def verify():
    configure();import verify_daily_science_remaining_v2 as v
    v.OUT=OUT;v.s.OUT=OUT;v.s.REG=REG;v.run()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generate','detect','science','verify']);a=p.parse_args();globals()[a.stage]()
