"""Generate 15 daily regional candidates; float NetCDF roundtrip and held-out nulls."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,hmac,hashlib,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import netCDF4
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'SciWaterBench'),str(ROOT/'v2_srp_watermark/src')]
from owb.keys import manifest_key,derived_key
from owb.payload import frame,result,evaluate
from owb.methods import ScalarMethod,lattice_scores
from baselines_v07.methods import AK
from watermark.benchmark_contract.keys import read_hex_root
from expanded_methods_v4 import wgtd_embed,wgtd_membership
from expanded_methods_v5 import b2_embed,b2_score
import tabularmark_v3 as tm
from prepare_daily_mhw_dhw_v1 import OUT,REG,sha,dump
PAYLOAD=bytes.fromhex('4f49535354563231')

def load():
    cfg=json.loads(REG.read_text());ex=json.loads((OUT/'extraction.json').read_text())
    assert sha(REG)==ex['config_sha256']
    dates=np.load(OUT/'dates.npy');packed=np.load(OUT/'original_packed.npy');coords=dict(np.load(OUT/'coordinates.npz'))
    sel=(dates>=np.datetime64('2013-01-01'))&(dates<=np.datetime64('2021-12-31'))
    x=packed[sel].astype(float)*ex['scale_factor']
    return cfg,ex,dates[sel],np.ascontiguousarray(packed[sel]),x,coords

def write_nc(path,x,dates,c):
    with netCDF4.Dataset(path,'w') as d:
        d.createDimension('time',len(dates));d.createDimension('cell',x.shape[1])
        v=d.createVariable('sst','f8',('time','cell'),zlib=True,complevel=1);v.units='degree_Celsius';v[:]=x
        t=d.createVariable('time','i4',('time',));t.units='days since 1970-01-01';t.calendar='proleptic_gregorian';t[:]=dates.astype('datetime64[D]').astype(int)
        for n,dt in [('lat','f8'),('lon','f8'),('indices','i4'),('region_id','i1')]:d.createVariable(n,dt,('cell',))[:]=c[n]
        d.description='RP1 daily regional pilot; sparse native-grid cell selection, not a global raster; float64 lossless storage.'
    with netCDF4.Dataset(path) as d:
        assert np.array_equal(np.asarray(d['sst'][:]),x)
        assert np.array_equal(np.asarray(d['time'][:]),dates.astype('datetime64[D]').astype(int))
        assert all(np.array_equal(np.asarray(d[n][:]),c[n]) for n in ['lat','lon','indices','region_id'])

def akcfg(p,coords,start):
    return dict(gamma=p['gamma'],xi=p['xi'],lat_index=coords['indices']//1440,lon_index=coords['indices']%1440,time_start=start)

def generate():
    cfg,ex,dates,packed,x,c=load();root=read_hex_root(ROOT/'keys/watermark_v1.key');key=manifest_key(root,'embed_001')
    folder=OUT/'candidates';folder.mkdir(exist_ok=True)
    if (OUT/'candidates.json').exists():raise RuntimeError('Do not overwrite completed generation')
    years=dates.astype('datetime64[Y]').astype(int)+1970;rows=[]
    for year in range(2013,2022):
        sl=years==year;xx=np.ascontiguousarray(x[sl].T);pack=np.ascontiguousarray(packed[sl].T);dd=dates[sl]
        start=int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'))
        yearkey=derived_key(key,f'RP1-daily-v1/year/{year}')
        ak=AK();akstate=ak.prepare(pack,yearkey,akcfg(cfg['points'][0],c,start));qim=ScalarMethod('QIM').prepare(xx.size,yearkey)
        for p in cfg['points']:
            method=p['method'];extra={}
            if method=='AK':
                yp,extra=ak.embed_prepared(pack,akstate,akcfg(p,c,start));y=yp.astype(float)*ex['scale_factor']
            elif method=='QIM':y=qim.embed(xx,PAYLOAD,yearkey,p)
            elif method=='WGTD-float-adapted':y=wgtd_embed(xx.ravel(),key,p['m'],f'daily/{year}').reshape(xx.shape)
            elif method=='TabularMark':y=tm.embed(xx,p['p'],p['nw'],yearkey,f'daily/{year}',p['k'])
            else:y=b2_embed(xx,np.column_stack([c['lat'],c['lon']]),key,p['k'],p['g'],p['bounds'])
            path=folder/f"{p['id']}_{year}.nc"
            if path.exists():
                with netCDF4.Dataset(path) as nc:
                    assert np.array_equal(np.asarray(nc['sst'][:]),y.T),'Existing candidate differs'
                    assert np.array_equal(np.asarray(nc['time'][:]),dd.astype(int))
                    assert all(np.array_equal(np.asarray(nc[n][:]),c[n]) for n in ['lat','lon','indices','region_id'])
            else:write_nc(path,y.T,dd,c)
            delta=y-xx
            rows.append(dict(point=p['id'],year=year,path=str(path.relative_to(ROOT)),sha256=sha(path),roundtrip_exact=True,
                rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),changed=int(np.count_nonzero(delta)),values=int(delta.size),embedding_details=extra))
        print('generated all 15 parameters',year,flush=True)
    dump(OUT/'candidates.json',rows)
    dump(OUT/'generation.json',dict(status='COMPLETE',files=len(rows),roundtrip_all_exact=True,config_sha256=sha(REG),script_sha256=sha(__file__),key_id='embed_001',key_sha256=hashlib.sha256(key).hexdigest()))

def initialize_detection():
    global CFG,EX,DATES,PACK,X,COORDS,CACHE,YKEY,ROOTKEY,EMBED,YEARS
    CFG,EX,DATES,PACK,X,COORDS=load();YEARS=DATES.astype('datetime64[Y]').astype(int)+1970
    ROOTKEY=read_hex_root(ROOT/'keys/watermark_v1.key');EMBED=manifest_key(ROOTKEY,'embed_001');CACHE={}
    for row in json.loads((OUT/'candidates.json').read_text()):
        p=ROOT/row['path'];assert sha(p)==row['sha256']
        with netCDF4.Dataset(p) as d:CACHE[row['point'],row['year']]=np.ascontiguousarray(np.asarray(d['sst'][:]).T)

def ak_score(a,state,p):
    # Native apply's original_matches is the detector statistic; input is unchanged.
    _,s=AK().embed_prepared(np.ascontiguousarray(a,dtype=np.int16),state,p)
    n=s['selected'];m=s['original_matches']
    return dict(score=float((m-n/2)/np.sqrt(n/4)) if n else -1.,samples=n,matched=m)

def family(arg):
    stage,i=arg;k=EMBED if stage=='positive' else hmac.new(ROOTKEY,f'RP1-daily-v1/{stage}/{i:03d}'.encode(),hashlib.sha256).digest()
    rows=[];truth=frame(PAYLOAD)[1]
    for year in range(2013,2022):
        sl=YEARS==year;original=np.ascontiguousarray(X[sl].T);pack=np.ascontiguousarray(PACK[sl].T)
        yearkey=derived_key(k,f'RP1-daily-v1/year/{year}')
        start=int((DATES[sl][0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'))
        state=AK().prepare(pack,yearkey,akcfg(CFG['points'][0],COORDS,start))
        qim=ScalarMethod('QIM').prepare(original.size,yearkey);bits,aux=qim._maps;counts=np.bincount(bits,minlength=240)
        for p in CFG['points']:
            for host,a in [('Original',original),('marked',CACHE[p['id'],year])]:
                meth=p['method'];r={}
                if meth=='AK':
                    z=np.rint(a/EX['scale_factor']).astype(np.int16);r=ak_score(z,state,p)
                elif meth=='QIM':
                    scores=np.bincount(bits,weights=lattice_scores(a.ravel(),p['strength'],2*p['strength']*aux),minlength=240)/counts
                    decoded=result(scores);ev=evaluate(decoded,PAYLOAD)
                    r=dict(score=1-ev['coded_BER'],crc_pass=decoded['crc_pass'],payload_match=ev['payload_recovered'],coded_BER=ev['coded_BER'],payload_BER=ev['payload_BER'])
                elif meth=='WGTD-float-adapted':r=dict(score=float(wgtd_membership(a.ravel(),k,p['m']).mean()))
                elif meth=='TabularMark':
                    d=tm.detect(original,a,p['p'],p['nw'],yearkey,f'daily/{year}',p['k']);r=dict(score=d['z'],samples=d['key_cells'])
                else:r=b2_score(a,np.column_stack([COORDS['lat'],COORDS['lon']]),k,p['k'],p['g'],p['bounds'])
                rows.append(dict(stage=stage,key_index=i,year=year,point=p['id'],host=host,**r))
    return rows

def accepted(r,threshold):
    return bool(r['score']>=threshold and (not r['point'].startswith('qim') or (r['crc_pass'] and r['payload_match'])))

def detect():
    if (OUT/'detection.json').exists():raise RuntimeError('Do not overwrite completed detection')
    initialize_detection();out=OUT/'detection';out.mkdir(exist_ok=True)
    positive=family(('positive',0));dump(out/'positive.json',positive);print('positive detection complete',flush=True)
    thresholds={p['id']:(4. if p['method'] in ['AK','TabularMark'] else .9 if p['method']=='QIM' else .95) for p in CFG['points']}
    for r in positive:
        if r['host']=='Original':thresholds[r['point']]=max(thresholds[r['point']],float(np.nextafter(r['score'],np.inf)))
    allrows=[]
    # Fork workers share the read-only candidate arrays; each evaluates one entire key family.
    for stage,count in [('calibration',20),('validation',60)]:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,rows in enumerate(pool.map(family,[(stage,j) for j in range(count)])):
                if stage=='calibration':
                    for r in rows:thresholds[r['point']]=max(thresholds[r['point']],float(np.nextafter(r['score'],np.inf)))
                else:
                    for r in rows:r['accepted']=accepted(r,thresholds[r['point']])
                allrows.extend(rows);dump(out/f'{stage}_{i:02d}.json',rows)
                print(stage,i+1,'/',count,flush=True)
        if stage=='calibration':dump(out/'thresholds.json',thresholds)
    for r in positive:r['accepted']=accepted(r,thresholds[r['point']])
    dump(out/'positive.json',positive)
    complete_detection(CFG,positive,allrows,thresholds)

def complete_detection(CFG,positive,allrows,thresholds):
    summary=[]
    for p in CFG['points']:
        pid=p['id'];pos=[r for r in positive if r['point']==pid and r['host']=='marked']
        neg=[r for r in allrows if r['stage']=='validation' and r['point']==pid]
        summary.append(dict(**p,positive_blocks=sum(r['accepted'] for r in pos),total_blocks=9,threshold=thresholds[pid],
            evaluation_blocks_detected=sum(r['accepted'] for r in pos if 2014<=r['year']<=2020),evaluation_blocks=7,
            original_correct_key_accepts=sum(r['accepted'] for r in positive if r['point']==pid and r['host']=='Original'),
            wrong_key_false_families=sum(any(r['accepted'] for r in neg if r['key_index']==i) for i in range(60)),
            wrong_key_families=60,CRC_only_false_accepts=sum(r.get('crc_pass',False) for r in neg) if p['method']=='QIM' else None,
            max_positive_coded_BER=max((r['coded_BER'] for r in pos if 'coded_BER' in r),default=None),
            max_positive_payload_BER=max((r['payload_BER'] for r in pos if 'payload_BER' in r),default=None)))
    false=sum(any(r['accepted'] for r in allrows if r['stage']=='validation' and r['key_index']==i) for i in range(60))
    dump(OUT/'detection.json',dict(status='COMPLETE',points=summary,positive_blocks=sum(r['positive_blocks'] for r in summary),total_blocks=135,
        false_families=false,validation_families=60,one_sided_95_upper_if_zero=1-.05**(1/60) if false==0 else None,
        scope='One embedding key; held-out wrong-key families across all 15 parameters and 9 years, not multiple independent embedding keys or a universal FPR.',config_sha256=sha(REG),script_sha256=sha(__file__)))
    print('DETECTION COMPLETE',flush=True)
def summarize_saved_detection():
    if (OUT/'detection.json').exists():raise RuntimeError('Completed summary exists')
    cfg=json.loads(REG.read_text());folder=OUT/'detection'
    positive=json.loads((folder/'positive.json').read_text());thresholds=json.loads((folder/'thresholds.json').read_text())
    rows=[]
    for stage,count in [('calibration',20),('validation',60)]:
        for i in range(count):
            rr=json.loads((folder/f'{stage}_{i:02d}.json').read_text());assert len(rr)==270
            assert all(r['stage']==stage and r['key_index']==i for r in rr)
            rows.extend(rr)
    complete_detection(cfg,positive,rows,thresholds)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','detect','summarize']);a=parser.parse_args()
    {'generate':generate,'detect':detect,'summarize':summarize_saved_detection}[a.stage]()
