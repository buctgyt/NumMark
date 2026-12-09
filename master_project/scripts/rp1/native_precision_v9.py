"""Additive native-packed daily comparison. Historical candidates are read-only.

Every score uses a saved int16 host; uncertainty comparisons use integer ticks
when SST and err have the same source scale, preserving the strict inequality.
"""
import os
for _n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_n]='1'
import argparse, hashlib, hmac, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import netCDF4
import comparable_best_v8 as b
import run_daily_watermarks_v1 as w
import daily_remaining_v2 as m
import three_adapted_methods_v4 as ad
import expanded_methods_v5 as pkf
from owb.payload import result,evaluate

ROOT=b.ROOT; OUT=ROOT/'results/rp1_native_precision_v9'
REG=ROOT/'configs/rp1/rp1_native_precision_v9.json'

def setup():
    global DATES,X,C,Q,PACK,ERR,YEARS,ROOTKEY,KEY
    _,ex,DATES,PACK,X,C=w.load();Q=ex['scale_factor']
    YEARS=DATES.astype('datetime64[Y]').astype(int)+1970
    ROOTKEY=w.read_hex_root(ROOT/'keys/watermark_v1.key');KEY=w.manifest_key(ROOTKEY,'embed_001')
    ERR=np.load(OUT/'err_packed.npy') if (OUT/'err_packed.npy').exists() else None

def registry():
    OUT.mkdir(parents=True,exist_ok=True)
    if not REG.exists():
        pts=[]
        for r in b.rows(ROOT/'results/rp1_comparable_best_v8/extended_range/daily_all_configurations.csv'):
            pts.append(dict(parameters=json.loads(r['parameters']),branch=r['branch'],origin='existing_v8'))
        b.dump(REG,dict(id='rp1_native_precision_v9',points=pts,
            selection_dates=['2014-01-01','2020-12-31'],temporal_check_dates=['2021-01-01','2021-12-24'],
            embedding_dates=['2013-01-01','2021-12-31'],rounding='nearest integer ties-to-even, original int16 scale',
            limit2='strict |changed packed SST ticks| < packed err ticks, all embedding dates; missing uncertainty not accepted',
            selection='within method/information cohort: minimum max(MHW membership change rate,DHW daily level change rate), then saved RMS, then id',
            detection=dict(calibration_families=20,validation_families=60,conditional_upper95_target=.05,representative_new_families=300,representative_target=.01),
            limits=['one embedding key and registered message during exploratory comparison','2013-2021 previously used; temporal check not independent','weekly normalized variance not a Celsius uncertainty'],
            old_configurations_sha256=b.sha(ROOT/'results/rp1_comparable_best_v8/extended_range/daily_all_configurations.csv'),RP2=False))
    return b.read(REG)

def extract_one(arg):
    date,indices=arg;ss=str(date);p=ROOT/f'data/raw/oisst_v2_1_daily/{ss[:4]}/oisst-avhrr-v02r01.{ss.replace("-", "")}.nc'
    with netCDF4.Dataset(p) as ds:
        a=ds['err'];a.set_auto_maskandscale(False);e=np.asarray(a[:]).ravel()[indices].astype(np.int16)
        sv=ds['sst'];sv.set_auto_maskandscale(False);s=np.asarray(sv[:]).ravel()[indices].astype(np.int16)
        assert float(a.scale_factor)==float(sv.scale_factor)==Q and float(a.add_offset)==0
        assert a.long_name=='Estimated error standard deviation of analysed_sst'
        e[(e==a._FillValue)|(e<0)]=-999
        return e,s,dict(date=ss,path=str(p.relative_to(ROOT)),sha256=b.sha(p))

def uncertainty():
    registry();setup()
    if (OUT/'uncertainty.json').exists():return
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(extract_one,[(d,C['indices']) for d in DATES],chunksize=16))
    err=np.stack([r[0] for r in rows]);raw=np.stack([r[1] for r in rows]);np.testing.assert_array_equal(raw,PACK)
    np.save(OUT/'err_packed.npy',err);b.dump(OUT/'err_sources.json',[r[2] for r in rows])
    good=err>=0;positive=err>0;rr=[]
    for ri in range(4):
        a=err[:,C['region_id']==ri];ok=a>=0
        rr.append(dict(region_id=ri,values=int(a.size),missing=int((~ok).sum()),zero=int((a==0).sum()),
                       min_C=float(a[ok].min()*Q),median_C=float(np.median(a[ok])*Q),max_C=float(a[ok].max()*Q)))
    b.dump(OUT/'uncertainty.json',dict(status='COMPLETE',dates=[str(DATES[0]),str(DATES[-1])],days=len(DATES),cells=len(C['indices']),
        values=int(err.size),valid=int(good.sum()),positive=int(positive.sum()),zero=int((err==0).sum()),missing=int((~good).sum()),
        original_extraction_exact=True,scale_factor=Q,regions=rr,err_sha256=b.sha(OUT/'err_packed.npy'),source_manifest_sha256=b.sha(OUT/'err_sources.json')))
    print('uncertainty COMPLETE',rr,flush=True)

def write_packed(path,packed,dates):
    path.parent.mkdir(parents=True,exist_ok=True)
    with netCDF4.Dataset(path,'w') as ds:
        ds.createDimension('time',len(dates));ds.createDimension('cell',packed.shape[1])
        v=ds.createVariable('sst','i2',('time','cell'),fill_value=np.int16(-999),zlib=True,complevel=1)
        v.scale_factor=np.float32(Q);v.add_offset=np.float32(0);v.units='Celsius';v.valid_min=np.int16(-300);v.valid_max=np.int16(4500)
        v.set_auto_maskandscale(False);v[:]=packed
        t=ds.createVariable('time','i4',('time',));t.units='days since 1970-01-01';t.calendar='proleptic_gregorian';t[:]=dates.astype(int)
        for n,dt in [('lat','f8'),('lon','f8'),('indices','i4'),('region_id','i1')]:ds.createVariable(n,dt,('cell',))[:]=C[n]
        ds.description='RP1 v9 native .01C int16 encoding; regional native-grid cells, not global raster.'
    with netCDF4.Dataset(path) as ds:
        ds['sst'].set_auto_maskandscale(False);np.testing.assert_array_equal(ds['sst'][:],packed)
        np.testing.assert_array_equal(ds['time'][:],dates.astype(int))
        for n in C:np.testing.assert_array_equal(ds[n][:],C[n])

def read_packed(path):
    with netCDF4.Dataset(path) as ds:
        ds['sst'].set_auto_maskandscale(False);return np.asarray(ds['sst'][:]).astype(np.int16)

def save_candidate(p,year,y,side,aux,origin):
    pid=p['id'];sl=YEARS==year;path=OUT/'candidates'/pid/f'{year}.nc';rec=path.with_suffix('.json')
    if rec.exists():
        r=b.read(rec);assert b.sha(path)==r['sha256'];return r
    z=np.rint(y.T/Q).astype(np.int64);assert np.isfinite(y).all()
    invalid=int(((z< -300)|(z>4500)).sum())
    assert z.min()>-32768 and z.max()<32767,'integer overflow'
    write_packed(path,z.astype(np.int16),DATES[sl]);z=read_packed(path).astype(np.int64)
    delta=z-PACK[sl].astype(np.int64);e=ERR[sl];changed=delta!=0
    unknown=int((changed&(e<0)).sum());viol=int((changed&(e>=0)&(abs(delta)>=e)).sum())
    ratios=abs(delta[e>0])/e[e>0]
    ap=path.with_suffix('.aux.npz');np.savez_compressed(ap,**aux)
    rr=dict(point=pid,method=p['method'],year=year,path=str(path.relative_to(ROOT)),sha256=b.sha(path),side=side,
        aux_path=str(ap.relative_to(ROOT)),aux_sha256=b.sha(ap),parameters=p,origin=origin,values=int(z.size),changed=int(changed.sum()),
        rms_C=float(np.sqrt(np.mean(delta.astype(float)**2))*Q),max_abs_C=float(abs(delta).max()*Q),bias_C=float(delta.mean()*Q),
        err_unknown_modified=unknown,err_exceeded=viol,err_ratio_max=float(ratios.max()),invalid_range=invalid,
        limit2=not(unknown or viol),limit1=not invalid,packed_roundtrip_exact=True)
    b.dump(rec,rr);return rr

def pack():
    cfg=registry();setup();assert ERR is not None
    manifest=[];cache={}
    for year in range(2013,2022):
        sl=YEARS==year;op=OUT/'Original'/f'{year}.nc'
        if not op.exists():write_packed(op,PACK[sl],DATES[sl])
        np.testing.assert_array_equal(read_packed(op),PACK[sl])
    for item in cfg['points']:
        p=item['parameters'];branch=item['branch']
        if item['origin']!='existing_v8':continue
        if branch not in cache:cache[branch]=b.read(ROOT/'results'/branch/'candidates.json')
        rs=sorted([r for r in cache[branch] if r['point']==p['id']],key=lambda r:r['year']);assert len(rs)==9
        for r in rs:
            assert b.sha(ROOT/r['path'])==r['sha256']
            with netCDF4.Dataset(ROOT/r['path']) as ds:y=np.ascontiguousarray(np.asarray(ds['sst'][:]).T)
            aux=dict(np.load(ROOT/r['aux_path'])) if 'aux_path' in r else {}
            manifest.append(save_candidate(p,r['year'],y,r.get('side',{}),aux,dict(branch=branch,source_path=r['path'],source_sha256=r['sha256'])))
        print('packed',p['id'],'err violations',sum(r['err_exceeded'] for r in manifest if r['point']==p['id']),flush=True)
    refresh_manifest()

def refresh_manifest():
    rr=[b.read(p) for p in sorted((OUT/'candidates').glob('*/*.json'))];b.dump(OUT/'candidates.json',rr)
    summary=[]
    for pid in sorted({r['point'] for r in rr}):
        rs=[r for r in rr if r['point']==pid];n=sum(r['values'] for r in rs)
        summary.append(dict(point=pid,method=rs[0]['method'],hosts=len(rs),limit1=all(r['limit1'] for r in rs),limit2=all(r['limit2'] for r in rs),
            err_exceeded=sum(r['err_exceeded'] for r in rs),err_unknown_modified=sum(r['err_unknown_modified'] for r in rs),invalid_range=sum(r['invalid_range'] for r in rs),
            input_RMS_C=float(np.sqrt(sum(r['rms_C']**2*r['values'] for r in rs)/n)),max_abs_C=max(r['max_abs_C'] for r in rs),
            modified_fraction=sum(r['changed'] for r in rs)/n,err_ratio_max=max(r['err_ratio_max'] for r in rs)))
    b.savecsv(OUT/'packing_summary.csv',summary);return rr

def hostkey(key,p,year):
    method=p['method']
    if method in ['SCPW-OISST-adapted','GAHSW-OISST-adapted','Farfoura-PEE-OISST-adapted']:return ad.keyed(key,f'RP1-three-adapted-v4/daily/{year}')
    if method in ['AK','QIM','TabularMark','WGTD-float-adapted','B2Mark-numeric-presence-adapted']:return w.derived_key(key,f'RP1-daily-v1/year/{year}')
    return m.yearkey(key,year)

def bits_score(bits,claim):
    bits=np.asarray([-1 if v is None else v for v in bits]);claim=np.asarray(claim)
    return dict(score=float(np.mean(bits==claim)),native=bool(np.array_equal(bits,claim)),BER=float(np.mean(bits!=claim)))

def detect_one(a,x,p,r,key,year,stage,cache):
    k=hostkey(key,p,year);method=p['method'];sl=YEARS==year;dd=DATES[sl];side=r['side']
    if method=='AK':
        if 'ak' not in cache:
            start=int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'))
            cache['ak']=w.AK().prepare(np.ascontiguousarray(PACK[sl].T),k,w.akcfg(p,C,start))
        return dict(w.ak_score(np.rint(a/Q).astype(np.int16),cache['ak'],p),native=True)
    if method=='QIM':
        if 'qim' not in cache:cache['qim']=w.ScalarMethod('QIM').prepare(x.size,k)._maps
        bits,aux=cache['qim'];counts=np.bincount(bits,minlength=240)
        scores=np.bincount(bits,weights=w.lattice_scores(a.ravel(),p['strength'],2*p['strength']*aux),minlength=240)/counts
        dec=result(scores);ev=evaluate(dec,w.PAYLOAD)
        return dict(score=float(1-ev['coded_BER']),native=bool(dec['crc_pass'] and ev['payload_recovered']),BER=float(ev['coded_BER']),payload_BER=float(ev['payload_BER']))
    if method=='TabularMark':return dict(score=float(w.tm.detect(x,a,p['p'],p['nw'],k,f'daily/{year}',p['k'])['z']),native=True)
    if method=='WGTD-float-adapted':return dict(score=float(w.wgtd_membership(a.ravel(),key,p['m']).mean()),native=True)
    if method=='B2Mark-numeric-presence-adapted':return dict(w.b2_score(a,np.column_stack([C['lat'],C['lon']]),key,p['k'],p['g'],p['bounds']),native=True)
    if method=='HGW-OISST-adapted':
        if 'hg' not in cache:cache['hg']=m.hgw.group_ids(m.pk_for(C,dd),k,128)
        groups=cache['hg']%p['payload_bits'];pack=np.rint(a/Q).astype(np.int64).ravel();bits=[None]*p['payload_bits']
        for gs,par in side['params'].items():
            g=int(gs);h=abs(pack[groups==g]-side['predictor']);step=1 if par['direction']=='right' else -1
            n0,n1=int(np.sum(h==par['peak'])),int(np.sum(h==par['peak']+step));bits[g]=None if n0==n1 else int(n1>n0)
        return bits_score(bits,np.unpackbits(np.frombuffer((m.PAYLOAD*2)[:p['payload_bits']//8],np.uint8)))
    if method=='RCV-adapted':return bits_score(m.rcv_decode(a,C,dd,k,p)[0],m.CLAIM)
    if method=='Shehab-sparse-adapted':
        ids,pk=m.selection(a,C,dd,k,p['n_selected']);return bits_score(m.sh.detect(pk,a.ravel()[ids],k,side)['bits'],m.SH)
    if method=='ST-Mark':
        bits,counts=m.st_decode(a,C,p,side,None if stage=='positive' else k)
        claim=np.asarray(m.st.module('watermark_embedding_sst',.25).load_watermark(str(m.st.SRC/'watermark2.bin')),int) if p['payload_bits']==216 else m.SH
        rr=bits_score(bits,claim);rr['native'] &= bool(np.all(counts>0));return rr
    if method=='PKF-adapted':return dict(pkf.pkf_score(a[:,:a.shape[1]//2*2],k,p['width']),native=True)
    aux=dict(np.load(ROOT/r['aux_path']));dec=ad.detect(np.ascontiguousarray(a),k,side,aux)
    return bits_score(dec['bits'],ad.PAYLOAD[:p['payload_bits']])

def init_detection(ids=None):
    global META,PS,CACHE
    setup();rr=b.read(OUT/'candidates.json');META={(r['point'],r['year']):r for r in rr if ids is None or r['point'] in ids}
    PS={pid:r['parameters'] for (pid,yr),r in META.items()};CACHE={}
    for (pid,yr),r in META.items():CACHE[pid,yr]=np.ascontiguousarray(read_packed(ROOT/r['path']).T.astype(float)*Q)

def family(arg):
    stage,i=arg[:2];only=set(arg[2]) if len(arg)>2 else None
    key=KEY if stage=='positive' else hmac.new(ROOTKEY,f'RP1-native-precision-v9/{stage}/{i:04d}'.encode(),hashlib.sha256).digest();rows=[]
    for yr in range(2013,2022):
        x=np.ascontiguousarray(X[YEARS==yr].T);cache={}
        for pid,p in PS.items():
            if only is not None and pid not in only:continue
            r=META[pid,yr]
            for label,a in [('Original',x),('marked',CACHE[pid,yr])]:
                dec=detect_one(a,x,p,r,key,yr,stage,cache)
                rows.append(dict(stage=stage,key_index=i,point=pid,year=yr,host=label,**dec))
    return rows

def positive():
    init_detection();folder=OUT/'detection';folder.mkdir(exist_ok=True);rr=[]
    # Save each configuration separately so interrupted work can resume.
    for pid in sorted(PS):
        path=folder/'positive'/f'{pid}.json'
        if path.exists():rr.extend(b.read(path));continue
        p=PS[pid];rows=[]
        for yr in range(2013,2022):
            x=np.ascontiguousarray(X[YEARS==yr].T);cache={};r=META[pid,yr]
            for label,a in [('Original',x),('marked',CACHE[pid,yr])]:rows.append(dict(stage='positive',key_index=0,point=pid,year=yr,host=label,**detect_one(a,x,p,r,KEY,yr,'positive',cache)))
        b.dump(path,rows);rr.extend(rows);marked=[r for r in rows if r['host']=='marked']
        print('positive',pid,'native',sum(r['native'] for r in marked),'score range',min(r['score'] for r in marked),max(r['score'] for r in marked),flush=True)
    b.dump(folder/'positive.json',rr)

def detection(workers=4):
    positive();pos=b.read(OUT/'detection/positive.json');packing=b.rows(OUT/'packing_summary.csv')
    ids=[]
    for r in packing:
        pid=r['point'];rr=[s for s in pos if s['point']==pid];pp=[s for s in rr if s['host']=='marked'];nn=[s for s in rr if s['host']=='Original']
        if r['limit1']=='True' and r['limit2']=='True' and all(s['native'] for s in pp) and min(s['score'] for s in pp)>max(s['score'] for s in nn):ids.append(pid)
    init_detection(ids);folder=OUT/'detection';b.dump(folder/'screened_ids.json',ids);print('null check candidates',ids,flush=True)
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[]
        for i in range(count):
            path=folder/f'{stage}_{i:03d}.json';known={r['point'] for r in b.read(path)} if path.exists() else set()
            missing=set(ids)-known
            if missing:todo.append((i,sorted(missing)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for (i,missing),rows in zip(todo,pool.map(family,[(stage,i,missing) for i,missing in todo])):
                path=folder/f'{stage}_{i:03d}.json';old=b.read(path) if path.exists() else []
                b.dump(path,old+rows)
                if (i+1)%10==0:print(stage,i+1,flush=True)
        if stage=='calibration':
            null=[s for i in range(count) for s in b.read(folder/f'{stage}_{i:03d}.json')]
            floors={'AK':4.,'TabularMark':4.,'QIM':.9,'WGTD-float-adapted':.95,'B2Mark-numeric-presence-adapted':.95}
            thresholds={pid:max(floors.get(PS[pid]['method'],0.),float(np.nextafter(max(s['score'] for s in null+pos if s['point']==pid and (s['stage']=='calibration' or s['host']=='Original')),np.inf))) for pid in ids}
            b.dump(folder/'thresholds.json',thresholds)
    null=[s for i in range(60) for s in b.read(folder/f'validation_{i:03d}.json')];table=[]
    for r in packing:
        pid=r['point'];pp=[s for s in pos if s['point']==pid and s['host']=='marked'];p=b.read(OUT/'candidates'/pid/'2013.json')['parameters'];q=dict(r,**b.metadata(p['method'],p),parameters=json.dumps(p),eligible=False)
        if pid in ids:
            t=thresholds[pid];checks=[s for s in null if s['point']==pid];k=sum(any(s['native'] and s['score']>=t for s in checks if s['key_index']==i) for i in range(60));n=sum(s['native'] and s['score']>=t for s in pp)
            q.update(positive_hosts=n,null_families=60,false_families=k,false_upper95=b.cp_upper(k,60),threshold=t,eligible=n==9 and b.cp_upper(k,60)<=.05)
        else:q.update(positive_native_hosts=sum(s['native'] for s in pp),reason='packing/uncertainty constraint or correct-key Original separation/native decoding failed')
        if q['cohort']=='message_64_repeated_128':q['cohort']='message_64'
        if p['method']=='PKF-adapted':q.update(cohort='presence_without_Original',payload_bits=0,distinct_message_bits=0)
        table.append(q)
    b.savecsv(OUT/'detection_summary.csv',table);b.dump(folder/'summary.json',dict(status='COMPLETE',points=table,eligible=sum(r['eligible'] for r in table),scope='One embedding key;20 calibration and60 separate null families across9annual hosts; conditional <=5% upper95 per configuration'))
    print('DETECTION COMPLETE',[(r['point'],r['eligible']) for r in table],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['uncertainty','pack','positive','detection']);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    if args.stage=='detection':detection(args.workers)
    else:globals()[args.stage]()
