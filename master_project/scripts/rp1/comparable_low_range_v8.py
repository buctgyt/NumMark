"""Transfer already-tested weekly low-strength ranges into the daily comparison.

An additive exploratory extension, not a claim of untouched 2021 confirmation.
Same native methods, key schedule, message, coordinates, references and float64.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
from concurrent.futures import ProcessPoolExecutor
import hashlib,hmac,argparse
import numpy as np
import netCDF4
import comparable_best_v8 as b
import run_daily_watermarks_v1 as w
from owb.payload import result,evaluate
ROOT=b.ROOT;OUT=ROOT/'results/rp1_comparable_low_range_v8';REG=ROOT/'configs/rp1/rp1_comparable_low_range_v8.json'
POINTS=[dict(id=f'ak_gamma{g}',method='AK',gamma=g,xi=1) for g in [101,1001,10001]]+[dict(id=f'qim_{q}',method='QIM',strength=q) for q in [.0001,.0003]]+[dict(id=f'tabular_{p}',method='TabularMark',p=p,nw=300,k=500) for p in [.0001,.001,.01]]

def init():
    global DATES,X,C,YEARS,EX,KEY,ROOTKEY,CACHE
    _,EX,DATES,_,X,C=w.load();YEARS=DATES.astype('datetime64[Y]').astype(int)+1970
    ROOTKEY=w.read_hex_root(ROOT/'keys/watermark_v1.key');KEY=w.manifest_key(ROOTKEY,'embed_001');CACHE={}
    if (OUT/'candidates.json').exists():
        for r in b.read(OUT/'candidates.json'):
            assert b.sha(ROOT/r['path'])==r['sha256']
            with netCDF4.Dataset(ROOT/r['path']) as ds:CACHE[r['point'],r['year']]=np.ascontiguousarray(np.asarray(ds['sst'][:]).T)

def generate():
    OUT.mkdir(exist_ok=True);init()
    if not REG.exists():
        b.dump(REG,dict(points=POINTS,reason='Daily original grid omitted low strengths/densities already evaluated in weekly; transfer ranges before calling any method best.',
            source_weekly_registry='configs/rp1/rp1_event_state_coverage_v2.json',source_weekly_sha256=b.sha(ROOT/'configs/rp1/rp1_event_state_coverage_v2.json'),
            no_new_method=True,key_schedule='identical to rp1_daily_mhw_dhw_v1',payload_hex=w.PAYLOAD.hex(),
            negatives='20 new calibration families then60 disjoint validation families across9annual Original/marked files; threshold never tuned on science or validation',
            selection='same retrospective minimax label-rate rule; later-year results are temporal checks, not a fully independent preregistered confirmation',
            dates=['2013-01-01','2021-12-31'],scientific_selection_dates=['2014-01-01','2020-12-31'],normal_float64_save=True,RP2=False))
    assert b.read(REG)['points']==POINTS
    if (OUT/'candidates.json').exists():return
    manifest=[]
    for year in range(2013,2022):
        sel=YEARS==year;dd=DATES[sel];x=np.ascontiguousarray(X[sel].T);pack=np.rint(x/EX['scale_factor']).astype(np.int16);yk=w.derived_key(KEY,f'RP1-daily-v1/year/{year}')
        start=int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'));ak=w.AK();state=ak.prepare(pack,yk,w.akcfg(POINTS[0],C,start));qm=w.ScalarMethod('QIM').prepare(x.size,yk)
        for p in POINTS:
            if p['method']=='AK':yp,diag=ak.embed_prepared(pack,state,w.akcfg(p,C,start));y=yp.astype(float)*EX['scale_factor']
            elif p['method']=='QIM':y=qm.embed(x,w.PAYLOAD,yk,p)
            else:y=w.tm.embed(x,p['p'],p['nw'],yk,f'daily/{year}',p['k'])
            path=OUT/'candidates'/f"{p['id']}_{year}.nc";path.parent.mkdir(exist_ok=True)
            if path.exists():
                with netCDF4.Dataset(path) as ds:np.testing.assert_array_equal(np.asarray(ds['sst'][:]),y.T)
            else:w.write_nc(path,y.T,dd,C)
            delta=y-x;manifest.append(dict(point=p['id'],method=p['method'],year=year,path=str(path.relative_to(ROOT)),sha256=b.sha(path),roundtrip_exact=True,rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),values=int(x.size),changed=int(np.count_nonzero(delta))))
        print('low-range saved',year,flush=True)
    b.dump(OUT/'candidates.json',manifest)

def family(arg):
    stage,i=arg;key=KEY if stage=='positive' else hmac.new(ROOTKEY,f'RP1-comparable-low-range-v8/{stage}/{i:03d}'.encode(),hashlib.sha256).digest();rr=[]
    for year in range(2013,2022):
        sel=YEARS==year;dd=DATES[sel];x=np.ascontiguousarray(X[sel].T);pack=np.rint(x/EX['scale_factor']).astype(np.int16);yk=w.derived_key(key,f'RP1-daily-v1/year/{year}')
        start=int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'));state=w.AK().prepare(pack,yk,w.akcfg(POINTS[0],C,start));qm=w.ScalarMethod('QIM').prepare(x.size,yk);bits,aux=qm._maps;counts=np.bincount(bits,minlength=240)
        for p in POINTS:
            for host,a in [('Original',x),('marked',CACHE[p['id'],year])]:
                if p['method']=='AK':v=w.ak_score(np.rint(a/EX['scale_factor']).astype(np.int16),state,p);native=True
                elif p['method']=='QIM':
                    scores=np.bincount(bits,weights=w.lattice_scores(a.ravel(),p['strength'],2*p['strength']*aux),minlength=240)/counts;dec=result(scores);ev=evaluate(dec,w.PAYLOAD)
                    v=dict(score=float(1-ev['coded_BER']),coded_BER=float(ev['coded_BER']),payload_BER=float(ev['payload_BER']),crc_pass=bool(dec['crc_pass']),payload_match=bool(ev['payload_recovered']));native=bool(dec['crc_pass'] and ev['payload_recovered'])
                else:v=w.tm.detect(x,a,p['p'],p['nw'],yk,f'daily/{year}',p['k']);v=dict(score=float(v['z']));native=True
                rr.append(dict(stage=stage,key_index=i,year=year,point=p['id'],host=host,native=native,**v))
    return rr

def detection():
    init();folder=OUT/'detection';folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():return
    if not (folder/'positive.json').exists():b.dump(folder/'positive.json',family(('positive',0)))
    pos=b.read(folder/'positive.json');threshold={p['id']:(.9 if p['method']=='QIM' else 4.) for p in POINTS}
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not (folder/f'{stage}_{i:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,rr in zip(todo,pool.map(family,[(stage,i) for i in todo])):
                b.dump(folder/f'{stage}_{i:02d}.json',rr)
                if (i+1)%10==0:print('low-range',stage,i+1,flush=True)
        if stage=='calibration':
            for r in [r for r in pos if r['host']=='Original']+[r for i in range(count) for r in b.read(folder/f'{stage}_{i:02d}.json')]:threshold[r['point']]=max(threshold[r['point']],float(np.nextafter(r['score'],np.inf)))
            b.dump(folder/'thresholds.json',threshold)
    nulls=[r for i in range(60) for r in b.read(folder/f'validation_{i:02d}.json')]
    for r in pos+nulls:r['accepted']=bool(r['native'] and r['score']>=threshold[r['point']])
    summary=[]
    for p in POINTS:
        pid=p['id'];pp=[r for r in pos if r['point']==pid and r['host']=='marked'];nn=[r for r in nulls if r['point']==pid]
        summary.append(dict(id=pid,method=p['method'],positive_blocks=sum(r['accepted'] for r in pp),total_blocks=9,Original_false_accepts=sum(r['accepted'] for r in pos if r['point']==pid and r['host']=='Original'),validation_false_families=sum(any(r['accepted'] for r in nn if r['key_index']==i) for i in range(60)),threshold=threshold[pid]))
    b.dump(folder/'summary.json',dict(status='COMPLETE',points=summary,positive=pos,nulls=nulls,validation_families=60));print('low-range detection COMPLETE',summary,flush=True)

def science():
    init();dates=DATES;cl=np.load(b.REF/'mhw_climatology.npz');dc=np.load(b.REF/'dhw_climatology.npz');o=np.load(b.REF/'original_mhw_arrays.npz');od=np.load(b.REF/'original_dhw_arrays.npz');oe=b.read(b.REF/'original_events.json')
    ev=(dates>=np.datetime64('2014-01-01'))&(dates<=np.datetime64('2020-12-31'));trop=np.isin(C['region_id'],[2,3]);ss=[];ds=[]
    for p in POINTS:
        pid=p['id'];y=np.concatenate([CACHE[pid,yr].T for yr in range(2013,2022)]);a,cat,ee=b.science.mhw_events(dates,y,cl['seasonal'],cl['threshold']);hh,dd,ll,l7=b.science.dhw_metrics(y,dc['mmm']);mh=OUT/'mhw'/pid;dh=OUT/'dhw'/pid;mh.mkdir(parents=True,exist_ok=True);dh.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(mh/'arrays.npz',membership=a,category=cat);b.dump(mh/'events.json',ee);np.savez_compressed(dh/'arrays.npz',hotspot=hh,dhw=dd,level=ll,level7=l7)
        cs,_,_,_=b.science.compare_catalog(oe,ee,'2014-01-01','2020-12-31');delta=(y-X)[ev]
        ss.append(dict(point=pid,method=p['method'],rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),modified_fraction=float(np.mean(delta!=0)),label_changed_cell_days=int((a[ev]!=o['membership'][ev]).sum()),daily_category_changed_cell_days=int((cat[ev]!=o['category'][ev]).sum()),new_events=cs['new'],disappeared_events=cs['disappeared'],split_events=cs['original_split'],merged_events=cs['candidate_merged'],matched_boundary_changed=cs['one_to_one_boundary_changed'],matched_category_changed=cs['one_to_one_category_changed']))
        ds.append(dict(point=pid,DHW_MAE_C_weeks=float(np.mean(abs(dd[ev][:,trop]-od['dhw'][ev][:,trop]))),DHW_max_change_C_weeks=float(np.max(abs(dd[ev][:,trop]-od['dhw'][ev][:,trop]))),level_changed_cell_days=int((ll[ev][:,trop]!=od['level'][ev][:,trop]).sum()),seven_day_level_changed_cell_days=int((l7[ev][:,trop]!=od['level7'][ev][:,trop]).sum()),DHW_ge4_changed_cell_days=int(((dd[ev][:,trop]>=4)!=(od['dhw'][ev][:,trop]>=4)).sum()),DHW_ge8_changed_cell_days=int(((dd[ev][:,trop]>=8)!=(od['dhw'][ev][:,trop]>=8)).sum())))
        print('low-range science',pid,ss[-1]['label_changed_cell_days'],ds[-1]['level_changed_cell_days'],flush=True)
    b.dump(OUT/'mhw_comparison.json',dict(status='COMPLETE',summary=ss));b.dump(OUT/'dhw_comparison.json',dict(status='COMPLETE',summary=ds))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['generate','detection','science']);a=ap.parse_args();globals()[a.stage]()
