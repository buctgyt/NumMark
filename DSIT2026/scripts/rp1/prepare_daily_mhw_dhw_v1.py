"""Freeze and extract native-grid regional daily SST; raw files are read-only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import hashlib, json
import numpy as np
import netCDF4
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_daily_mhw_dhw_v1'
REG=ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json'
RAW=ROOT/'data/raw/oisst_v2_1_daily'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def config():
    points=[]
    for xi in [1,4,8]: points.append(dict(id=f'ak_xi{xi}',method='AK',gamma=11,xi=xi))
    for q in [.001,.01,.1]: points.append(dict(id=f'qim_{q}',method='QIM',strength=q))
    for m in [10,50,500]: points.append(dict(id=f'wgtd_{m}',method='WGTD-float-adapted',m=m))
    for p in [.1,1.,3.]: points.append(dict(id=f'tabular_{p}',method='TabularMark',p=p,nw=300,k=500))
    for k in [100,1000,10000]: points.append(dict(id=f'b2_{k}',method='B2Mark-numeric-presence-adapted',k=k,g=10,bounds=[-3.,45.]))
    return dict(id='rp1_daily_mhw_dhw_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        regions=[dict(id='NE_Pacific',name='东北太平洋',bounds=[42,46,211,215],dhw=False),
                 dict(id='West_Mediterranean',name='西地中海',bounds=[38,42,3,7],dhw=False),
                 dict(id='GBR_nearby',name='大堡礁邻近海域',bounds=[-20,-16,145,149],dhw=True),
                 dict(id='Caribbean',name='加勒比海',bounds=[16,20,292,296],dhw=True)],
        region_policy='Fixed 4x4 degree research boxes, native .25 degree cells; not official MHW regions or reef masks. All valid cells and all evaluation dates, never selected by watermark outcome.',
        extracted_years=[1982,2021],watermarked_years=[2013,2021],evaluation_dates=['2014-01-01','2020-12-31'],
        MHW=dict(source='https://github.com/ecjoliver/marineHeatWaves',climatology=[1982,2011],percentile=90,window_half_width=5,smoothing_days=31,min_duration=5,max_gap=2,
            missing='Reject any ocean-cell missing value; no interpolation. Fixed ocean mask.',leap='366-day climatology, Feb29 interpolated before cyclic smoothing.',
            reference='Original climatology fixed for every candidate; center years 1982-2011 with +/-5 observed calendar days, matching author code.',
            event_boundary='Detect on all 2013-2021; compare labels on 2014-2020, and full catalog events overlapping evaluation. Censored host-boundary events retained and flagged.',
            category='Hobday peak normalized anomaly, levels 1..4; gap days can have category 0 while event membership is true.'),
        DHW=dict(source='https://www.coralreefwatch.noaa.gov/product/5km/methodology.php',
            climatology_years=[1985,2012],recenter_year=1988.285714285714,
            MMM='Per-cell monthly means by year; monthly linear trends over 1985-2012; center 1998.5 adjusted to mean of 1985..1990 and 1993; max of 12 adjusted monthly means.',
            hotspot='max(SST-MMM,0)',DHW='sum(HotSpot if HotSpot >= 1 C else 0, previous 84 days including current)/7',
            levels='No stress, Watch, Warning, Alert 1..5; HotSpot thresholds 0/1 C, DHW 4/8/12/16/20 C-weeks; single-day and past-7-day maximum.',
            scope='OISST adaptation of CRW formulas and reference-period method, not official CoralTemp/5km product; tropical boxes contain non-reef cells, no observed bleaching claim.'),
        points=points,embedding='One fixed key per experiment; year-domain-separated key for AK/QIM/TabularMark; WGTD/B2 global key to preserve shared green domains. 9 complete annual blocks. Float64 NetCDF, no decimal rounding/robustness attack.',
        calibration='20 disjoint wrong-key families plus correct-key Original, maximum over Original/marked annual blocks; threshold per parameter >= native baseline; held-out 60 wrong-key families, same checks; finite conditional test, not universal FPR.',
        QIM='64 payload bits +16 CRC, repetition coded to240; blind decoding has no truth; named-payload and CRC-only false accepts reported separately.',
        decisions='Event membership and event category equality assessed separately; continuous changes descriptive, no newly invented safe tolerance; no all-method failure hypothesis.',
        remaining_baselines='First batch only: other registered methods retained; daily spatial/temporal adapters not yet implemented/validated.',RP2=False)

def extract_year(arg):
    year,indices,expected=arg
    ds0=date(year,1,1);ds1=date(year+1,1,1);days=(ds1-ds0).days
    result=np.empty((days,len(indices)),dtype=np.int16);rows=[];scale=None
    for i in range(days):
        d=ds0+timedelta(days=i);rel=f'{year}/oisst-avhrr-v02r01.{d:%Y%m%d}.nc';p=RAW/rel
        actual=sha(p);assert actual==expected[rel],rel
        with netCDF4.Dataset(p) as ds:
            v=ds['sst'];v.set_auto_maskandscale(False)
            a=np.asarray(v[:]).reshape(-1)[indices]
            assert not np.any(a==v._FillValue),rel
            sc=float(v.scale_factor);off=float(v.add_offset);assert off==0
            scale=sc if scale is None else scale;assert scale==sc
            observed=netCDF4.num2date(ds['time'][0],ds['time'].units)
            assert (observed.year,observed.month,observed.day)==(d.year,d.month,d.day)
            result[i]=a
        rows.append(dict(date=str(d),path=rel,sha256=actual))
    return year,result,rows,scale

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'extraction.json').exists(): raise RuntimeError('Completed extraction must not be overwritten')
    cfg=config()
    if REG.exists():
        old=json.loads(REG.read_text());cfg['created_utc']=old['created_utc'];assert cfg==old
    else: dump(REG,cfg)
    manifest=ROOT/'results/oisst_v21_import_v1/sst_use_review/files_copied.jsonl'
    expected={r['relative_path']:r['sha256'] for r in map(json.loads,manifest.read_text().splitlines())}
    first=RAW/'1982/oisst-avhrr-v02r01.19820101.nc'
    with netCDF4.Dataset(first) as ds:
        lat=np.asarray(ds['lat'][:]);lon=np.asarray(ds['lon'][:]);v=ds['sst'];v.set_auto_maskandscale(False)
        ocean=np.asarray(v[0,0])!=v._FillValue
    allidx=[];regionid=[]
    for ri,r in enumerate(cfg['regions']):
        a,b,c,d=r['bounds'];mask=(lat[:,None]>=a)&(lat[:,None]<b)&(lon[None,:]>=c)&(lon[None,:]<d)&ocean
        idx=np.flatnonzero(mask);assert len(idx)>0;allidx.extend(idx.tolist());regionid.extend([ri]*len(idx))
    idx=np.array(allidx);assert len(idx)==len(set(allidx))
    coords=np.column_stack([lat[idx//1440],lon[idx%1440]])
    np.savez(OUT/'coordinates.npz',indices=idx,region_id=np.array(regionid),lat=coords[:,0],lon=coords[:,1])
    print('cells',len(idx),'per_region',np.bincount(regionid).tolist(),flush=True)
    arrays=[];records=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for year,a,rows,scale in pool.map(extract_year,[(y,idx,expected) for y in range(1982,2022)]):
            arrays.append(a);records.extend(rows);print('extracted',year,a.shape,flush=True)
    packed=np.concatenate(arrays);np.save(OUT/'original_packed.npy',packed)
    dates=np.array([r['date'] for r in records],dtype='datetime64[D]');np.save(OUT/'dates.npy',dates)
    (OUT/'raw_sources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    dump(OUT/'extraction.json',dict(status='COMPLETE',files=len(records),shape=list(packed.shape),scale_factor=scale,add_offset=0,
         cells_per_region=np.bincount(regionid).tolist(),start=str(dates[0]),end=str(dates[-1]),raw_hashes_all_match=True,
         config_sha256=sha(REG),source_manifest_sha256=sha(manifest),packed_sha256=sha(OUT/'original_packed.npy'),
         coordinates_sha256=sha(OUT/'coordinates.npz'),dates_sha256=sha(OUT/'dates.npy'),script_sha256=sha(__file__)))
    print('EXTRACTION COMPLETE',flush=True)
if __name__=='__main__':main()
