#!/usr/bin/env python3
"""Read every daily field, then byte-preserving copy after structural checks pass."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date,datetime,timedelta,timezone
import hashlib,json,os,re,shutil,time
from pathlib import Path
import netCDF4
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path('/home/gaoyutao/NetCDF2/data/raw')
DEST=ROOT/'data/raw/oisst_v2_1_daily'
OUT=ROOT/'results/oisst_v21_import_v1'
FIELDS=('sst','anom','err','ice')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def dump(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def inspect(path_string):
    p=Path(path_string);row={'relative_path':str(p.relative_to(SOURCE)),'errors':[],'notes':[]}
    try:
        st=p.stat();row.update(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
        mm=re.fullmatch(r'oisst-avhrr-v02r01\.(\d{8})\.nc',p.name)
        if mm is None:raise ValueError('unexpected filename')
        expected=datetime.strptime(mm[1],'%Y%m%d').date();row['date']=expected.isoformat()
        if p.parent.name!=str(expected.year):raise ValueError('year directory mismatch')
        with netCDF4.Dataset(p) as ds:
            if set(FIELDS+('lat','lon','time','zlev'))-set(ds.variables):raise ValueError('missing variables')
            if not np.array_equal(ds['lat'][:],np.arange(-89.875,90,.25)):raise ValueError('latitude grid differs')
            if not np.array_equal(ds['lon'][:],np.arange(.125,360,.25)):raise ValueError('longitude grid differs')
            if ds['zlev'].shape!=(1,) or float(ds['zlev'][0])!=0:raise ValueError('depth differs')
            v=ds['time']
            if v.shape!=(1,):raise ValueError('not one day per file')
            dt=netCDF4.num2date(v[0],v.units,calendar=getattr(v,'calendar','standard'))
            if (dt.year,dt.month,dt.day)!=(expected.year,expected.month,expected.day):raise ValueError('internal date differs from filename')
            for a in ('time_coverage_start','time_coverage_end'):
                if hasattr(ds,a) and getattr(ds,a)[:10]!=expected.isoformat():raise ValueError(a+' mismatch')
            version=getattr(ds,'product_version','');title=getattr(ds,'title','')
            if 'v02r01' not in version or 'Version 2.1' not in title:raise ValueError('unexpected product version')
            row.update(product_version=version,final='Final' in title,time_hour=int(dt.hour))
            if not row['final']:row['errors'].append('not labelled Final')
            row['fields']={};sst_mask=None
            for name in FIELDS:
                v=ds[name]
                if v.shape!=(1,1,720,1440) or str(v.dtype)!='int16':raise ValueError(name+' shape/dtype mismatch')
                if not np.isclose(float(v.scale_factor),.01,rtol=0,atol=1e-9) or float(v.add_offset)!=0:
                    raise ValueError(name+' scale/offset differs')
                # Read packed integers explicitly: netCDF4 automatic valid_range masking
                # would hide actual non-fill anomaly values outside the declared range.
                v.set_auto_maskandscale(False);a=np.asarray(v[:]);mask=a!=v._FillValue;values=a[mask]
                if not len(values):raise ValueError(name+' entirely missing')
                if name=='sst':sst_mask=mask
                extra_ocean_missing=int(np.count_nonzero(sst_mask&~mask))
                outside=int(np.count_nonzero((values<v.valid_min)|(values>v.valid_max)))
                row['fields'][name]=dict(valid_count=int(mask.sum()),missing_count=int((~mask).sum()),
                    raw_min=int(values.min()),raw_max=int(values.max()),scale_factor=float(v.scale_factor),
                    decoded_min=float(values.min())*float(v.scale_factor),decoded_max=float(values.max())*float(v.scale_factor),
                    valid_range_exceedances=outside,missing_where_sst_present=extra_ocean_missing,
                    fill_value=int(v._FillValue),units=str(v.units),
                    mask_sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
                if name!='anom' and outside:row['errors'].append(name+' outside declared raw range')
                if name=='anom' and outside:row['notes'].append('anom has non-fill values outside metadata valid_range; do not silently discard')
                if name in ('anom','err') and extra_ocean_missing:row['notes'].append(name+' missing on SST-valid cells')
                if name=='ice' and str(v.units)=='%':row['notes'].append('ice scaling yields area fraction 0..1; multiply by 100 for percent')
            row['sha256']=sha(p)
        after=p.stat()
        if (st.st_size,st.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):row['errors'].append('source changed during check')
    except Exception as exc:row['errors'].append(type(exc).__name__+': '+str(exc))
    return row


def check(workers):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'check_summary.json').exists():raise RuntimeError('check already exists; use copy or a new version')
    paths=sorted(SOURCE.rglob('*.nc'));all_files=[p for p in SOURCE.rglob('*') if p.is_file()]
    if not paths:raise ValueError('no netCDF files')
    if any(p.is_symlink() for p in paths):raise ValueError('unexpected symlink')
    dump(OUT/'plan.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),source=str(SOURCE),destination=str(DEST),
        script_sha256=sha(Path(__file__)),files=len(paths),bytes=sum(p.stat().st_size for p in paths),
        check='every file: internal date, version, coordinates, shape, all four full fields, masks, packed ranges, source SHA256',
        copy_gate='zero structural/read/SST/err/ice-range errors and no duplicate or missing days between first/last',
        auxiliary_anom_policy='out-of-metadata-range anomaly values are recorded, not presumed corruption; use SST with fixed study climatology for research',
        ice_policy='preserve original attributes; decoded 0..1 is fraction per NOAA algorithm description',
        scope='local integrity only; no publisher checksum or scientific accuracy certification',
        extra_non_nc_files=[str(p.relative_to(SOURCE)) for p in all_files if p.suffix!='.nc']))
    rows=[];start=time.monotonic()
    with (OUT/'files_checked.jsonl').open('w') as log,ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(inspect,map(str,paths),chunksize=16):
            log.write(json.dumps(row,ensure_ascii=False)+'\n');rows.append(row)
            if len(rows)%250==0:
                log.flush();print('checked',len(rows),'/',len(paths),'elapsed_s',round(time.monotonic()-start),flush=True)
    days=[date.fromisoformat(r['date']) for r in rows if 'date' in r];ds=set(days)
    missing=[(min(ds)+timedelta(days=i)).isoformat() for i in range((max(ds)-min(ds)).days+1) if min(ds)+timedelta(days=i) not in ds]
    bad=[dict(file=r['relative_path'],errors=r['errors']) for r in rows if r['errors']]
    fields={}
    for name in FIELDS:
        rr=[r['fields'][name] for r in rows if name in r.get('fields',{})]
        fields[name]=dict(raw_min=min(r['raw_min'] for r in rr),raw_max=max(r['raw_max'] for r in rr),
            decoded_min=min(r['decoded_min'] for r in rr),decoded_max=max(r['decoded_max'] for r in rr),
            files_outside_declared_valid_range=sum(r['valid_range_exceedances']>0 for r in rr),
            values_outside_declared_valid_range=sum(r['valid_range_exceedances'] for r in rr),
            missing_on_sst_cells=sum(r['missing_where_sst_present'] for r in rr),mask_variants=len({r['mask_sha256'] for r in rr}))
    result=dict(status='PASS_WITH_READING_NOTES' if not bad and not missing and len(ds)==len(rows) else 'FAIL',
        source=str(SOURCE),files=len(rows),bytes=sum(r['bytes'] for r in rows),first_date=min(ds).isoformat(),last_date=max(ds).isoformat(),
        missing_dates=missing,duplicate_dates=len(days)-len(ds),errors=bad,all_fields_fully_read=True,
        final_files=sum(r.get('final',False) for r in rows),fields=fields,
        source_manifest_sha256=sha(OUT/'files_checked.jsonl'),elapsed_s=time.monotonic()-start,
        calendar_note='2026 is a partial year ending at the last available file, not a full year',
        scientific_use='SST core data usable subject to mask and standard product limitations; derive anomalies from fixed study baseline')
    dump(OUT/'check_summary.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


def copy():
    summary=json.loads((OUT/'check_summary.json').read_text())
    if not summary['status'].startswith('PASS'):raise RuntimeError('check did not pass')
    if sha(OUT/'files_checked.jsonl')!=summary['source_manifest_sha256']:raise RuntimeError('source manifest changed')
    if (OUT/'copy_summary.json').exists():raise RuntimeError('copy already completed; use verify')
    rows=[json.loads(s) for s in (OUT/'files_checked.jsonl').read_text().splitlines()]
    if shutil.disk_usage(ROOT).free<summary['bytes']+1024**3:raise RuntimeError('insufficient disk space')
    DEST.mkdir(parents=True,exist_ok=True);copied=[]
    with (OUT/'files_copied.jsonl').open('w') as log:
        for row in rows:
            src=SOURCE/row['relative_path'];dest=DEST/row['relative_path'];st=src.stat()
            if (st.st_size,st.st_mtime_ns)!=(row['bytes'],row['mtime_ns']):raise RuntimeError('source changed: '+str(src))
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                temp=dest.with_suffix('.nc.copying');shutil.copy2(src,temp)
                if sha(temp)!=row['sha256']:raise RuntimeError('copied checksum mismatch: '+str(src))
                temp.replace(dest)
            if dest.is_symlink() or dest.stat().st_ino==src.stat().st_ino:raise RuntimeError('not a separate file copy')
            if dest.stat().st_size!=row['bytes'] or sha(dest)!=row['sha256']:raise RuntimeError('destination checksum mismatch')
            r=dict(relative_path=row['relative_path'],bytes=row['bytes'],sha256=row['sha256'],verified=True)
            log.write(json.dumps(r)+'\n');copied.append(r)
            if len(copied)%500==0:log.flush();print('copied and verified',len(copied),'/',len(rows),flush=True)
    result=dict(status='PASS',destination=str(DEST),files=len(copied),bytes=sum(r['bytes'] for r in copied),
        byte_identical_to_checked_source=True,original_files_unmodified=True,copy_type='separate ordinary files, not symlinks or hardlinks',
        first_date=summary['first_date'],last_date=summary['last_date'],manifest_sha256=sha(OUT/'files_copied.jsonl'))
    dump(OUT/'copy_summary.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['check','copy']);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    check(args.workers) if args.stage=='check' else copy()
