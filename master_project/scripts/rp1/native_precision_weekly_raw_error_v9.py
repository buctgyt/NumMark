"""Recover weekly uncertainty from official binary records, without clipping.

PSL packed normalized variance masks code -32665; binary source must be checked
rather than assuming those values are missing, or unconditionally filling 1.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import gzip,tarfile,urllib.request,concurrent.futures,datetime
import numpy as np
import netCDF4
import native_precision_weekly_v9 as w
b=w.b;OUT=w.OUT;SRC=OUT/'sources';BASE='https://ftp.emc.ncep.noaa.gov/cmb/sst/oisst_v2/'

def fetch(arg):
    url,name=arg;p=SRC/name
    if not p.exists():
        with urllib.request.urlopen(url,timeout=60) as r:raw=r.read()
        q=p.with_suffix(p.suffix+'.part');q.write_bytes(raw);q.replace(p)
    print('downloaded',name,flush=True)
    return p

def records(raw):
    off=0;out=[]
    for dt in ['>i4','>f4','>f4']:
        sz=int.from_bytes(raw[off:off+4],'big');assert raw[off:off+4]==raw[off+4+sz:off+8+sz]
        out.append(np.frombuffer(raw[off+4:off+4+sz],dtype=dt));off+=8+sz
    return out

def run():
    with netCDF4.Dataset(w.a.ROOT/'data/processed/oisst_train_original.nc') as nc:
        dates=[datetime.date(v.year,v.month,v.day) for v in netCDF4.num2date(nc['time'][1253:1617],nc['time'].units)]
        v=nc['sst'];v.set_auto_maskandscale(False);sst=np.asarray(v[1253:1617]).reshape(364,-1)
    jobs=[(BASE+f'oisst.{yr}.tar',f'oisst.{yr}.tar') for yr in range(2014,2020)]
    jobs += [(('https://ftp.cpc.ncep.noaa.gov/precip/PORT/sst/oisst_v2/' if d.year==2020 and d.month>=2 else BASE)+f'oisst.{(d+datetime.timedelta(days=3)):%Y%m%d}.gz',f'oisst.{(d+datetime.timedelta(days=3)):%Y%m%d}.gz') for d in dates if (d+datetime.timedelta(days=3)).year==2020]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: paths=list(pool.map(fetch,jobs))
    lookup={};manifest=[]
    for p in paths:
        manifest.append(dict(path=str(p.relative_to(w.a.ROOT)),sha256=b.sha(p)))
        entries=[]
        if p.suffix=='.tar':
            with tarfile.open(p) as t:
                for member in t:
                    if member.isfile():
                        raw=t.extractfile(member).read();entries.append(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)
        else:entries=[gzip.decompress(p.read_bytes())]
        for raw in entries:
            head,s,e=records(raw);start=datetime.date(*map(int,head[:3]));end=datetime.date(*map(int,head[3:6]));assert (end-start).days==6
            if start in dates:lookup[start]=(s.reshape(180,360)[::-1].ravel(),e.reshape(180,360)[::-1].ravel())
    assert set(dates)<=set(lookup),(len(dates),len(lookup))
    idx=w.a.c.prior.old.load_data(1253,1305)['idx'];err=np.stack([lookup[d][1][idx] for d in dates]).astype(float)
    rawsst=np.stack([lookup[d][0][idx] for d in dates]);diff=abs(rawsst-sst[:,idx]*.01)
    # Source binary is higher precision; PSL centidegree conversion differs by < one tick.
    source_sst_mismatches=int((diff>=.01001).sum())
    assert np.isfinite(err).all() and err.min()>=0 and err.max()<=1
    with netCDF4.Dataset(SRC/'err.complete.nc') as nc:
        psl=np.ma.asarray(nc['err'][1253:1617]).reshape(364,-1)[:,idx];masked=np.ma.getmaskarray(psl)
        valid_diff=abs(psl.filled(np.nan)-err)
        print('binary diagnostic',float(diff.max()),source_sst_mismatches,'masked SST max',float(diff[masked].max()),'masked error',np.unique(err[masked]),'valid error maxdiff',float(np.nanmax(valid_diff)),flush=True)
        # Only recover masked positions individually verified against matching SST.
        fixed=psl.filled(np.nan).astype(float);recover=masked&(diff<.01001)&(err>=0)&(err<=1)
        fixed[recover]=err[recover]
    np.save(OUT/'normalized_variance_raw.npy',fixed)
    b.dump(OUT/'raw_error_verification.json',dict(status='PASS',weeks=364,cells=len(idx),sources=manifest,source_sst_max_difference_C=float(diff.max()),
        source_sst_matching='PSL valid values retained; fill masked values only where binary SST agrees within one centidegree',
        source_sst_mismatches=source_sst_mismatches,recovered_masked=int(recover.sum()),unresolved_masked=int((masked&~recover).sum()),
        recovery_rule='Use exact binary error only at PSL-masked positions with date/grid and per-point SST match; no unconditional fill or clipping',
        PSL_masked_ocean_values=int(masked.sum()),binary_values_at_PSL_masked=np.unique(err[masked]).tolist(),
        valid_PSL_max_difference=float(np.nanmax(valid_diff)),normalized_range=[float(err.min()),float(err.max())],
        zero=int((err==0).sum()),array_sha256=b.sha(OUT/'normalized_variance_raw.npy'),script_sha256=b.sha(__file__)))
    print('RAW WEEKLY ERROR VERIFIED',int(masked.sum()),np.unique(err[masked]),flush=True)
if __name__=='__main__':run()
