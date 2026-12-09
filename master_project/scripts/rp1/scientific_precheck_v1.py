"""Read real official multispectral and PDE samples through bounded HTTP ranges."""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
import hashlib
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'artifacts/scientific_precheck_deps'))
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_scientific_precheck_v1'

class Remote(io.RawIOBase):
    def __init__(self,url,size,cache,max_bytes=256*1024**2):
        self.url,self.size,self.pos,self.cache,self.max_bytes=url,size,0,Path(cache),max_bytes
        self.cache.mkdir(parents=True,exist_ok=True);self.fetched=0;self.block=1024**2;self.ranges=[]
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        if n>self.max_bytes:raise ValueError('unbounded remote read rejected')
        end=min(self.size,self.pos+n);parts=[]
        while self.pos<end:
            block=self.pos//self.block;start=block*self.block;stop=min(self.size,start+self.block)
            path=self.cache/f'{block:08d}.bin'
            if path.exists():data=path.read_bytes()
            else:
                if self.fetched+stop-start>self.max_bytes:raise ValueError('remote precheck byte budget exhausted')
                req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{stop-1}'})
                with urllib.request.urlopen(req,timeout=60) as r:
                    if r.status!=206:raise ValueError(f'server ignored Range: {r.status}; no full download')
                    if not r.headers.get('Content-Range','').startswith(f'bytes {start}-{stop-1}/'):
                        raise ValueError('server returned a different byte range')
                    data=r.read(stop-start+1)
                    if len(data)!=stop-start:raise ValueError('invalid range response length')
                path.write_bytes(data);self.fetched+=len(data)
            self.ranges.append(dict(start=start,stop=stop,sha256=hashlib.sha256(data).hexdigest()))
            offset=self.pos-start;take=min(end-self.pos,len(data)-offset)
            parts.append(data[offset:offset+take]);self.pos+=take
        return b''.join(parts)
    def readinto(self,b):
        data=self.read(len(b));b[:len(data)]=data;return len(data)

def eurosat():
    import tifffile
    meta=json.loads((OUT/'eurosat_metadata.json').read_text())
    f=next(f for f in meta['files'] if f['key']=='EuroSAT_MS.zip')
    remote=Remote(f['links']['self'],f['size'],ROOT/'data/raw/eurosat_precheck/ranges')
    results=[];raw=ROOT/'data/raw/eurosat_precheck';raw.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(remote) as z:
        names=sorted(n for n in z.namelist() if n.lower().endswith('.tif'))
        classes=sorted(set(n.split('/')[-2] for n in names))
        picked=[n for c in classes for n in [p for p in names if p.split('/')[-2]==c][:6]]
        for name in picked:
            b=z.read(name);path=raw/Path(name).name;path.write_bytes(b)
            with tifffile.TiffFile(io.BytesIO(b)) as tf:
                a=tf.asarray()
                geo=tf.geotiff_metadata
                tags={str(k):str(v.value)[:200] for k,v in tf.pages[0].tags.items() if k in [33550,33922,34735,42113]}
            results.append(dict(name=name,sha256=sha256(path),shape=list(a.shape),dtype=str(a.dtype),
                finite=bool(np.isfinite(a).all()),minimum=float(a.min()),maximum=float(a.max()),
                band_means=a.reshape(-1,13).mean(0).tolist() if a.shape[-1]==13 else None,
                zeros=int((a==0).sum()),geospatial=geo,tags=tags))
    dump(OUT/'eurosat_sample.json',dict(status='real_samples_read',source=f['links']['self'],full_archive_bytes=f['size'],
         source_checksum=f.get('checksum'),archive_images=len(names),classes=classes,samples=results,
         remote_ranges=remote.ranges,downloaded_bytes_this_run=remote.fetched,
         full_archive_checksum_verified=False,integrity='ZIP per-entry CRC and local SHA256; full archive not downloaded',
         task_status='classification feasibility only; no full benchmark/model-training claim'))
    print(json.dumps(dict(dataset='EuroSAT',samples=len(results),classes=classes,fetched=remote.fetched)),flush=True)

def pde():
    import h5py
    meta=json.loads((OUT/'pde_metadata.json').read_text())
    f=next(f['dataFile'] for f in meta['data']['latestVersion']['files'] if f['dataFile']['filename']=='ns_incom_inhom_2d_512-0.h5')
    url=f"https://darus.uni-stuttgart.de/api/access/datafile/{f['id']}"
    remote=Remote(url,f['filesize'],ROOT/'data/raw/pdebench_precheck/ranges')
    inventory=[];samples={}
    with h5py.File(remote,'r') as h:
        def visit(name,obj):
            if isinstance(obj,h5py.Dataset):inventory.append(dict(name=name,shape=list(obj.shape),dtype=str(obj.dtype),chunks=obj.chunks,compression=obj.compression))
        h.visititems(visit)
        for row in inventory:
            obj=h[row['name']]
            if obj.size<=4096:
                samples[row['name']]=obj[()]
            elif len(samples)<12:
                # Full spatial grids only for two first time slices, preserving diagnostics.
                shape=obj.shape
                spatial_tail=3 if shape[-1]<=3 else 2
                ix=tuple(slice(0,min(n,2)) if j<len(shape)-spatial_tail else slice(None) for j,n in enumerate(shape))
                samples[row['name']]=obj[ix]
    raw=ROOT/'data/raw/pdebench_precheck';raw.mkdir(parents=True,exist_ok=True)
    arrays={k.replace('/','__'):v for k,v in samples.items()}
    np.savez_compressed(raw/'sample.npz',**arrays)
    dump(OUT/'pde_sample.json',dict(status='real_samples_read',source=url,filename=f['filename'],full_file_bytes=f['filesize'],
         data_license=meta['data']['latestVersion'].get('license'),source_checksum=f.get('checksum'),inventory=inventory,
         samples={k:dict(shape=list(np.asarray(v).shape),dtype=str(np.asarray(v).dtype),finite=bool(np.isfinite(v).all()),minimum=float(np.min(v)),maximum=float(np.max(v))) for k,v in samples.items()},
         remote_ranges=remote.ranges,downloaded_bytes_this_run=remote.fetched,
         sample_sha256=sha256(raw/'sample.npz'),full_file_checksum_verified=False,
         task_status='schema/time/grid feasibility only; no trained rollout model or complete trajectories claim'))
    print(json.dumps(dict(dataset='PDEBench',inventory=inventory,fetched=remote.fetched)),flush=True)

if __name__=='__main__':
    name=sys.argv[1]
    try:(eurosat if name=='eurosat' else pde)()
    except Exception as exc:
        dump(OUT/(name+'_attempt_failure.json'),dict(error_type=type(exc).__name__,reason=str(exc)))
        raise
