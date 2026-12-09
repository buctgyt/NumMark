"""Acquire bounded official subsets; isolate training/development/calibration/test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.request
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'artifacts/scientific_precheck_deps'), str(ROOT/'scripts/rp1')]
from watermark.benchmark.common import dump, sha256
from scientific_precheck_v1 import Remote
OUT = ROOT/'results/rp1_scientific_grid_v1'
RAW = ROOT/'data/raw/scientific_grid_v1'
DATA = ROOT/'data/processed/benchmark/scientific_grid_v1'
CFG = json.loads((ROOT/'configs/rp1/scientific_grid_v1/design.json').read_text())

def digest(s): return hashlib.sha256(s.encode()).hexdigest()

def eurosat():
    import tifffile
    meta=json.loads((ROOT/'results/rp1_scientific_precheck_v1/eurosat_metadata.json').read_text())
    f=next(x for x in meta['files'] if x['key']=='EuroSAT_MS.zip')
    cache=RAW/'eurosat_ranges'
    remote=Remote(f['links']['self'],f['size'],cache,max_bytes=2*1024**3)
    rows=[];arrays=[]
    with zipfile.ZipFile(remote) as z:
        names=sorted(n for n in z.namelist() if n.lower().endswith('.tif'))
        classes=sorted(set(n.split('/')[-2] for n in names))
        picked=[n for c in classes for n in sorted((n for n in names if n.split('/')[-2]==c),
                 key=lambda s:digest(f"{CFG['seed']}/EuroSAT/{s}"))[:CFG['eurosat_samples_per_class']]]
        # Prefetch independent ranges concurrently, then use the single ZIP reader.
        blocks=set()
        for n in picked:
            info=z.getinfo(n);start=info.header_offset
            stop=start+30+len(info.filename.encode())+65536+info.compress_size
            blocks.update(range(start//remote.block,min(remote.size-1,stop)//remote.block+1))
        def fetch(block):
            path=cache/f'{block:08d}.bin'
            if path.exists():return
            for attempt in range(4):
                try:
                    r=Remote(remote.url,remote.size,cache,max_bytes=remote.block)
                    r.seek(block*remote.block);r.read(min(remote.block,remote.size-r.tell()))
                    return
                except (OSError,ValueError):
                    if attempt==3:raise
                    time.sleep(2*(attempt+1))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,_ in enumerate(pool.map(fetch,sorted(blocks))):
                if i%50==0:print('EuroSAT downloaded range blocks',i,'/',len(blocks),flush=True)
        folder=RAW/'eurosat_tif';folder.mkdir(exist_ok=True)
        for n in picked:
            b=z.read(n);p=folder/Path(n).name
            if p.exists():assert hashlib.sha256(b).hexdigest()==sha256(p)
            else:p.write_bytes(b)
            with tifffile.TiffFile(io.BytesIO(b)) as tf:
                a=tf.asarray();geo=tf.geotiff_metadata
            assert a.shape==(64,64,13) and a.dtype==np.uint16
            crs=int(geo['ProjectedCSTypeGeoKey']);x=float(geo['ModelTiepoint'][3]);y=float(geo['ModelTiepoint'][4])
            # Coarse geographic blocks; later discard near-boundary cross-split samples.
            group=f'{crs}/{int(x//50000)}/{int(y//50000)}'
            bucket=int(digest(f"{CFG['seed']}/split/{group}")[:8],16)%10
            split='train' if bucket<5 else 'development' if bucket==5 else 'calibration' if bucket<8 else 'validation'
            rows.append(dict(id=Path(n).stem,path=str(p.relative_to(ROOT)),archive_entry=n,
                class_name=n.split('/')[-2],label=classes.index(n.split('/')[-2]),group=group,split=split,
                crs=crs,x=x,y=y,sha256=sha256(p),geospatial=geo))
            arrays.append(a)
    # Precompute spatial neighbors, independent of all pixel values and scores.
    near=[]
    for i,a in enumerate(rows):
        for j in range(i):
            b=rows[j]
            if a['crs']==b['crs'] and np.hypot(a['x']-b['x'],a['y']-b['y'])<2000:near.append((i,j))
    # First metadata-only split satisfying predeclared minimum class coverage.
    # No classifier fit or watermark outcomes exist at this stage.
    attempts=[]
    phases=['train','development','calibration','validation']
    minimum={'train':10,'development':2,'calibration':3,'validation':3}
    for attempt in range(128):
        for r in rows:
            suffix='' if attempt==0 else f'/retry{attempt}'
            bucket=int(digest(f"{CFG['seed']}/split/{r['group']}{suffix}")[:8],16)%10
            r['split']='train' if bucket<5 else 'development' if bucket==5 else 'calibration' if bucket<8 else 'validation'
        reject={i for a,b in near if rows[a]['split']!=rows[b]['split'] for i in (a,b)}
        keep=[i for i in range(len(rows)) if i not in reject];selected=[rows[i] for i in keep]
        counts={s:[sum(r['split']==s and r['label']==c for r in selected) for c in range(10)] for s in phases}
        accepted=all(min(counts[s])>=minimum[s] for s in phases)
        attempts.append(dict(attempt=attempt,class_counts=counts,accepted=accepted,excluded=len(reject)))
        if accepted:break
    else:raise ValueError('No metadata-only geographic split meets minimum class coverage')
    assert len(set(r['sha256'] for r in selected))==len(selected)
    assert all({r['label'] for r in selected if r['split']==s}==set(range(10)) for s in ['train','development','calibration','validation'])
    np.savez_compressed(DATA/'D06.npz',values=np.stack([arrays[i] for i in keep]),
        ids=np.array([r['id'] for r in selected]),labels=np.array([r['label'] for r in selected]),
        split=np.array([r['split'] for r in selected]),groups=np.array([r['group'] for r in selected]))
    dump(OUT/'D06_data.json',dict(source=f['links']['self'],source_record='https://zenodo.org/records/7711810',
        archive_checksum=f.get('checksum'),full_archive_checksum_verified=False,integrity='ZIP CRC per entry and SHA256',
        planned_images=len(rows),excluded_near_cross_split=[rows[i]['id'] for i in sorted(reject)],
        split_search=dict(criteria=minimum,selection='first metadata-only valid split; no model or watermark scores used',attempts=attempts),
        samples=selected,counts={s:sum(r['split']==s for r in selected) for s in ['train','development','calibration','validation']},
        classes=classes,shape=[len(keep),64,64,13],dtype='uint16',units='stored digital numbers; no assumed reflectance conversion',
        dataset_sha256=sha256(DATA/'D06.npz'),downloaded_cache_bytes=sum(p.stat().st_size for p in cache.glob('*.bin'))))
    print('EuroSAT complete',len(keep),flush=True)

def pde():
    import h5py
    meta=json.loads((ROOT/'results/rp1_scientific_precheck_v1/pde_metadata.json').read_text())
    frames=CFG['pde_frame_indices']; splits=['train','development','calibration','validation'];records=[]
    for fi,split in zip(CFG['pde_files'],splits):
        f=next(x['dataFile'] for x in meta['data']['latestVersion']['files'] if x['dataFile']['filename']==f'ns_incom_inhom_2d_512-{fi}.h5')
        path=DATA/f'D07_{split}.npz';receipt=OUT/f'D07_{split}_data.json'
        if path.exists() and receipt.exists():
            r=json.loads(receipt.read_text());assert sha256(path)==r['dataset_sha256'];records.append(r);continue
        url=f"https://darus.uni-stuttgart.de/api/access/datafile/{f['id']}"
        remote=Remote(url,f['filesize'],RAW/f'pde_ranges_{fi}',max_bytes=256*1024**2)
        with h5py.File(remote,'r') as h:
            attrs={k:(v.item() if isinstance(v,np.generic) else v) for k,v in h.attrs.items()}
            values=[];times=[];ids=[]
            for trajectory in range(4):
                values.append(h['velocity'][trajectory,frames[0]:frames[-1]+1])
                times.append(h['t'][trajectory,frames[0]:frames[-1]+1])
                ids.append(f'file{fi}/trajectory{trajectory}')
                print('PDE file',fi,'trajectory',trajectory,'read',flush=True)
        a=np.stack(values);t=np.stack(times)
        assert a.shape==(4,8,512,512,2) and a.dtype==np.float32 and np.isfinite(a).all()
        assert np.all(np.diff(t,axis=1)>0)
        np.savez_compressed(path,values=a,time=t,ids=np.array(ids),frame_indices=np.array(frames))
        record=dict(source=url,filename=f['filename'],source_checksum=f.get('checksum'),file_bytes=f['filesize'],
            full_file_checksum_verified=False,attributes=attrs,split=split,shape=list(a.shape),dtype=str(a.dtype),
            trajectory_ids=ids,frame_indices=frames,time=t.tolist(),dataset_sha256=sha256(path),
            source_range_hashes=remote.ranges,downloaded_bytes=remote.fetched)
        dump(receipt,record);records.append(record)
    dump(OUT/'D07_data.json',dict(files=records,total_trajectories=16,total_frames=128,
        split_unit='source simulation file: four trajectories per file; no trajectories shared across phases',
        units='source velocity units; derivative diagnostics per grid index, not physical PDE residuals',
        field='velocity only; scalar and force fields not modified',
        license='CC BY 4.0',source='https://doi.org/10.18419/darus-2986'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['eurosat','pde']);args=p.parse_args()
    for folder in (OUT,RAW,DATA):folder.mkdir(parents=True,exist_ok=True)
    (eurosat if args.dataset=='eurosat' else pde)()
