"""Concurrent byte prefetch for the exact already frozen PDE chunks, without changing selection."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import hashlib
import os
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import prepare_independent_science_v1 as p


def one(fi):
    import h5py
    meta=p.read(ROOT/'results/rp1_scientific_precheck_v1/pde_metadata.json')
    f=next(z['dataFile'] for z in meta['data']['latestVersion']['files'] if z['dataFile']['filename']==f'ns_incom_inhom_2d_512-{fi}.h5')
    cache=p.RAW/'pde'/f'file{fi}'
    remote=p.Remote(f"https://darus.uni-stuttgart.de/api/access/datafile/{f['id']}",f['filesize'],cache,max_bytes=160*1024**2)
    frames=p.read(p.OUT/'preparation_addendum.json')['pde_frame_indices'];blocks=set()
    with h5py.File(remote,'r') as h:
        for tr in range(4):
            for t in frames:
                for ds,coord in [('velocity',(tr,t,0,0,0)),('t',(tr,t))]:
                    info=h[ds].id.get_chunk_info_by_coord(coord)
                    blocks.update(range(info.byte_offset//remote.block,(info.byte_offset+info.size-1)//remote.block+1))
    def fetch(b):
        start=b*remote.block;stop=min(remote.size,start+remote.block);path=cache/f'{b:08d}.bin'
        if path.exists() and path.stat().st_size==stop-start:return 0
        for attempt in range(4):
            try:
                req=urllib.request.Request(remote.url,headers={'Range':f'bytes={start}-{stop-1}'})
                with urllib.request.urlopen(req,timeout=60) as r:
                    assert r.status==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{stop-1}/')
                    data=r.read(stop-start+1);assert len(data)==stop-start
                temp=path.with_name(path.name+f'.prefetch{os.getpid()}');temp.write_bytes(data)
                if path.exists() and path.stat().st_size==len(data):
                    assert path.read_bytes()==data;temp.unlink()
                else:temp.replace(path)
                return len(data)
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=6) as pool:amount=sum(pool.map(fetch,sorted(blocks)))
    p.write(p.OUT/'prefetch'/f'file{fi}.json',dict(file=fi,frames=frames,trajectories=list(range(4)),requested_blocks=sorted(blocks),
        downloaded_bytes=amount,cache_hashes={path.name:p.sha(path) for path in sorted(cache.glob('*.bin'))},
        scope='Transport optimization only: source dataset chunk offsets obtained from HDF5 metadata, same frozen inputs.'))
    print('PREFETCHED',fi,len(blocks),amount,flush=True)


if __name__=='__main__':
    p.check_frozen()
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(one,[4,5,6,7]))
