"""Bounded reads targeted to time rather than batch dimensions."""
import sys,json,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'artifacts/scientific_precheck_deps'),str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import h5py
from scientific_precheck_v1 import Remote
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_scientific_precheck_v1'
j=json.loads((OUT/'pde_metadata.json').read_text())
f=next(f['dataFile'] for f in j['data']['latestVersion']['files'] if f['dataFile']['filename']=='ns_incom_inhom_2d_512-0.h5')
old=ROOT/'data/raw/pdebench_precheck/ranges';cache=ROOT/'data/raw/pdebench_precheck/bounded_ranges';cache.mkdir(exist_ok=True)
for p in old.glob('*.bin'):
    if p.stat().st_size==1024**2 and not (cache/p.name).exists():shutil.copyfile(p,cache/p.name)
url='https://darus.uni-stuttgart.de/api/access/datafile/'+str(f['id'])
r=Remote(url,f['filesize'],cache,max_bytes=64*1024**2)
with h5py.File(r,'r') as h:
    inventory={k:dict(shape=list(h[k].shape),dtype=str(h[k].dtype),chunks=list(h[k].chunks),compression=h[k].compression) for k in h}
    attrs={k:(v.item() if isinstance(v,np.generic) else v) for k,v in h.attrs.items()}
    arrays=dict(velocity=h['velocity'][0:1,0:2,:,:,:],particles=h['particles'][0:1,0:2,:,:,:],
                time=h['t'][0:1,0:2] if h['t'].ndim==2 else h['t'][0:2],
                force_rows=h['force'][0:1,0:2,:,:])
path=ROOT/'data/raw/pdebench_precheck/sample_bounded.npz'
np.savez_compressed(path,**arrays)
v=arrays['velocity'][0];delta=v[1].astype(float)-v[0]
dump(OUT/'pde_bounded_sample.json',dict(status='real_samples_read',source=url,file_bytes=f['filesize'],
    license=j['data']['latestVersion'].get('license'),inventory=inventory,attributes=attrs,
    sample_slices='first trajectory, first 2 time frames, full velocity/particle grids; force only 2 rows',
    sample_sha256=sha256(path),time_values=arrays['time'].tolist(),velocity_shape=list(arrays['velocity'].shape),
    finite=bool(all(np.isfinite(a).all() for a in arrays.values())),
    next_frame_persistence_rmse=float(np.sqrt(np.mean(delta**2))),
    reference_velocity_rms=float(np.sqrt(np.mean(v[1].astype(float)**2))),
    remote_ranges=r.ranges,additional_downloaded_bytes=r.fetched,
    full_file_checksum_verified=False,scope='one trajectory two frames; no learned rollout baseline or independent population claim'))
print(json.dumps(dict(status='real_samples_read',inventory=inventory,time=arrays['time'].tolist(),fetched=r.fetched)),flush=True)
