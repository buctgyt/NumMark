"""Acquire untouched official numeric subsets; freeze prior evidence before scoring."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'artifacts/scientific_precheck_deps'),str(ROOT/'scripts/rp1')]
from scripts.rp1 import use_impact_v1 as u
from scripts.rp1 import domain_expansion_v5 as parent
from scripts.rp1.scientific_precheck_v1 import Remote
read,write,sha=u.read,u.write,u.sha
CFG=ROOT/'configs/rp1/independent_science_v1/design.json'
OUT=ROOT/'results/rp1_independent_science_v1'
RAW=ROOT/'data/raw/independent_science_v1'
DATA=ROOT/'data/derived/independent_science_v1'

def rel(p): return str(Path(p).relative_to(ROOT))
def stamp(): return datetime.now(timezone.utc).isoformat()


def freeze():
    if (OUT/'freeze.json').exists():
        check_frozen();return
    design=read(CFG)
    sources={CFG,Path(__file__),ROOT/'results/rp1_use_impact_v1/details.json',
             ROOT/'reports/rp1_task_quality_audit_v1/use_impact_main_table_audited.csv'}
    # Implementation sources are frozen, but unrelated historical data are not rehashed.
    sources.update((ROOT/'src/watermark').rglob('*.py'))
    sources.update((ROOT/'SciWaterBench/owb').glob('*.py'))
    sources.update((ROOT/'SciWaterBench/owb').glob('*.so'))
    sources.update(ROOT/'scripts/rp1'/n for n in ['prepare_era5_v3.py','prepare_domain_expansion_v5.py','prepare_legacy_grids_v4.py',
        'scientific_precheck_v1.py','domain_expansion_v5.py','scientific_expansion_v3.py','legacy_uniform_v4.py',
        'numerical_methods_v2.py','numerical_batch_v1.py'])
    rows=read(ROOT/'results/rp1_use_impact_v1/details.json')
    baseline={}
    for did in design['datasets']:
        sources.update(parent.directory(did)/n for n in ['prepared.npz','model.npz','metadata.json'])
        baseline[did]={}
        for name in design['methods']:
            old=sorted([r for r in rows if (r['dataset'],r['method'])==(did,name)],key=lambda r:r['repeat'])
            assert len(old)==3 and all(r['information_bits']==64 and not r['original_required'] for r in old)
            records=[ROOT/r['record'] for r in old]
            rr=[read(p) for p in records]
            cals=[records[0].parent.parent.parent/'calibration'/f'r{i}'/'record.json' for i in range(3)]
            from watermark.benchmark.detection_protocol import freeze_threshold
            threshold=freeze_threshold([read(p) for p in cals])
            assert all(r['detection']['threshold']==threshold for r in old)
            sources.update(records+cals)
            baseline[did][name]=dict(records=[rel(p) for p in records],calibration_records=[rel(p) for p in cals],
                threshold=threshold,parameters=rr[0]['method_parameters'],old_support_samples=old[0]['support_samples'],
                old_full_scored_samples=old[0]['full_scored_samples'],old_detect_passes=sum(r['detection_pass'] for r in old))
    write(OUT/'freeze.json',dict(created=stamp(),design_sha256=sha(CFG),selection_before_new_data_scoring=True,
        historical=baseline,sources={rel(p):sha(p) for p in sorted(sources)},
        source_scope='Historical prepared datasets use PDE files0-3, ERA5 2014-2018, HIGGS rows0-99999; new selections are disjoint.'))
    print('FROZEN',flush=True)


def check_frozen():
    frozen=read(OUT/'freeze.json')
    for p,h in frozen['sources'].items(): assert sha(ROOT/p)==h,p
    return frozen


def save_block(did,name,arrays,source):
    folder=DATA/did/name;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'prepared.npz'
    np.savez_compressed(path,**arrays)
    write(folder/'receipt.json',dict(dataset=did,block=name,created=stamp(),prepared_sha256=sha(path),source=source,
        frozen_design_sha256=sha(CFG),prediction_performed=False))
    print('PREPARED',did,name,arrays['values'].shape,flush=True)


def pde():
    import h5py
    design=read(CFG)['pde']
    assert design['frame_indices']==read(ROOT/'configs/rp1/scientific_grid_v1/design.json')['pde_frame_indices']
    meta=read(ROOT/'results/rp1_scientific_precheck_v1/pde_metadata.json')
    oldids=set(parent.load('D07')[0]['row_ids'].tolist())
    def one(fi):
        folder=DATA/'D07'/f'file{fi}'
        if (folder/'receipt.json').exists():
            assert sha(folder/'prepared.npz')==read(folder/'receipt.json')['prepared_sha256'];return
        f=next(z['dataFile'] for z in meta['data']['latestVersion']['files'] if z['dataFile']['filename']==f'ns_incom_inhom_2d_512-{fi}.h5')
        remote=Remote(f"https://darus.uni-stuttgart.de/api/access/datafile/{f['id']}",f['filesize'],RAW/'pde'/f'file{fi}',max_bytes=160*1024**2)
        values,times,ids=[],[],[]
        with h5py.File(remote,'r') as h:
            for tr in design['trajectory_indices']:
                # Fetch source frames intact, then retain only the registered coarse numeric grid.
                v=h['velocity'][tr,0:8]
                values.append(v[:,::8,::8,:].transpose(1,2,0,3).reshape(4096,8,2))
                times.append(h['t'][tr,0:8]);ids.append(f'file{fi}/trajectory{tr}')
                print('PDE_READ',fi,tr,flush=True)
        x=np.stack(values)
        assert x.shape==(4,4096,8,2) and np.isfinite(x).all() and not set(ids)&oldids
        with np.load(parent.directory('D07')/'model.npz') as model: score=model['score']
        target=x.transpose(0,2,1,3).reshape(4,8,8192)[:,:,score]
        save_block('D07',f'file{fi}',dict(values=x,target=target,row_ids=np.array(ids),time=np.stack(times)),
            dict(url=remote.url,filename=f['filename'],published_checksum=f.get('checksum'),full_checksum_verified=False,
                 frame_indices=design['frame_indices'],trajectory_indices=design['trajectory_indices'],spatial_stride=8,
                 ranges=remote.ranges,downloaded_bytes=remote.fetched,license='CC BY 4.0',prior_row_id_overlap=0))
    # h5py serializes HDF5 access; two workers bound the network and memory footprint.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,design['files']))


def era5():
    from scripts.rp1 import prepare_era5_v3 as e
    spec=read(CFG)['era5']
    e.RAW=RAW/'era5';e.START='2019-01-01';e.END='2022-01-01'
    if (e.RAW/'source_manifest.json').exists():
        manifest=read(e.RAW/'source_manifest.json')
        assert sha(e.RAW/'regional_grid.npz')==manifest['subset_sha256']
        with np.load(e.RAW/'regional_grid.npz') as z: grid,times,lat,lon=z['values'],z['time'],z['latitude'],z['longitude']
    else:
        grid,times,lat,lon=e.download()
        manifest=read(e.RAW/'source_manifest.json')
        manifest['license']['attribution']='Contains modified Copernicus Climate Change Service information [2019–2021]; original ERA5 redistributed and conservatively regridded by WeatherBench2.'
        manifest['selection_years']=spec['years'];write(e.RAW/'source_manifest.json',manifest)
    old=parent.load('D18')[0]
    assert not np.intersect1d(times,old['source_time']).size
    for yr in spec['years']:
        ix=np.flatnonzero(times.astype('datetime64[Y]').astype(int)+1970==yr)
        blocks=np.array([ix[s:s+9] for s in range(0,len(ix)-8,9)])[:spec['windows_per_year']]
        assert len(blocks)==162 and len(np.unique(blocks))==blocks.size
        x=np.stack([grid[b[:8]].reshape(8,16,5).transpose(1,0,2) for b in blocks])
        y=np.stack([grid[b[8],...,0].reshape(16) for b in blocks])
        save_block('D18',str(yr),dict(values=x,target=y,row_ids=times[blocks[:,7]].astype(str),
            point_ids=np.tile(np.arange(16),(len(x),1)),latitude=lat,longitude=lon,source_times=times[blocks]),
            dict(url=e.BASE,year=yr,source_manifest=rel(e.RAW/'source_manifest.json'),source_manifest_sha256=sha(e.RAW/'source_manifest.json'),
                 discarded_end_year_steps=int(len(ix)-blocks.size),prior_source_timestamp_overlap=0,
                 scope='New nonoverlapping dates at existing locations; temporal and spatial correlation remains.'))


def higgs():
    spec=read(CFG)['higgs'];start=spec['source_row_start'];stop=start+spec['blocks']*spec['block_rows']
    raw=RAW/'higgs';raw.mkdir(parents=True,exist_ok=True)
    dest=raw/'new_rows.csv';url=read(ROOT/'data/raw/domain_expansion_v5/higgs/source_manifest.json')['source_url']
    if not (raw/'receipt.json').exists():
        prefix=hashlib.sha256();temp=raw/'new_rows.download'
        with urllib.request.urlopen(url,timeout=120) as response, gzip.GzipFile(fileobj=response) as gz, temp.open('wb') as out:
            headers=dict(response.headers)
            for i in range(stop):
                line=gz.readline()
                if not line: raise EOFError(f'HIGGS ended at {i}')
                if i<start:prefix.update(line)
                else:out.write(line)
                if i%25000==0:print('HIGGS_READ',i,flush=True)
        assert prefix.hexdigest()==sha(ROOT/'data/raw/domain_expansion_v5/higgs/first100000.csv'), 'Official prefix bytes changed'
        temp.replace(dest)
        write(raw/'receipt.json',dict(url=url,source_row_range=[start,stop],new_csv_sha256=sha(dest),
            original_prefix_sha256=prefix.hexdigest(),http_headers=headers,full_archive_verified=False))
    assert sha(dest)==read(raw/'receipt.json')['new_csv_sha256']
    full=np.loadtxt(dest,delimiter=',');assert full.shape==(stop-start,29)
    old=parent.load('D23')[0];oldgroups=set(old['group_ids'].tolist());seen=set()
    for k in range(spec['blocks']):
        rows=full[k*15000:(k+1)*15000];low=rows[:,1:22];keep=[j for j in range(21) if j not in (8,12,16,20)]
        x,p=low[:,keep],low[:,[8,12,16,20]]
        sig=np.array([hashlib.sha256(np.r_[a,b].astype('<f8').tobytes()).hexdigest() for a,b in zip(x,p)])
        overlap=set(sig)&(oldgroups|seen)
        assert not overlap, 'Duplicated numeric event needs explicit exclusion before scoring'
        seen.update(sig)
        ids=np.array([f'original_row{i}' for i in range(start+k*15000,start+(k+1)*15000)])
        assert not set(ids)&set(old['row_ids'])
        save_block('D23',f'rows{start+k*15000}',dict(values=x,target=rows[:,0].astype(int),protected=p,row_ids=ids,group_ids=sig),
            dict(url=url,source_row_range=[start+k*15000,start+(k+1)*15000],raw_receipt=rel(raw/'receipt.json'),
                 raw_receipt_sha256=sha(raw/'receipt.json'),prior_numeric_record_overlap=0,prior_source_id_overlap=0,
                 scope='Disjoint consecutive source rows; not official last500000 test or population-random sample.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','pde','era5','higgs']);args=p.parse_args()
    if args.action!='freeze':check_frozen()
    globals()[args.action]()
