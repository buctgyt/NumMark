"""Pre-score integrity correction: match historical PDE frames and remove duplicate HIGGS inputs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import prepare_independent_science_v1 as p


def freeze():
    p.check_frozen()
    path=p.OUT/'preparation_addendum.json'
    old=p.read(ROOT/'configs/rp1/scientific_grid_v1/design.json')
    receipt=dict(reason='Pre-scoring guards stopped PDE frame mismatch and HIGGS duplicated numeric events. No new task scores or embeddings existed.',
        pde_frame_indices=old['pde_frame_indices'],pde_original_plan_field_superseded='design.pde.frame_indices only',
        higgs_deduplication='Exclude any full model-input hash already in historical prepared data; then retain first new occurrence in source-row order across all three new blocks. No label/performance filtering or replacement rows.',
        code_file=p.rel(Path(__file__)),code_sha256=p.sha(Path(__file__)),design_sha256=p.sha(p.CFG),
        old_frame_configuration_sha256=p.sha(ROOT/'configs/rp1/scientific_grid_v1/design.json'),
        source_rows_remain=[100000,145000],changes='Input integrity and matching source frame position only; frozen methods, models and thresholds unchanged.')
    if path.exists():assert p.read(path)==receipt
    else:p.write(path,receipt)


def pde():
    import h5py
    frames=p.read(p.OUT/'preparation_addendum.json')['pde_frame_indices']
    meta=p.read(ROOT/'results/rp1_scientific_precheck_v1/pde_metadata.json')
    oldids=set(p.parent.load('D07')[0]['row_ids'].tolist())
    def one(fi):
        folder=p.DATA/'D07'/f'file{fi}'
        if (folder/'receipt.json').exists():
            assert p.sha(folder/'prepared.npz')==p.read(folder/'receipt.json')['prepared_sha256'];return
        f=next(z['dataFile'] for z in meta['data']['latestVersion']['files'] if z['dataFile']['filename']==f'ns_incom_inhom_2d_512-{fi}.h5')
        remote=p.Remote(f"https://darus.uni-stuttgart.de/api/access/datafile/{f['id']}",f['filesize'],p.RAW/'pde'/f'file{fi}',max_bytes=160*1024**2)
        values,times,ids=[],[],[]
        with h5py.File(remote,'r') as h:
            for tr in range(4):
                v=h['velocity'][tr,frames[0]:frames[-1]+1]
                values.append(v[:,::8,::8,:].transpose(1,2,0,3).reshape(4096,8,2))
                times.append(h['t'][tr,frames[0]:frames[-1]+1]);ids.append(f'file{fi}/trajectory{tr}')
                print('PDE_READ',fi,tr,flush=True)
        x=np.stack(values)
        assert x.shape==(4,4096,8,2) and np.isfinite(x).all() and not set(ids)&oldids
        with np.load(p.parent.directory('D07')/'model.npz') as model:score=model['score']
        y=x.transpose(0,2,1,3).reshape(4,8,8192)[:,:,score]
        p.save_block('D07',f'file{fi}',dict(values=x,target=y,row_ids=np.array(ids),time=np.stack(times)),
            dict(url=remote.url,filename=f['filename'],published_checksum=f.get('checksum'),full_checksum_verified=False,
                 frame_indices=frames,trajectory_indices=list(range(4)),spatial_stride=8,ranges=remote.ranges,
                 downloaded_bytes=remote.fetched,license='CC BY 4.0',prior_row_id_overlap=0,
                 preparation_addendum_sha256=p.sha(p.OUT/'preparation_addendum.json')))
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,[4,5,6,7]))


def higgs():
    raw=p.RAW/'higgs';dest=raw/'new_rows.csv'
    assert p.sha(dest)==p.read(raw/'receipt.json')['new_csv_sha256']
    full=np.loadtxt(dest,delimiter=',');assert full.shape==(45000,29)
    old=p.parent.load('D23')[0];oldgroups=set(old['group_ids'].tolist());seen=set();exclusions=[]
    keepcols=[j for j in range(21) if j not in (8,12,16,20)]
    for k in range(3):
        rows=full[k*15000:(k+1)*15000];low=rows[:,1:22];x,protected=low[:,keepcols],low[:,[8,12,16,20]]
        sig=np.array([hashlib.sha256(np.r_[a,b].astype('<f8').tobytes()).hexdigest() for a,b in zip(x,protected)])
        keep=[];local=set();removed=[]
        for j,s in enumerate(sig):
            reason='historical_input_duplicate' if s in oldgroups else 'earlier_new_block_duplicate' if s in seen else 'within_block_duplicate' if s in local else None
            if reason:removed.append(dict(source_row=100000+k*15000+j,reason=reason,model_input_sha256=s))
            else:keep.append(j);local.add(s)
        seen.update(local);exclusions.extend(removed);keep=np.array(keep)
        ids=np.array([f'original_row{100000+k*15000+j}' for j in keep])
        assert not set(ids)&set(old['row_ids']) and not set(sig[keep])&oldgroups and len(keep)>1927
        p.save_block('D23',f'rows{100000+k*15000}',dict(values=x[keep],target=rows[keep,0].astype(int),protected=protected[keep],row_ids=ids,group_ids=sig[keep]),
            dict(url=p.read(raw/'receipt.json')['url'],source_row_range=[100000+k*15000,100000+(k+1)*15000],
                 raw_receipt=p.rel(raw/'receipt.json'),raw_receipt_sha256=p.sha(raw/'receipt.json'),
                 excluded_rows=removed,prior_numeric_record_overlap=0,prior_source_id_overlap=0,
                 preparation_addendum_sha256=p.sha(p.OUT/'preparation_addendum.json'),
                 scope='All unique inputs in fixed consecutive source-row ranges; no replacement or score filtering.'))
    p.write(p.OUT/'higgs_duplicate_exclusions.json',dict(excluded=exclusions,total=len(exclusions),remaining=45000-len(exclusions)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','pde','higgs']);args=parser.parse_args()
    freeze()
    if args.action!='freeze':globals()[args.action]()
