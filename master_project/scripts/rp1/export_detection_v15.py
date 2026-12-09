"""Reconstruct a native pair without modifying frozen runs or their records."""
import argparse
from pathlib import Path
import detection_audit_v15 as v
import numpy as np


def main(method,site,setting,phase,index,device,destination):
    v.check_frozen()
    folder=v.OUT/'runs'/method/f'site{site}'/setting/phase/f'r{index:04d}'
    saved=v.g.read(folder/'result.json')
    destination=Path(destination).resolve()
    if destination==v.OUT or v.OUT in destination.parents:
        raise ValueError('Export outside the frozen result directory')
    if destination.exists():
        raise FileExistsError(destination)
    capture=[]
    original=v.native_readback
    def exporting_readback(uq,mq,target,retain):
        u,m,metadata=original(uq,mq,target,retain)
        if all(metadata[k]==saved[k] for k in ['unmarked_array_sha256','marked_array_sha256']):
            capture.append((u.copy(),m.copy()))
        return u,m,metadata
    # This wrapper captures arrays after the unchanged native readback. It does
    # not alter embedding, detection, retention, or any saved experiment record.
    v.native_readback=exporting_readback
    try:
        rebuilt=v.Engine(method,device).trial(site,setting,phase,index,persist=False)
    finally:
        v.native_readback=original
    assert len(capture)==1
    for name,value in rebuilt.items():
        if name not in ['native_retained','native_file_sha256']:
            assert value==saved[name],name
    destination.mkdir(parents=True)
    np.savez_compressed(destination/'native.npz',unmarked=capture[0][0],marked=capture[0][1])
    v.g.dump(destination/'replay.json',dict(status='VERIFIED',source_result=str((folder/'result.json').relative_to(v.g.ROOT)),
        source_result_sha256=v.g.sha(folder/'result.json'),protocol_sha256=v.g.sha(v.CFG),native_file_sha256=v.g.sha(destination/'native.npz'),
        unmarked_array_sha256=saved['unmarked_array_sha256'],marked_array_sha256=saved['marked_array_sha256']))
    print(destination/'native.npz',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--site',type=int,required=True)
    p.add_argument('--setting',required=True);p.add_argument('--phase',choices=['cal','test'],default='test');p.add_argument('--index',type=int,required=True)
    p.add_argument('--device',default='cuda:1');p.add_argument('--destination',required=True)
    args=p.parse_args();main(args.method,args.site,args.setting,args.phase,args.index,args.device,args.destination)
