"""Normalize QIM capability sets; preserve existing candidate/prediction bytes.

Only lost detector records are recalculated. No new embedding or model training.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import independent_science_v1 as r
ADDENDUM=r.OUT/'serialization_addendum.json'


def prepare():
    r.check_runtime()
    if ADDENDUM.exists():
        a=r.read(ADDENDUM);assert a['code_sha256']==r.sha(Path(__file__))
        return a
    missing=[];saved={}
    for path in r.paths():
        did,block=path.parent.parent.name,path.parent.name
        for method in r.read(r.CFG)['methods']:
            for repeat in range(3):
                folder=r.OUT/'execution'/did/block/method/f'r{repeat}'
                if (folder/'record.json').exists():continue
                assert method=='QIM',('unexpected missing record',folder)
                for f in ('candidate.npz','prediction.npz','side.json'):
                    p=folder/f;assert p.exists(),p;saved[r.prep.rel(p)]=r.sha(p)
                missing.append([did,block,method,repeat])
    assert len(missing)==30,len(missing)
    a=dict(created=r.prep.stamp(),code_file=r.prep.rel(Path(__file__)),code_sha256=r.sha(Path(__file__)),
        parent_protocol_sha256=r.sha(r.OUT/'runtime_protocol.json'),jobs=missing,preserved_artifact_sha256=saved,
        reason='QIM capability.parameters is a Python set; the inherited generic JSON writer rejected it after candidate and prediction persistence.',
        actions='Convert capability sets to sorted lists; recover metadata from saved artifacts. Recompute detector results because the failed JSON write retained no null-trial records. Reuse candidate, side and task prediction bytes exactly.',
        new_embeddings=0,additional_negative_detector_calls=30*199*2,
        timing_boundary='Repaired record timings cover recovery only; original failed-record execution timing was not persisted. Not a full-campaign efficiency measurement.')
    r.write(ADDENDUM,a);return a


def recover(job):
    did,block,which,repeat=job;folder=r.OUT/'execution'/did/block/which/f'r{repeat}'
    if (folder/'record.json').exists():return r.one(*job)
    c=r.context(did,block);saved=dict(np.load(folder/'candidate.npz',allow_pickle=False));side=r.read(folder/'side.json')
    np.testing.assert_array_equal(saved['indices'],c['idx'])
    before={f:r.sha(folder/f) for f in ('candidate.npz','prediction.npz','side.json')}
    original_factory,original_save,original_write=r.method,np.savez_compressed,r.write
    def factory(d,b,m):
        assert (d,b,m)==(did,block,which)
        method=original_factory(d,b,m)
        def reuse_embed(x,key,payload):
            expected_key,expected_payload,_=r.credentials(did,which,repeat)
            assert key==expected_key and payload==expected_payload
            np.testing.assert_array_equal(x,c['matrix'])
            return c['rep'].encode(saved['values']).reshape(x.shape),side,dict(saved_candidate_reused=True,original_embedding_diagnostics_not_persisted=True)
        method.embed=reuse_embed
        return method
    def preserve_save(path,**arrays):
        path=Path(path)
        assert path.parent==folder and path.name in ('candidate.npz','prediction.npz')
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(arrays)
            for key,value in arrays.items():np.testing.assert_array_equal(value,z[key])
    def normalized_write(path,value):
        path=Path(path)
        clean=r.prep.parent.v2.clean(value)
        if path==folder/'side.json':
            assert clean==side;return
        if path==folder/'record.json':
            clean.update(serialization_addendum_sha256=r.sha(ADDENDUM),preserved_artifact_sha256=before,
                         embedding_action='saved_candidate_reused_no_new_embedding',
                         detector_action='lost_detector_records_recomputed_after_serialization_failure')
        r.prep.parent.v2.write(path,clean)
    try:
        r.method=factory;np.savez_compressed=preserve_save;r.write=normalized_write
        result=r.one(*job)
    finally:
        r.method=original_factory;np.savez_compressed=original_save;r.write=original_write
    assert all(r.sha(folder/f)==h for f,h in before.items())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    a=prepare()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(recover,j) for j in a['jobs']]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
    for path,h in a['preserved_artifact_sha256'].items():assert r.sha(ROOT/path)==h,path
    print('PRESERVED_ALL_90_EXISTING_ARTIFACT_FILES',flush=True)
