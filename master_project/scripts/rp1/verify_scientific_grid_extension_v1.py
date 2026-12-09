"""Replay saved native candidates, tasks, constraints, and all null-key calls."""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v1 as run
import scientific_grid_v1 as parent
from verify_scientific_grid_v1 import equal
from watermark.benchmark import scientific_grid as g
from watermark.benchmark import scientific_grid_extension as e
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation


def verify(did):
    cfg=run.locked();out=run.OUT;cases=calls=0;cal=[]
    thresholds=run.read(out/'thresholds.json')
    assert sha256(out/'thresholds.json')==run.read(out/'threshold_lock.json')['sha256']
    model=parent.load_model(did)
    for phase in run.PHASES:
        original,ids,labels=g.load_grid(did,phase);positions=g.tile_positions(ids,original.shape[1:],cfg['tiles_per_sample'])
        assert parent.array_sha(original)==cfg['data'][did][phase]['array_sha256']
        assert parent.array_sha(positions)==cfg['data'][did][phase]['positions_sha256']
        ot=g.gather(original,positions)
        baseline,base_arrays=parent.task(did,original,original,labels,model)
        equal(baseline,run.read(parent.OUT/f'{did}_{phase}_baseline.json'))
        with np.load(parent.OUT/f'{did}_{phase}_baseline_arrays.npz') as z:
            for k in base_arrays:np.testing.assert_allclose(z[k],base_arrays[k],rtol=1e-10,atol=1e-12)
        for r in [run.read(p) for p in sorted((out/phase/did).glob('*/*/record.json'))]:
            name=r['method'];budget=r['budget'];folder=out/r['folder']
            key,payload,root,label=parent.keys(cfg,did,phase,r['repeat'])
            replay,side,diag=e.embed(ot,name,key,payload,budget,positions,cfg['settings'][did])
            equal(side,run.read(folder/'side.json'));equal(diag,r['embedding'])
            with np.load(folder/'candidate_tiles.npz',allow_pickle=False) as z:
                saved=z['tiles'];assert np.array_equal(saved,replay) and saved.dtype==original.dtype
                assert np.array_equal(z['positions'],positions) and np.array_equal(z['ids'],ids)
            assert sha256(folder/'candidate_tiles.npz')==r['candidate_tiles_sha256']
            assert sha256(folder/'side.json')==r['side_sha256']
            if name=='WATERMILL':assert np.all((saved.astype(float)-ot).sum((2,3))==0)
            if name=='Ontology-guided':assert np.array_equal(np.sign(saved),np.sign(ot))
            candidate=g.scatter(original,positions,saved)
            assert np.count_nonzero(candidate!=original)==r['actual_changed_values']==np.count_nonzero(saved!=ot)
            assert parent.array_sha(candidate)==r['reconstructed_candidate_sha256']
            quality=g.grid_quality(original,candidate,did);equal(quality,r['quality']);assert quality['max_abs']<=budget+1e-12
            metrics,arrays=run.task_with_change(did,candidate,original,labels,model,base_arrays)
            equal(metrics,r['task']);equal(baseline,r['baseline'])
            equal({k:float(metrics[k]-baseline[k]) for k in baseline if isinstance(baseline[k],(int,float))},r['task_delta'])
            with np.load(folder/'task_arrays.npz') as z:
                assert set(z.files)==set(arrays)
                for k in arrays:np.testing.assert_allclose(z[k],arrays[k],rtol=1e-10,atol=1e-12)
            before=e.prepare(ot,ot,name,side,positions);after=e.prepare(saved,ot,name,side,positions)
            positive=e.detect(after,name,key,budget,payload);control=e.detect(before,name,key,budget,payload)
            equal(positive,r['positive']);equal(control,r['unmarked_control'])
            if phase!='development':
                trials=run.null_trials(before,after,name,budget,payload,root,label,cfg[phase+'_families'])
                equal(trials,run.read(folder/'null_trials.json'));calls+=len(trials)
                if phase=='calibration':cal.append(dict(r,null_trials=trials))
                else:
                    threshold=thresholds[f'{did}/{name}/{r["level"]}']['threshold']
                    equal(summarize_validation(positive,control,trials,threshold,cfg['target'],cfg['confidence']),r['detection'])
            cases+=1
            print('replayed',did,phase,name,r['level'],r['repeat'],flush=True)
    assert cases==112 and calls==28608
    for name in cfg['methods']:
        for level in cfg['levels']:
            rs=[r for r in cal if r['method']==name and r['level']==level]
            assert len(rs)==3
            assert freeze_threshold(rs)==thresholds[f'{did}/{name}/{level}']['threshold']
    preserved=run.read(out/'parent_preservation.json')
    for path,expected in preserved.items():assert sha256(ROOT/path)==expected,path
    result=dict(passed=True,records_replayed=cases,tasks_replayed=cases,null_calls_replayed=calls,
        native_candidates_exact=True,constraints_checked=True,parent_files_unchanged=len(preserved),
        model_refit='Already verified in frozen parent; exact model/input hashes rechecked; no retraining in expansion')
    dump(out/f'{did}_verification.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['D06','D07']);verify(p.parse_args().dataset)
