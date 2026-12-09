"""Recompute embeddings, task outputs and every negative-key trial."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/rp1'),str(ROOT/'src')]
import scientific_grid_v1 as run
from watermark.benchmark import scientific_grid as g
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation

def equal(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b),(set(a),set(b))
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif isinstance(a,(float,np.floating)):assert np.isclose(a,b,atol=1e-12,rtol=1e-10),(a,b)
    else:assert a==b,(a,b)

def verify(did):
    cfg=run.locked();out=run.OUT;cases=0;calls=0;task_count=0
    assert sha256(out/'thresholds.json')==run.read(out/'threshold_lock.json')['sha256']
    model=run.load_model(did);thresholds=run.read(out/'thresholds.json')
    # Independently refit only from the declared training partition.
    train,train_ids,train_labels=g.load_grid(did,'train')
    refit=g.fit_eurosat(train,train_labels) if did=='D06' else g.fit_pod(train,cfg['pod_rank'])
    for k in model:assert np.allclose(model[k],refit[k],rtol=1e-10,atol=1e-12),k
    del train,refit
    cal=[]
    for phase in run.PHASES:
        original,ids,labels=g.load_grid(did,phase);positions=g.tile_positions(ids,original.shape[1:],cfg['tiles_per_sample'])
        ot=g.gather(original,positions);prepared_original={m:g.prepare_detection(ot,m) for m in cfg['methods']}
        assert run.array_sha(original)==cfg['data'][did][phase]['array_sha256']
        before,baseline_arrays=run.task(did,original,original,labels,model)
        equal(before,run.read(out/f'{did}_{phase}_baseline.json'))
        for r in [r for r in run.records(phase) if r['dataset']==did]:
            folder=out/r['folder'];name=r['method'];budget=r['budget'];key,payload,root,label=run.keys(cfg,did,phase,r['repeat'])
            proposal,diag=g.embed(ot,name,key,payload,budget)
            with np.load(folder/'candidate_tiles.npz') as z:
                saved=z['tiles'];assert np.array_equal(saved,proposal) and saved.dtype==original.dtype
                assert np.array_equal(z['positions'],positions) and np.array_equal(z['ids'],ids)
            assert sha256(folder/'candidate_tiles.npz')==r['candidate_tiles_sha256']
            candidate=g.scatter(original,positions,saved)
            assert np.count_nonzero(candidate!=original)==np.count_nonzero(saved!=ot)
            assert run.array_sha(candidate)==r['reconstructed_candidate_sha256']
            equal(g.grid_quality(original,candidate,did),r['quality']);equal(diag,r['embedding'])
            metrics,arrays=run.task(did,candidate,original,labels,model)
            if did=='D06':
                metrics['prediction_flip_fraction']=float(np.mean(arrays['predictions']!=baseline_arrays['predictions']))
                metrics['probability_change_rmse']=float(np.sqrt(np.mean((arrays['probabilities']-baseline_arrays['probabilities'])**2)))
            else:
                change=arrays['coefficients']-baseline_arrays['coefficients'];mask=np.ones(model['basis'].shape[0],bool);mask[model['observed']]=False
                gram=model['basis'][mask].T@model['basis'][mask]
                metrics['prediction_change_rmse']=float(np.sqrt(np.mean(np.sum((change@gram)*change,axis=1))/mask.sum()))
            equal(metrics,r['task'])
            with np.load(folder/'task_arrays.npz') as z:
                assert set(z.files)==set(arrays)
                for k in arrays:assert np.allclose(z[k],arrays[k],rtol=1e-10,atol=1e-12),k
            task_count+=1;prepared=g.prepare_detection(saved,name)
            positive=g.detect(prepared,name,key,budget,payload);control=g.detect(prepared_original[name],name,key,budget,payload)
            equal(positive,r['positive']);equal(control,r['unmarked_control'])
            if phase!='development':
                trials=run.null_trials(prepared_original[name],prepared,name,budget,payload,root,label,cfg[phase+'_families'])
                equal(trials,run.read(folder/'null_trials.json'));calls+=len(trials)
                if phase=='calibration':cal.append(dict(r,null_trials=trials))
                else:equal(summarize_validation(positive,control,trials,thresholds[f"{did}/{name}/{r['level']}"]['threshold'],cfg['target'],cfg['confidence']),r['detection'])
            cases+=1;print('Verified',did,phase,name,r['level'],r['repeat'],flush=True)
    for name in cfg['methods']:
        for level in cfg['levels']:
            rows=[r for r in cal if r['method']==name and r['level']==level]
            assert len(rows)==3
            assert freeze_threshold(rows)==thresholds[f'{did}/{name}/{level}']['threshold']
    assert cases==56
    dump(out/f'{did}_verification.json',dict(passed=True,cases=cases,task_outputs_recomputed=task_count,
        negative_detector_calls_replayed=calls,all_embeddings_exact=True,models_refit_from_training_only=True,
        complete_calibration_recomputed=True,all_saved_task_arrays_recomputed=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['D06','D07']);args=p.parse_args();verify(args.dataset)
