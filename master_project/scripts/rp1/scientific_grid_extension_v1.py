"""Expand the frozen two-grid experiment by four transparently adapted methods."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import platform
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_v1 as parent
from watermark.benchmark import scientific_grid as g
from watermark.benchmark import scientific_grid_extension as e
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
from watermark.benchmark.runner import derive
OUT=ROOT/'results/rp1_scientific_grid_extension_v1'
PROTOCOL=ROOT/'configs/rp1/scientific_grid_extension_v1/protocol.json'
read=parent.read
PHASES=parent.PHASES


def preflight():
    if PROTOCOL.exists():raise FileExistsError('Already frozen')
    PROTOCOL.parent.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    cfg=parent.locked();cfg['version']='scientific-grid-extension-v1'
    cfg['methods']=e.METHODS;cfg['identities']=e.IDENTITIES;cfg['settings']={}
    cfg['parent_manifest_sha256']=sha256(parent.OUT/'manifest.json')
    assert cfg['parent_manifest_sha256']=='f2fe1f11d7e044bd77e4073172f1b5e6fd78910248dc11174e97b18aa82900d6'
    cfg['scope']='Six methods on two grids, four budgets; four new adapters plus immutable two-method pilot. Not all 20 methods on eight datasets.'
    cfg['parameter_policy']='All four levels retained. New settings fixed from training storage/scales only, before development. No validation tuning.'
    cfg['sparse_artifact']='Native selected tiles and public locations/IDs; full candidates reconstructed from immutable input for task evaluation. Detector Original and side requirements are method-specific.'
    cfg['shared_support']='Same 64 public tiles per unit; actual changed values and actual data RMSE can differ between methods.'
    for did in cfg['datasets']:
        train,_,_=g.load_grid(did,'train')
        step=1. if did=='D06' else cfg['budgets'][did][0]/2
        lo=train.min(axis=(0,1,2)).astype(float);hi=train.max(axis=(0,1,2)).astype(float)
        circles=np.maximum(101,np.floor(hi/step)-np.floor(lo/step)+2*cfg['budgets'][did][-1]/step+1).astype(int)
        cfg['settings'][did]=dict(ontology_step=step,ontology_circles=circles.tolist(),
            ontology_relations='sign/zero; no domain-defined event or usability threshold',
            ontology_max_iterations=64,tabular_cells_per_unit=256,tabular_bins=500,watermill_max_pairs_per_tile=4,
            dem_information_bits=16,dem_rms_fraction=.5)
    dump(PROTOCOL,cfg)
    files=dict(read(parent.OUT/'execution_lock.json')['files'])
    files.update({str(p.relative_to(ROOT)):sha256(p) for p in [PROTOCOL,Path(__file__),
        ROOT/'src/watermark/benchmark/scientific_grid_extension.py',ROOT/'scripts/rp1/tabularmark_v3.py',
        ROOT/'src/watermark/literature_v11.py',ROOT/'src/watermark/literature_v12.py',
        parent.OUT/'manifest.json',parent.OUT/'main_table.json',parent.OUT/'thresholds.json']})
    for p in parent.OUT.glob('*baseline*'):files[str(p.relative_to(ROOT))]=sha256(p)
    dump(OUT/'execution_lock.json',dict(files=files))
    # Preserve the entire previous evidence directory, including its final audit.
    dump(OUT/'parent_preservation.json',{str(p.relative_to(ROOT)):sha256(p) for p in sorted(parent.OUT.rglob('*')) if p.is_file()})
    import scipy
    dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
    print('Frozen four new methods on both datasets',flush=True)


def locked():
    for path,expected in read(OUT/'execution_lock.json')['files'].items():
        if sha256(ROOT/path)!=expected:raise ValueError('Frozen file changed: '+path)
    return read(PROTOCOL)


def null_trials(before,after,name,budget,payload,root,label,count):
    rows=[]
    for i in range(count):
        key=derive(root,f'{label}/null/{i}')
        for source,prepared in [('unmarked',before),('marked',after)]:
            rows.append(dict(family=i,input=source,key_sha256=hashlib.sha256(key).hexdigest(),
                **e.detect(prepared,name,key,budget,payload)))
    return rows


def task_with_change(did,candidate,original,labels,model,baseline_arrays):
    metrics,arrays=parent.task(did,candidate,original,labels,model)
    if did=='D06':
        metrics['prediction_flip_fraction']=float(np.mean(arrays['predictions']!=baseline_arrays['predictions']))
        metrics['probability_change_rmse']=float(np.sqrt(np.mean((arrays['probabilities']-baseline_arrays['probabilities'])**2)))
    else:
        change=arrays['coefficients']-baseline_arrays['coefficients'];mask=np.ones(model['basis'].shape[0],bool);mask[model['observed']]=False
        gram=model['basis'][mask].T@model['basis'][mask]
        metrics['prediction_change_rmse']=float(np.sqrt(np.mean(np.sum((change@gram)*change,axis=1))/mask.sum()))
    return metrics,arrays


def run_phase(phase,dataset=None):
    cfg=locked()
    if phase=='validation':assert sha256(OUT/'thresholds.json')==read(OUT/'threshold_lock.json')['sha256']
    for did in cfg['datasets']:
        if dataset and did!=dataset:continue
        original,ids,labels=g.load_grid(did,phase);positions=g.tile_positions(ids,original.shape[1:],cfg['tiles_per_sample'])
        assert parent.array_sha(original)==cfg['data'][did][phase]['array_sha256']
        ot=g.gather(original,positions);model=parent.load_model(did)
        baseline=read(parent.OUT/f'{did}_{phase}_baseline.json')
        with np.load(parent.OUT/f'{did}_{phase}_baseline_arrays.npz') as z:base_arrays=dict(z)
        for repeat in range(cfg['repeats'][phase]):
            key,payload,root,label=parent.keys(cfg,did,phase,repeat)
            for name in cfg['methods']:
                for level,budget in zip(cfg['levels'],cfg['budgets'][did]):
                    folder=OUT/phase/did/name/f'level{level}_r{repeat}'
                    if (folder/'record.json').exists():continue
                    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
                    tiles,side,diag=e.embed(ot,name,key,payload,budget,positions,cfg['settings'][did])
                    embedding_seconds=time.monotonic()-start
                    np.savez_compressed(folder/'candidate_tiles.npz',tiles=tiles,positions=positions,ids=ids)
                    dump(folder/'side.json',side)
                    with np.load(folder/'candidate_tiles.npz',allow_pickle=False) as z:
                        saved=z['tiles'];assert np.array_equal(saved,tiles) and saved.dtype==original.dtype
                        assert np.array_equal(z['positions'],positions) and np.array_equal(z['ids'],ids)
                    side=read(folder/'side.json');candidate=g.scatter(original,positions,saved)
                    assert np.count_nonzero(candidate!=original)==np.count_nonzero(saved!=ot)
                    quality=g.grid_quality(original,candidate,did);assert quality['max_abs']<=budget+1e-12
                    metrics,arrays=task_with_change(did,candidate,original,labels,model,base_arrays)
                    np.savez_compressed(folder/'task_arrays.npz',**arrays)
                    detector_start=time.monotonic()
                    before=e.prepare(ot,ot,name,side,positions);after=e.prepare(saved,ot,name,side,positions)
                    positive=e.detect(after,name,key,budget,payload);control=e.detect(before,name,key,budget,payload)
                    detection_seconds=time.monotonic()-detector_start
                    identity=cfg['identities'][name];original_bytes=ot.nbytes if identity['original_access'] else 0
                    r=dict(dataset=did,phase=phase,method=name,level=level,budget=budget,repeat=repeat,status='evaluated',
                        folder=str(folder.relative_to(OUT)),key_sha256=hashlib.sha256(key).hexdigest(),
                        message_hex=(payload[:2] if name=='DEM-DCT' else payload).hex() if identity['information_bits'] else None,
                        information_bits=identity['information_bits'],coded_bits=identity['coded_bits'],
                        positive=positive,unmarked_control=control,quality=quality,task=metrics,baseline=baseline,
                        task_delta={k:float(metrics[k]-baseline[k]) for k in baseline if isinstance(baseline[k],(int,float))},
                        support_fraction=cfg['data'][did][phase]['support_fraction'],support_values=int(ot.size),
                        actual_changed_values=int(np.count_nonzero(saved!=ot)),embedding=diag,
                        original_access=identity['original_access'],original_reference_bytes=original_bytes,
                        side_information_bytes=(folder/'side.json').stat().st_size if side else 0,
                        candidate_tiles_sha256=sha256(folder/'candidate_tiles.npz'),side_sha256=sha256(folder/'side.json'),
                        reconstructed_candidate_sha256=parent.array_sha(candidate),protected_values_preserved=True,
                        task_before_detection=True,embedding_seconds=embedding_seconds,detection_seconds=detection_seconds)
                    if phase!='development':
                        trials=null_trials(before,after,name,budget,payload,root,label,cfg[phase+'_families'])
                        dump(folder/'null_trials.json',trials)
                        if phase=='validation':
                            threshold=read(OUT/'thresholds.json')[f'{did}/{name}/{level}']['threshold']
                            r['detection']=summarize_validation(positive,control,trials,threshold,cfg['target'],cfg['confidence'])
                    r['total_seconds']=time.monotonic()-start;dump(folder/'record.json',r)
                    print(did,phase,name,level,repeat,'s',round(r['total_seconds'],2),flush=True)


def records(phase):return [read(p) for p in sorted((OUT/phase).glob('*/*/*/record.json'))]


def calibrate():
    cfg=locked();rows=records('calibration');thresholds={}
    for did in cfg['datasets']:
        for name in cfg['methods']:
            for level in cfg['levels']:
                rs=[r for r in rows if (r['dataset'],r['method'],r['level'])==(did,name,level)]
                assert len(rs)==3
                full=[dict(r,null_trials=read(OUT/r['folder']/'null_trials.json')) for r in rs]
                thresholds[f'{did}/{name}/{level}']=dict(threshold=freeze_threshold(full),
                    calibration_artifacts=3,negative_families=297,positive_scores_used=False)
    if (OUT/'thresholds.json').exists():assert read(OUT/'thresholds.json')==thresholds
    else:dump(OUT/'thresholds.json',thresholds)
    dump(OUT/'threshold_lock.json',dict(sha256=sha256(OUT/'thresholds.json')))
    print('Frozen',len(thresholds),'thresholds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight',*PHASES,'freeze']);p.add_argument('--dataset',choices=['D06','D07']);args=p.parse_args()
    if args.stage=='preflight':preflight()
    elif args.stage=='freeze':calibrate()
    else:run_phase(args.stage,args.dataset)
