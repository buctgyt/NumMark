"""Frozen two-grid pilot and parameter sweep, with native saved artifacts."""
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
from watermark.benchmark.common import dump,sha256
from watermark.benchmark import scientific_grid as g
from watermark.benchmark.runner import derive,root_key
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation

OUT=ROOT/'results/rp1_scientific_grid_v1'
DESIGN=ROOT/'configs/rp1/scientific_grid_v1/design.json'
PROTOCOL=ROOT/'configs/rp1/scientific_grid_v1/protocol.json'
PHASES=['development','calibration','validation']

def read(path):return json.loads(Path(path).read_text())
def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load_model(did):
    with np.load(OUT/f'{did}_model.npz',allow_pickle=False) as z:return dict(z)
def task(did,values,original,labels,model):
    return g.evaluate_eurosat(values,labels,model) if did=='D06' else g.evaluate_pod(values,original,model)

def preflight():
    if PROTOCOL.exists():raise FileExistsError('Protocol already frozen')
    cfg=read(DESIGN);cfg['budgets']={};cfg['models']={};cfg['data']={}
    for did in cfg['datasets']:
        x,ids,labels=g.load_grid(did,'train')
        model=g.fit_eurosat(x,labels) if did=='D06' else g.fit_pod(x,cfg['pod_rank'])
        np.savez(OUT/f'{did}_model.npz',**model)
        base=cfg['eurosat_base_budget_DN'] if did=='D06' else float(model['training_rms'])*cfg['pde_base_budget_training_rms_fraction']
        cfg['budgets'][did]=[base*l for l in cfg['levels']]
        cfg['models'][did]=dict(path=str((OUT/f'{did}_model.npz').relative_to(ROOT)),sha256=sha256(OUT/f'{did}_model.npz'),
            training_ids=ids.tolist(),frozen_before_embedding=True)
        cfg['data'][did]={}
        for phase in ['train',*PHASES]:
            values,unit_ids,y=g.load_grid(did,phase)
            positions=g.tile_positions(unit_ids,values.shape[1:],cfg['tiles_per_sample'])
            cfg['data'][did][phase]=dict(shape=list(values.shape),dtype=str(values.dtype),ids=unit_ids.tolist(),
                array_sha256=array_sha(values),positions_sha256=array_sha(positions),
                supported_values=int(len(values)*cfg['tiles_per_sample']*64),support_fraction=cfg['tiles_per_sample']*64/np.prod(values.shape[1:]))
            metrics,arrays=task(did,values,values,y,model)
            dump(OUT/f'{did}_{phase}_baseline.json',metrics)
            np.savez(OUT/f'{did}_{phase}_baseline_arrays.npz',**arrays)
        train_ids=set(cfg['data'][did]['train']['ids'])
        for phase in PHASES:assert not train_ids&set(cfg['data'][did][phase]['ids'])
    cfg.update(identities={
        'QIM':dict(literature_id='N02',identity='existing-scalar-QIM-native-grid-repeated-dataset-message-v1',information_bits=64,coded_bits=240,
            original_access=False,adaptation='same legacy scalar quantizer/HMAC map/CRC/repetition; same local map across independent sample supports, mean code-score pooling'),
        'NearLossless-DWT':dict(literature_id='S10',identity='IGARSS-companion-Haar-native-grid-repeated-carrier-v1',information_bits=0,coded_bits=0,
            original_access=False,adaptation='historical simplified companion branch; one-level spatial Haar, uniform additive detail carrier, residual clipping, pooled correlation; not journal-paper exact reproduction')},
        tasks=dict(D06='frozen train-standardized L2 softmax classifier on 117 spectral/spatial summary features; marked test inputs, unchanged model',
            D07='frozen rank-8 POD; recover full velocity from every-other-row/every-other-column observations; score common unobserved positions against private original'),
        detector_unit='one whole phase dataset artifact; shared keyed local schedule/carrier repeated across its image/frame units; no per-file detection guarantee',
        sparse_artifact='native selected tiles plus public locations and immutable original dataset hash; full candidate reconstructed for task/quality; detector receives saved tiles only',
        partial_coverage=True,all_methods_on_eight_datasets=False,
        original_six_dataset_table='results/rp1_method_extension_v2/main_table_20methods_6datasets.csv',
        scientific_priority='Both EuroSAT and PDEBench evaluated in this pilot; no preferred-dataset decision inferred.')
    dump(PROTOCOL,cfg)
    files=[DESIGN,PROTOCOL,Path(__file__),ROOT/'scripts/rp1/prepare_scientific_grid_v1.py',
        ROOT/'src/watermark/benchmark/scientific_grid.py',ROOT/'src/watermark/benchmark/common.py',
        ROOT/'src/watermark/benchmark/methods.py',ROOT/'src/watermark/benchmark/detection_protocol.py',
        ROOT/'src/watermark/benchmark/runner.py',ROOT/'src/watermark/literature_v20.py']
    files+=list((ROOT/'SciWaterBench/owb').glob('*.py'))
    files += [ROOT/'src/watermark/payload.py']
    files+=list((ROOT/'data/processed/benchmark/scientific_grid_v1').glob('*.npz'))
    files+=list(OUT.glob('*_model.npz'))+list(OUT.glob('*_data.json'))
    lock=dict(files={str(p.relative_to(ROOT)):sha256(p) for p in files},
        previous_manifest_sha256=sha256(ROOT/'results/rp1_method_extension_v2/manifest.json'),
        priority_receipt_sha256=sha256(ROOT/'configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json'))
    dump(OUT/'execution_lock.json',lock)
    import scipy
    dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
    print('Frozen models/protocol',cfg['budgets'],flush=True)

def locked():
    for path,expected in read(OUT/'execution_lock.json')['files'].items():
        if sha256(ROOT/path)!=expected:raise ValueError('Frozen input/code changed: '+path)
    return read(PROTOCOL)

def keys(cfg,did,phase,repeat):
    root=root_key(cfg);label=f'grid-v1/{did}/{phase}/{repeat}'
    return derive(root,label+'/key'),derive(root,label+'/message')[:8],root,label

def null_trials(before,after,name,budget,payload,root,label,count):
    result=[]
    for i in range(count):
        key=derive(root,f'{label}/null/{i}')
        for input_name,prepared in [('unmarked',before),('marked',after)]:
            result.append(dict(family=i,input=input_name,key_sha256=hashlib.sha256(key).hexdigest(),
                **g.detect(prepared,name,key,budget,payload)))
    return result

def run_phase(phase,dataset=None):
    cfg=locked()
    for did in cfg['datasets']:
        if dataset and dataset!=did:continue
        original,ids,labels=g.load_grid(did,phase);positions=g.tile_positions(ids,original.shape[1:],cfg['tiles_per_sample'])
        original_tiles=g.gather(original,positions);model=load_model(did)
        baseline=read(OUT/f'{did}_{phase}_baseline.json')
        prepared_original={m:g.prepare_detection(original_tiles,m) for m in cfg['methods']}
        for repeat in range(cfg['repeats'][phase]):
            key,payload,root,label=keys(cfg,did,phase,repeat)
            for name in cfg['methods']:
                for level,budget in zip(cfg['levels'],cfg['budgets'][did]):
                    folder=OUT/phase/did/name/f'level{level}_r{repeat}'
                    if (folder/'record.json').exists():continue
                    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
                    tiles,diag=g.embed(original_tiles,name,key,payload,budget)
                    np.savez_compressed(folder/'candidate_tiles.npz',tiles=tiles,positions=positions,ids=ids)
                    with np.load(folder/'candidate_tiles.npz',allow_pickle=False) as z:
                        saved=z['tiles'];assert np.array_equal(z['positions'],positions) and np.array_equal(z['ids'],ids)
                    assert np.array_equal(saved,tiles) and saved.dtype==original.dtype
                    candidate=g.scatter(original,positions,saved)
                    # Scatter is the only write operation; independently verify sparse changes.
                    expected_delta=int(np.count_nonzero(saved!=original_tiles))
                    assert np.count_nonzero(candidate!=original)==expected_delta
                    quality=g.grid_quality(original,candidate,did)
                    assert quality['max_abs']<=budget+1e-12
                    metrics,arrays=task(did,candidate,original,labels,model)
                    if did=='D06':
                        with np.load(OUT/f'{did}_{phase}_baseline_arrays.npz') as z:
                            metrics['prediction_flip_fraction']=float(np.mean(arrays['predictions']!=z['predictions']))
                            metrics['probability_change_rmse']=float(np.sqrt(np.mean((arrays['probabilities']-z['probabilities'])**2)))
                    else:
                        with np.load(OUT/f'{did}_{phase}_baseline_arrays.npz') as z:
                            change=arrays['coefficients']-z['coefficients']
                        score=np.ones(model['basis'].shape[0],bool);score[model['observed']]=False
                        gram=model['basis'][score].T@model['basis'][score]
                        metrics['prediction_change_rmse']=float(np.sqrt(np.mean(np.sum((change@gram)*change,axis=1))/score.sum()))
                    np.savez_compressed(folder/'task_arrays.npz',**arrays)
                    prepared=g.prepare_detection(saved,name)
                    positive=g.detect(prepared,name,key,budget,payload)
                    control=g.detect(prepared_original[name],name,key,budget,payload)
                    r=dict(dataset=did,phase=phase,method=name,level=level,budget=budget,repeat=repeat,
                        status='evaluated',folder=str(folder.relative_to(OUT)),key_sha256=hashlib.sha256(key).hexdigest(),
                        message_hex=payload.hex() if name=='QIM' else None,information_bits=cfg['identities'][name]['information_bits'],
                        coded_bits=cfg['identities'][name]['coded_bits'],positive=positive,unmarked_control=control,
                        quality=quality,task=metrics,baseline=baseline,
                        task_delta={k:float(metrics[k]-baseline[k]) for k in baseline if isinstance(baseline[k],(int,float))},
                        support_fraction=cfg['data'][did][phase]['support_fraction'],support_values=int(original_tiles.size),
                        embedding=diag,original_access=False,side_information_bytes=0,
                        candidate_tiles_sha256=sha256(folder/'candidate_tiles.npz'),reconstructed_candidate_sha256=array_sha(candidate),
                        protected_values_preserved=True,task_before_detection=True)
                    if phase!='development':
                        trials=null_trials(prepared_original[name],prepared,name,budget,payload,root,label,cfg[phase+'_families'])
                        dump(folder/'null_trials.json',trials)
                        if phase=='validation':
                            threshold=read(OUT/'thresholds.json')[f'{did}/{name}/{level}']['threshold']
                            r['detection']=summarize_validation(positive,control,trials,threshold,cfg['target'],cfg['confidence'])
                    r['total_seconds']=time.monotonic()-start;dump(folder/'record.json',r)
                    print(did,phase,name,level,repeat,'seconds',round(r['total_seconds'],2),flush=True)

def records(phase):return [read(p) for p in sorted((OUT/phase).glob('*/*/*/record.json'))]

def calibrate():
    cfg=locked();rows=records('calibration');thresholds={}
    for did in cfg['datasets']:
        for name in cfg['methods']:
            for level in cfg['levels']:
                group=[r for r in rows if (r['dataset'],r['method'],r['level'])==(did,name,level)]
                assert len(group)==cfg['repeats']['calibration']
                full=[dict(r,null_trials=read(OUT/r['folder']/'null_trials.json')) for r in group]
                thresholds[f'{did}/{name}/{level}']=dict(threshold=freeze_threshold(full),
                    calibration_artifacts=3,negative_families=297,positive_scores_used=False)
    if (OUT/'thresholds.json').exists():assert read(OUT/'thresholds.json')==thresholds
    else:dump(OUT/'thresholds.json',thresholds)
    dump(OUT/'threshold_lock.json',dict(sha256=sha256(OUT/'thresholds.json')))
    print('Frozen',len(thresholds),'thresholds',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','development','calibration','freeze','validation']);p.add_argument('--dataset',choices=['D06','D07']);args=p.parse_args()
    if args.stage=='preflight':preflight()
    elif args.stage=='freeze':calibrate()
    else:run_phase(args.stage,args.dataset)
