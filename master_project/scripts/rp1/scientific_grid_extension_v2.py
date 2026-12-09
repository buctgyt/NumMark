"""Spatial expansion, aligned temporal panel, and development-matched RMSE."""
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_v1 as base
import scientific_grid_extension_v1 as previous
from watermark.benchmark import scientific_grid as g
from watermark.benchmark import scientific_grid_extension as first
from watermark.benchmark import scientific_grid_extension2 as e
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
from watermark.benchmark.runner import derive
OUT=ROOT/'results/rp1_scientific_grid_extension_v2'
PROTOCOL=ROOT/'configs/rp1/scientific_grid_extension_v2/protocol.json'
read=base.read;PHASES=base.PHASES


def keys(cfg,exp,phase,repeat):
    tag='rmse-match-v2/'+phase if exp.get('matched') else phase
    return base.keys(cfg,exp['dataset'],tag,repeat)


def preflight():
    if PROTOCOL.exists():raise FileExistsError('Frozen protocol exists')
    OUT.mkdir(parents=True,exist_ok=True);PROTOCOL.parent.mkdir(parents=True,exist_ok=True)
    cfg=base.locked();previous.locked();cfg['version']='scientific-grid-extension-v2'
    cfg['identities'].update(first.IDENTITIES);cfg['identities'].update(e.IDENTITIES)
    for name,identity in cfg['identities'].items():
        identity.setdefault('group','presence / no Original' if not identity['information_bits'] else '64-bit message / no Original')
    cfg['experiments']={
        'E06':dict(dataset='D06',support='spatial',methods=['AK','NSHGW','GAHSW','PKF'],levels=[1,2,4,8],budgets=cfg['budgets']['D06'],settings={}),
        'T07':dict(dataset='D07',support='temporal',methods=['QIM','NearLossless-DWT','RCV','Dataset-DWT'],levels=[1,2,4,8],budgets=cfg['budgets']['D07'],settings=dict(analysis_scale=cfg['budgets']['D07'][0]/2)),
    }
    # Metadata/source evidence corrects the previous overly conservative audit.
    precheck=[]
    for phase in ['train',*PHASES]:
        path=ROOT/f'data/processed/benchmark/scientific_grid_v1/D07_{phase}.npz'
        with np.load(path) as z:
            frame=z['frame_indices'];times=z['time'];shape=list(z['values'].shape)
            assert len(frame)==8 and np.all(np.diff(frame)==1)
            delta=np.diff(times,axis=-1);assert np.allclose(delta,.005,rtol=0,atol=1e-7)
            precheck.append(dict(phase=phase,shape=shape,frame_indices=frame.tolist(),minimum_dt=float(delta.min()),maximum_dt=float(delta.max()),
                sha256=sha256(path),required_window=8,source_wrapper_registered_window=8,frames_sufficient=True))
    dump(OUT/'temporal_precheck.json',dict(status='eight_frames_sufficient_no_download_needed',records=precheck,
        correction='Previous audit asserted longer windows; actual frozen coverage4 configurations already specify window_length8. Remaining work is coordinate/time interface and native float arithmetic.',
        support_change='Trajectory-stable64 tiles; QIM and spatial DWT rerun on identical support; old per-frame support not mixed into temporal ranking'))
    for did in ['D06','D07']:
        ceiling=cfg['budgets'][did][-1]
        exp=dict(dataset=did,support='spatial',methods=['QIM','WATERMILL'],levels=[8],budgets=[ceiling],settings={},matched=True)
        x,ids,_=g.load_grid(did,'development');p=e.positions(ids,x.shape[1:],'spatial');ot=g.gather(x,p)
        key,payload,_,_=keys(cfg,exp,'development',0)
        water,_,_=first.embed(ot,'WATERMILL',key,payload,ceiling,p,{})
        rms=lambda y:float(np.sqrt(np.sum((y.astype(float)-ot.astype(float))**2)/x.size))
        target=rms(water);candidates=[]
        for strength in np.linspace(ceiling/64,ceiling,64):
            y,_=g.embed(ot,'QIM',key,payload,float(strength));actual=rms(y)
            candidates.append(dict(strength=float(strength),development_rmse=actual,relative_gap=abs(actual-target)/target))
        chosen=min(candidates,key=lambda a:(a['relative_gap'],a['strength']))
        exp['settings']['strengths']={'QIM':chosen['strength'],'WATERMILL':ceiling}
        exp['selection']=dict(target_method='WATERMILL',target_development_rmse=target,candidates=candidates,selected=chosen,
            selection_data='development only; task labels/scores and calibration/validation scores unused',
            fresh_key_namespace='rmse-match-v2',validation_relative_rmse_gap_target=.1,
            equal_message_bits=64,side_information_conditions_still_differ=True)
        cfg['experiments']['M'+did[1:]]=exp
    for eid,exp in cfg['experiments'].items():
        exp['support_hashes']={}
        for phase in PHASES:
            x,ids,_=g.load_grid(exp['dataset'],phase);p=e.positions(ids,x.shape[1:],exp['support'])
            exp['support_hashes'][phase]=base.array_sha(p)
    cfg['parameter_policy']='Four original budgets; all adapter choices frozen before runs. Matched QIM strength chosen from64 predeclared development-only RMSE candidates; fresh calibration/validation keys.'
    cfg['scope']='EuroSAT10 methods on unchanged spatial support; PDE new4-method aligned temporal panel (two controls + two new methods);2x2 matched-RMSE confirmation. Prior panels preserved.'
    cfg['parent_manifest_sha256']=sha256(previous.OUT/'manifest.json')
    assert cfg['parent_manifest_sha256']=='494a18b09fc96f374f115a44fde4b148ba6814d3a8c1d360b454955920d5d647'
    dump(PROTOCOL,cfg)
    files=dict(read(previous.OUT/'execution_lock.json')['files'])
    sources=[PROTOCOL,Path(__file__),ROOT/'src/watermark/benchmark/scientific_grid_extension2.py',
        ROOT/'scripts/rp1/scientific_grid_extension_v1.py',ROOT/'src/watermark/benchmark/coverage3_methods.py',
        ROOT/'scripts/rp1/three_adapted_methods_v4.py',ROOT/'scripts/rp1/expanded_methods_v4.py',ROOT/'scripts/rp1/expanded_methods_v5.py',
        ROOT/'results/rp1_three_adapted_v4/adapted_hash_v4.so',previous.OUT/'manifest.json',previous.OUT/'main_table.json']
    for p in sources:files[str(p.relative_to(ROOT))]=sha256(p)
    dump(OUT/'execution_lock.json',dict(files=files))
    preserved={str(p.relative_to(ROOT)):sha256(p) for directory in [base.OUT,previous.OUT] for p in directory.rglob('*') if p.is_file()}
    dump(OUT/'parent_preservation.json',preserved)
    import scipy
    dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
    print('Frozen',list(cfg['experiments']),flush=True)


def locked():
    for path,expected in read(OUT/'execution_lock.json')['files'].items():
        if sha256(ROOT/path)!=expected:raise ValueError('Frozen file changed: '+path)
    return read(PROTOCOL)


def trials(before,after,name,budget,payload,root,label,count,settings):
    result=[]
    for i in range(count):
        key=derive(root,f'{label}/null/{i}')
        for source,prepared in [('unmarked',before),('marked',after)]:
            result.append(dict(family=i,input=source,key_sha256=hashlib.sha256(key).hexdigest(),
                **e.detect(prepared,name,key,budget,payload,settings)))
    return result


def records(phase,eid=None):
    return [read(p) for p in sorted((OUT/phase).glob((eid or '*')+'/*/*/record.json'))]


def run_phase(phase,experiment=None):
    cfg=locked()
    if phase=='validation':assert sha256(OUT/'thresholds.json')==read(OUT/'threshold_lock.json')['sha256']
    for eid,exp in cfg['experiments'].items():
        if experiment and eid!=experiment:continue
        did=exp['dataset'];settings=exp['settings'];x,ids,labels=g.load_grid(did,phase)
        assert base.array_sha(x)==cfg['data'][did][phase]['array_sha256']
        p=e.positions(ids,x.shape[1:],exp['support']);assert base.array_sha(p)==exp['support_hashes'][phase]
        ot=g.gather(x,p);model=base.load_model(did);baseline=read(base.OUT/f'{did}_{phase}_baseline.json')
        with np.load(base.OUT/f'{did}_{phase}_baseline_arrays.npz') as z:base_arrays=dict(z)
        for repeat in range(cfg['repeats'][phase]):
            key,payload,root,label=keys(cfg,exp,phase,repeat)
            for name in exp['methods']:
                for level,budget in zip(exp['levels'],exp['budgets']):
                    folder=OUT/phase/eid/name/f'level{level}_r{repeat}'
                    if (folder/'record.json').exists():continue
                    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
                    y,side,diag=e.embed(ot,name,key,payload,budget,p,settings);embed_time=time.monotonic()-start
                    np.savez_compressed(folder/'candidate_tiles.npz',tiles=y,positions=p,ids=ids);dump(folder/'side.json',side)
                    with np.load(folder/'candidate_tiles.npz') as z:
                        saved=z['tiles'];assert np.array_equal(y,saved) and saved.dtype==x.dtype
                        assert np.array_equal(z['positions'],p) and np.array_equal(z['ids'],ids)
                    side=read(folder/'side.json');candidate=g.scatter(x,p,saved)
                    changed=int(np.count_nonzero(saved!=ot));assert np.count_nonzero(candidate!=x)==changed
                    quality=g.grid_quality(x,candidate,did);assert quality['max_abs']<=budget+1e-12
                    metrics,arrays=previous.task_with_change(did,candidate,x,labels,model,base_arrays)
                    np.savez_compressed(folder/'task_arrays.npz',**arrays)
                    before=e.prepare(ot,ot,name,side,p,settings);after=e.prepare(saved,ot,name,side,p,settings)
                    positive=e.detect(after,name,key,budget,payload,settings);control=e.detect(before,name,key,budget,payload,settings)
                    identity=cfg['identities'][name]
                    r=dict(experiment=eid,dataset=did,phase=phase,method=name,level=level,budget=budget,repeat=repeat,
                        status='evaluated',support_mode=exp['support'],folder=str(folder.relative_to(OUT)),
                        key_sha256=hashlib.sha256(key).hexdigest(),message_hex=payload.hex() if identity['information_bits'] else None,
                        information_bits=identity['information_bits'],coded_bits=identity['coded_bits'],original_access=False,
                        side_information_bytes=(folder/'side.json').stat().st_size if side else 0,original_reference_bytes=0,
                        positive=positive,unmarked_control=control,quality=quality,task=metrics,baseline=baseline,
                        task_delta={k:float(metrics[k]-baseline[k]) for k in baseline if isinstance(baseline[k],(int,float))},
                        support_fraction=ot.size/x.size,support_values=int(ot.size),actual_changed_values=changed,
                        embedding=diag,embedding_seconds=embed_time,task_before_detection=True,protected_values_preserved=True,
                        candidate_tiles_sha256=sha256(folder/'candidate_tiles.npz'),side_sha256=sha256(folder/'side.json'),
                        reconstructed_candidate_sha256=base.array_sha(candidate))
                    if phase!='development':
                        null=trials(before,after,name,budget,payload,root,label,cfg[phase+'_families'],settings)
                        dump(folder/'null_trials.json',null)
                        if phase=='validation':
                            threshold=read(OUT/'thresholds.json')[f'{eid}/{name}/{level}']['threshold']
                            r['detection']=summarize_validation(positive,control,null,threshold,cfg['target'],cfg['confidence'])
                    r['total_seconds']=time.monotonic()-start;dump(folder/'record.json',r)
                    print(eid,phase,name,level,repeat,'seconds',round(r['total_seconds'],2),flush=True)


def freeze():
    cfg=locked();thresholds={}
    for eid,exp in cfg['experiments'].items():
        for name in exp['methods']:
            for level in exp['levels']:
                rs=[r for r in records('calibration',eid) if r['method']==name and r['level']==level];assert len(rs)==3
                full=[dict(r,null_trials=read(OUT/r['folder']/'null_trials.json')) for r in rs]
                thresholds[f'{eid}/{name}/{level}']=dict(threshold=freeze_threshold(full),calibration_artifacts=3,negative_families=297,positive_scores_used=False)
    if (OUT/'thresholds.json').exists():assert read(OUT/'thresholds.json')==thresholds
    else:dump(OUT/'thresholds.json',thresholds)
    dump(OUT/'threshold_lock.json',dict(sha256=sha256(OUT/'thresholds.json')));print('Frozen36 thresholds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight',*PHASES,'freeze']);p.add_argument('--experiment',choices=['E06','T07','M06','M07']);a=p.parse_args()
    if a.stage=='preflight':preflight()
    elif a.stage=='freeze':freeze()
    else:run_phase(a.stage,a.experiment)
