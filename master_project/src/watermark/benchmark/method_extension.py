"""Six-dataset extension using the exact frozen supports/keys of the first12."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .common import ROOT,dump,sha256,quality,json_value
from . import common_panel as old
from . import dataset_expansion as expanded
from .coverage3_methods import Method,NAMES
from .datasets import load_dataset
from .runner import detect_case,root_key,error_record
from .detection_protocol import key_trials,freeze_threshold,summarize_validation
from .input_checks import check_constraints,field_quality
from .tasks import Task
from .expansion_tasks import ExpansionTask

PHASES=old.PHASES
read=old.read
project=old.project


def validate_config(cfg):
    assert cfg['version']=='method-extension-v1'
    assert [e['id'] for e in cfg['datasets']]==['D01','D03','D04','D08','D09','D10']
    assert cfg['repeats']==dict(development=1,calibration=3,validation=3)
    assert cfg['calibration_families']==99 and cfg['validation_families']==199
    for e in cfg['datasets']:
        assert tuple(p['name'] for p in e['methods'])==NAMES
        for p in e['methods']:
            assert p['parameters']['budget_ticks']==e['budget_ticks']
            assert p['parameters']['quantum']==e['coverage_quantum']
            assert p['parameters']['bounds_ticks']==e['bounds_ticks']
            assert p['function']==('presence' if p['name']=='PKF' else 'message')
    return cfg


def locked(cfg_path,out):
    cfg=validate_config(read(cfg_path));lock=read(Path(out)/'execution_lock.json')
    assert sha256(cfg_path)==lock['configuration_sha256']
    for p,h in {**lock['code'],**lock['inputs']}.items():assert sha256(ROOT/p)==h,p
    return cfg


def parent(entry):
    return read(ROOT/entry['parent_protocol'])


def instance(entry,phase,repeat):
    cfg=parent(entry);mod=old if entry['parent_kind']=='common' else expanded
    label,key,payload=mod.instance(cfg,entry['id'],phase,repeat)
    return label,key,payload,root_key(cfg)


def row_mask(data,phase):
    return (old if data.config['parent_kind']=='common' else expanded).row_mask(data,phase)


def method_view(data,mask):
    metadata=dict(row_ids=data.metadata['row_ids'][mask],column_ids=data.metadata['column_ids'])
    if data.config['parent_kind']=='expanded':
        metadata['entity']=data.metadata['entity'][mask]
        if data.config['task']['kind']=='rolling_raw_record_regression':
            metadata['time_hours']=data.metadata['time_hours'][mask]
    return replace(data,config=dict(id=data.config['id'],domain=data.config['domain'],kind='csv'),
                   values=data.values[mask],metadata=metadata,raw=None)


def context(entry,point,phase,repeat):
    data=load_dataset(entry);mask=row_mask(data,phase);selected=method_view(data,mask)
    label,key,payload,root=instance(entry,phase,repeat)
    method=Method(point['name'],point['parameters'],selected,8)
    return data,mask,selected,method,label,key,payload,root


def task_for(entry,data):
    return Task(entry['task'],data) if entry['parent_kind']=='common' else ExpansionTask(entry,data)


def preflight(cfg_path,out):
    cfg=locked(cfg_path,out);out=Path(out);folder=out/'preflight';folder.mkdir(exist_ok=False)
    result=[]
    for e in cfg['datasets']:
        d=load_dataset(e);task=task_for(e,d)
        previous=read(ROOT/e['parent_results']/'preflight'/f"{e['id']}_baseline.json")
        assert task.baseline==previous['metrics']
        dump(folder/f"{e['id']}_baseline.json",dict(metrics=task.baseline,source_baseline=previous,
            same_as_parent=True,task=e['task']))
        for ph in PHASES:
            mask=row_mask(d,ph)
            for p in e['methods']:
                row=dict(dataset=e['id'],phase=ph,method=p['name'],shape=list(d.values[mask].shape))
                try:
                    m=Method(p['name'],p['parameters'],method_view(d,mask),8)
                    row.update(status='interface_ready',implementation=m.capability['identity'],
                        pair_blocks=len(m.blocks),information_bits=m.information_bits)
                except Exception as exc:row.update(error_record(exc,'interface'))
                result.append(row)
    dump(folder/'interfaces.json',result)
    return result


def run_case(args):
    cfg_path,out_path,phase,did,name,repeat=args;out=Path(out_path);cfg=locked(cfg_path,out)
    e=next(e for e in cfg['datasets'] if e['id']==did);p=next(p for p in e['methods'] if p['name']==name)
    folder=out/phase/did/f'{name}_r{repeat}';folder.mkdir(parents=True,exist_ok=False)
    label,key,payload,root=instance(e,phase,repeat)
    r=dict(dataset=did,method=name,phase=phase,repeat=repeat,folder=str(folder.relative_to(out)),
        literature_id=p['literature_id'],adapter=p['name'],function=p['function'],
        information_bits=0 if name=='PKF' else 64,budget_ticks=e['budget_ticks'],
        physical_max_abs_budget=e.get('physical_quantum',e['budget_ticks']*e['coverage_quantum']),
        key_sha256=hashlib.sha256(key).hexdigest(),message_hex=payload.hex(),timings_seconds={})
    start=time.monotonic();stage='method_initialization'
    try:
        data,mask,sel,m,label,key,payload,root=context(e,p,phase,repeat)
        r.update(implementation=m.capability['identity'],original_access=False,
            embedding_shape=list(sel.values.shape),embedding_rows=int(mask.sum()),
            parameter_json_bytes=len(json.dumps(p['parameters']).encode()))
        stage='embedding';timer=time.monotonic();proposal,side,diag=m.embed(sel.values,key,payload)
        r['timings_seconds']['embedding']=time.monotonic()-timer
        stage='projection_serialization';y,projection=project(sel.values,proposal,e)
        full=data.values.copy();full[mask]=y;candidate=folder/('candidate'+data.suffix)
        data.save(full,candidate);saved=data.read_candidate(candidate)
        assert np.array_equal(saved[~mask],data.values[~mask]) and np.array_equal(saved[mask],y)
        dump(folder/'side.json',side)
        r.update(embedding=diag,projection=projection,quality=quality(sel.values,saved[mask]),
            input_validity=check_constraints(saved[mask],sel.metadata['column_ids'],e['value_constraints']),
            budget_pass=bool(np.max(abs(saved[mask]-sel.values))<=e['budget_ticks']*e['coverage_quantum']+1e-12),
            precision_pass=bool(np.allclose(saved[mask]/e['coverage_quantum'],np.rint(saved[mask]/e['coverage_quantum']),rtol=0,atol=1e-6)),
            candidate_sha256=sha256(candidate),side_bytes=(folder/'side.json').stat().st_size,
            detector_original_array_bytes=0,protected_fields_and_unselected_rows_preserved=True)
        dump(folder/'field_quality.json',field_quality(sel.values,saved[mask],sel.metadata['column_ids']))
        if e['parent_kind']=='expanded':
            r['physical_quality']=expanded.physical_quality(e,sel.values,saved[mask],data.values[data.metadata['split']=='train'])
        if phase=='validation':
            stage='task_evaluation';timer=time.monotonic();task=task_for(e,data)
            metrics,arrays=task.evaluate(saved);r['task']=metrics;dump(folder/'task.json',metrics)
            with (folder/'task_arrays.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            r['timings_seconds']['task']=time.monotonic()-timer
            stage='restoration'
            restored=m.restore(saved[mask],key,side)
            if restored is not None:
                r['restoration']=dict(exact=np.array_equal(restored,sel.values),quality=quality(sel.values,restored),
                    scope='correct-key saved artifact, no restored-task evaluation')
                with (folder/'restored.npy').open('xb') as f:np.save(f,restored,allow_pickle=False)
        stage='correct_key_detection'
        r['positive']=detect_case(m,sel.values,saved[mask],side,key,payload)
        r['unmarked_control']=detect_case(m,sel.values,sel.values,side,key,payload)
        if phase!='development':
            stage='negative_key_detection';timer=time.monotonic()
            trials=key_trials(m,sel.values,saved[mask],side,payload,root,label+'/null',cfg[phase+'_families'])
            dump(folder/'null_trials.json',trials)
            r['timings_seconds']['negative_detection']=time.monotonic()-timer
            if phase=='validation':
                thresholds=read(out/'thresholds.json');ident=did+'/'+name
                r['detection']=summarize_validation(r['positive'],r['unmarked_control'],trials,
                    thresholds[ident]['threshold'],cfg['target'],cfg['confidence']) if ident in thresholds else dict(assessment='unavailable_complete_calibration')
        r['status']='evaluated'
    except Exception as exc:r.update(error_record(exc,stage))
    r.update(task_completed='task' in r,total_seconds=time.monotonic()-start)
    dump(folder/'record.json',r)
    return dict(dataset=did,method=name,phase=phase,repeat=repeat,status=r['status'],reason=r.get('reason'),seconds=r['total_seconds'])


def freeze_calibration(cfg,out):
    out=Path(out);records=read(out/'calibration/summary.json');thresholds={};unavailable=[]
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in records if r['dataset']==e['id'] and r['method']==p['name']];ident=e['id']+'/'+p['name']
            if len(rs)!=3 or any(r['status']!='evaluated' for r in rs):
                unavailable.append(dict(combination=ident,reasons=[r.get('reason',r['status']) for r in rs]));continue
            full=[dict(r,null_trials=read(out/r['folder']/'null_trials.json')) for r in rs]
            thresholds[ident]=dict(threshold=freeze_threshold(full),calibration_instances=3,negative_key_families=297,
                positive_scores_not_used=True,source_folders=[r['folder'] for r in rs])
    dump(out/'thresholds.json',thresholds);dump(out/'calibration_unavailable.json',unavailable)
    dump(out/'threshold_lock.json',dict(sha256=sha256(out/'thresholds.json'),
        calibration_summary_sha256=sha256(out/'calibration/summary.json'),frozen_before_all_validation=True))
    return dict(thresholds=len(thresholds),unavailable=len(unavailable))
