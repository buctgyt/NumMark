"""Fixed, configuration-driven comparison protocol for the 12 connected methods.

Legacy code and batches are immutable inputs. Main-panel conditions cannot be
overridden per method. Alternative payloads/budgets require a separate panel.
"""
from __future__ import annotations
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import resource
import time
import numpy as np
from .common import ROOT, dump, sha256, quality, json_value, Incompatible
from .coverage2_methods import make_method
from .datasets import load_dataset
from .detection_protocol import key_trials, freeze_threshold, summarize_validation
from .input_checks import check_constraints, field_quality
from .runner import derive, root_key, detect_case, error_record, save_task
from .tasks import Task

METHOD_NAMES=('AK','QIM','HGW','TabularMark','TAB-DRW','Sion','WATERMILL',
              'Shehab','NSHGW','SDHSW','B2Mark','WGTD')
PHASES=('development','calibration','validation')

def read(path):return json.loads(Path(path).read_text())

def validate_config(cfg):
    if cfg['version']!='common-panel-v1' or cfg['mode']!='fixed_engineering_comparison':
        raise ValueError('Explicit common-panel version and scope required')
    if [e['id'] for e in cfg['datasets']]!=['D01','D03','D04']:
        raise ValueError('This panel freezes three named existing datasets')
    if cfg['repeats']!={'development':1,'calibration':3,'validation':3}:
        raise ValueError('Repeat counts must be common to all methods')
    for phase in PHASES:
        payloads=cfg['messages_hex'][phase]
        if len(payloads)!=cfg['repeats'][phase] or any(len(bytes.fromhex(p))!=8 for p in payloads):
            raise ValueError('Main message methods require exactly 64 bits per common instance')
    if cfg['calibration_families']!=99 or cfg['validation_families']!=199:
        raise ValueError('Common negative-key trial counts required')
    for entry in cfg['datasets']:
        if tuple(p['name'] for p in entry['methods'])!=METHOD_NAMES:
            raise ValueError('The same ordered 12 methods must be registered on every dataset')
        if entry['budget_ticks']!=(3 if entry['id']=='D04' else 1):
            raise ValueError('Per-dataset budget is shared and fixed')
        if entry['coverage_quantum']<=0 or entry['coverage_quantum']!=float(entry['encoding']['scale']):
            raise ValueError('Declared quantum must match physical serialization')
        for point in entry['methods']:
            if set(point)!={'name','adapter','parameters','literature_id','function','identity_note'}:
                raise ValueError('Per-method payload/budget/split overrides are forbidden')
            if not re.fullmatch(r'[A-Za-z0-9_-]+',point['name']):
                raise ValueError('Safe fixed method identity required')
            p=point['parameters']
            if 'budget_ticks' in p and p['budget_ticks']!=entry['budget_ticks']:
                raise ValueError('Embedding adapter budget differs from common budget')
    return cfg

def locked(cfg_path,out):
    cfg=validate_config(read(cfg_path));lock=read(Path(out)/'execution_lock.json')
    if sha256(cfg_path)!=lock['configuration_sha256']:raise ValueError('Frozen configuration changed')
    for p,h in {**lock['code'],**lock['inputs']}.items():
        if sha256(ROOT/p)!=h:raise ValueError(f'Frozen code/input changed: {p}')
    return cfg

def row_mask(data,phase):
    if phase not in PHASES:raise ValueError('Unknown phase')
    e=data.config
    if e['id']=='D04':
        start,stop=e['panel_rows'][phase]
        if not 0<=start<stop<=len(data.values):raise ValueError('Invalid scientific row support')
        return (np.arange(len(data.values))>=start)&(np.arange(len(data.values))<stop)
    return data.metadata['split']==e['panel_splits'][phase]

def subset(data,mask):
    metadata=dict(data.metadata)
    for k in ('row_ids','labels','split','task_numeric','task_categorical'):
        if k in metadata:metadata[k]=metadata[k][mask]
    return replace(data,values=data.values[mask],metadata=metadata)

def instance(cfg,did,phase,repeat):
    if not 0<=repeat<cfg['repeats'][phase]:raise ValueError('Unregistered repeat')
    label=f"common-panel-v1/{did}/{phase}/r{repeat}"
    return label,derive(root_key(cfg),label+'/embedding'),bytes.fromhex(cfg['messages_hex'][phase][repeat])

def method_for(point,selected):
    method=make_method(point['name'],dict(point['parameters'],base_method=point['adapter']),selected,8)
    if method.capability['function']!=point['function']:
        raise ValueError('Registered detection function differs from implementation')
    return method

def project(x,proposal,entry):
    proposal=np.asarray(proposal)
    if proposal.shape!=x.shape or not np.isfinite(proposal).all():
        raise ValueError('Embedding proposal must be finite and aligned before projection')
    q=entry['coverage_quantum'];base=np.rint(x/q).astype(np.int64)
    bounds=np.asarray(entry['bounds_ticks'],np.int64)
    if bounds.shape!=(x.shape[1],2):raise ValueError('Column bounds do not match input')
    if not np.allclose(x/q,base,rtol=0,atol=1e-6):raise ValueError('Original is outside declared quantum')
    b=entry['budget_ticks'];lo=np.maximum(base-b,bounds[:,0]);hi=np.minimum(base+b,bounds[:,1])
    if np.any(lo>hi):raise ValueError('Original is outside feasible field domain')
    y=np.clip(np.rint(proposal/q),lo,hi).astype(np.int64)*q
    return y,dict(identity='shared-feasible-tick-projection-v1',
        proposal_quality=quality(x,proposal),
        proposal_budget_pass=bool(np.max(np.abs(proposal-x))<=b*q+1e-12),
        proposal_input_validity=check_constraints(proposal,entry.get('columns',np.arange(x.shape[1])),entry['value_constraints']),
        changed_by_projection=int(np.count_nonzero(proposal!=y)),
        erased_proposal_edits=int(np.count_nonzero((proposal!=x)&(y==x))),
        column_sum_change_ticks=int(np.max(np.abs((np.rint(y/q).astype(np.int64)-base).sum(axis=0)))))

def data_audit(entry,data):
    masks={ph:row_mask(data,ph) for ph in PHASES}
    overlap={a+'/'+b:int((masks[a]&masks[b]).sum()) for a in PHASES for b in PHASES if a<b}
    if any(overlap.values()):raise ValueError('Development, calibration and embedding-validation overlap')
    if not check_constraints(data.values,data.metadata['column_ids'],entry['value_constraints'])['valid']:
        raise ValueError('Original input violates registered constraints')
    if not all(m.any() for m in masks.values()):raise ValueError('Empty phase support')
    result=dict(dataset=entry['id'],source_sha256=data.source_hash,shape=list(data.values.shape),
        phase_rows={k:int(m.sum()) for k,m in masks.items()},phase_row_overlap=overlap)
    if entry['kind']=='csv':
        test=data.metadata['split']=='test'
        if not test.any() or any((m&test).any() for m in masks.values()):raise ValueError('Task test support overlaps embedding phases')
        result['task_test_rows']=int(test.sum())
        if 'benchmark_group' in data.raw[0]:
            groups={}
            for r in data.raw[1]:groups.setdefault(r['benchmark_group'],set()).add(r[entry['split_column']])
            if any(len(s)>1 for s in groups.values()):raise ValueError('Duplicate-input group crosses splits')
            result['duplicate_input_groups_crossing_split']=0
    return result

def preflight(cfg_path,out):
    cfg=locked(cfg_path,out);out=Path(out);folder=out/'preflight';folder.mkdir(exist_ok=False)
    audits=[];points=[]
    for entry in cfg['datasets']:
        data=load_dataset(entry);audits.append(data_audit(entry,data))
        task=Task(entry['task'],data)
        dump(folder/(entry['id']+'_baseline.json'),dict(metrics=task.baseline,
             optimizer=getattr(task,'optimization_log',[]),task=task.kind,
             scoring_role='fixed original common support; no parameter selection'))
        with (folder/(entry['id']+'_baseline_arrays.npz')).open('xb') as f:
            np.savez_compressed(f,**{k:v for k,v in task.original_output.items() if k!='events'})
        for phase in PHASES:
            selected=subset(data,row_mask(data,phase))
            for point in entry['methods']:
                r=dict(dataset=entry['id'],phase=phase,method=point['name'],rows=len(selected.values))
                try:
                    m=method_for(point,selected)
                    r.update(status='interface_ready',identity=m.capability['identity'],
                             function=m.capability['function'],information_bits=m.information_bits)
                except Exception as exc:r.update(error_record(exc,'interface'))
                points.append(r)
    dump(folder/'data_audit.json',audits);dump(folder/'methods.json',points)
    return dict(datasets=audits,interfaces=len(points))

def context(cfg,entry,point,phase,repeat):
    data=load_dataset(entry);mask=row_mask(data,phase);selected=subset(data,mask)
    label,key,payload=instance(cfg,entry['id'],phase,repeat)
    return data,mask,selected,method_for(point,selected),label,key,payload

def run_case(args):
    cfg_path,out_path,phase,did,name,repeat=args
    out=Path(out_path);cfg=locked(cfg_path,out)
    entry=next(e for e in cfg['datasets'] if e['id']==did);point=next(p for p in entry['methods'] if p['name']==name)
    folder=out/phase/did/f'{name}_r{repeat}';folder.mkdir(parents=True,exist_ok=False)
    label,key,payload=instance(cfg,did,phase,repeat)
    record=dict(dataset=did,method=name,phase=phase,repeat=repeat,folder=str(folder.relative_to(out)),
        adapter=point['adapter'],literature_id=point['literature_id'],function=point['function'],
        information_bits=64 if point['function']=='message' else 0,budget_ticks=entry['budget_ticks'],
        physical_max_abs_budget=entry['coverage_quantum']*entry['budget_ticks'],
        key_sha256=hashlib.sha256(key).hexdigest(),message_hex=payload.hex(),timings_seconds={})
    started=time.monotonic();stage='method_initialization'
    try:
        data,mask,selected,method,label,key,payload=context(cfg,entry,point,phase,repeat)
        record.update(implementation=method.capability['identity'],original_access=method.capability['original_access'],
            embedding_rows=int(mask.sum()),embedding_shape=list(selected.values.shape),
            parameter_json_bytes=len(json.dumps(point['parameters'],ensure_ascii=False).encode()))
        stage='embedding';timer=time.monotonic()
        proposal,side,diag=method.embed(selected.values,key,payload)
        record['timings_seconds']['embedding']=time.monotonic()-timer
        stage='projection_serialization';timer=time.monotonic()
        y,projection=project(selected.values,proposal,entry)
        full=data.values.copy();full[mask]=y;candidate=folder/('candidate'+data.suffix)
        data.save(full,candidate);saved=data.read_candidate(candidate)
        if not np.array_equal(saved[~mask],data.values[~mask]):raise ValueError('Unselected rows changed')
        dump(folder/'side.json',side)
        record['timings_seconds']['projection_serialization']=time.monotonic()-timer
        delta_ticks=np.rint((saved[mask]-selected.values)/entry['coverage_quantum'])
        record.update(embedding=diag,projection=projection,quality=quality(selected.values,saved[mask]),
             input_validity=check_constraints(saved[mask],selected.metadata['column_ids'],entry['value_constraints']),
             budget_pass=bool(np.max(np.abs(delta_ticks))<=entry['budget_ticks']),
             precision_pass=bool(np.allclose(saved[mask]/entry['coverage_quantum'],np.rint(saved[mask]/entry['coverage_quantum']),rtol=0,atol=1e-6)),
             candidate_sha256=sha256(candidate),side_bytes=(folder/'side.json').stat().st_size,
             detector_original_array_bytes=selected.values.nbytes if method.capability['original_access'] else 0,
             protected_fields_and_unselected_rows_preserved=True)
        dump(folder/'field_quality.json',field_quality(selected.values,saved[mask],selected.metadata['column_ids']))
        # Task scoring does not depend on detection success or threshold availability.
        if phase=='validation':
            stage='task_evaluation';timer=time.monotonic()
            task=Task(entry['task'],data);record['task']=save_task(task,saved,folder)
            record['timings_seconds']['task']=time.monotonic()-timer
        stage='correct_key_detection';timer=time.monotonic()
        positive=detect_case(method,selected.values,saved[mask],side,key,payload)
        unmarked=detect_case(method,selected.values,selected.values,side,key,payload)
        record.update(positive=positive,unmarked_control=unmarked)
        record['timings_seconds']['correct_key_controls']=time.monotonic()-timer
        if phase!='development':
            stage='negative_key_detection';timer=time.monotonic()
            trials=key_trials(method,selected.values,saved[mask],side,payload,root_key(cfg),label+'/null',cfg[phase+'_families'])
            dump(folder/'null_trials.json',trials)
            record['timings_seconds']['negative_key_detection']=time.monotonic()-timer
            if phase=='validation':
                thresholds=read(out/'thresholds.json')
                if sha256(out/'thresholds.json')!=read(out/'threshold_lock.json')['sha256']:
                    raise ValueError('Frozen thresholds changed')
                ident=did+'/'+name
                if ident in thresholds:
                    record['detection']=summarize_validation(positive,unmarked,trials,thresholds[ident]['threshold'],cfg['target'],cfg['confidence'])
                else:
                    record['detection']=dict(detection_checks_pass=False,assessment='unavailable_complete_calibration',
                                             positive_accepted=None,false_families=None,conditional_rate_upper=None)
        record['status']='evaluated'
    except Exception as exc:record.update(error_record(exc,stage))
    record['task_completed']='task' in record
    record['total_seconds']=time.monotonic()-started
    record['process_high_water_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(folder/'record.json',record)
    return {k:record[k] for k in ('dataset','method','phase','repeat','status','task_completed','total_seconds')}

def freeze_calibration(cfg,out):
    out=Path(out);records=read(out/'calibration/summary.json');thresholds={};unavailable={}
    for entry in cfg['datasets']:
        for point in entry['methods']:
            ident=entry['id']+'/'+point['name']
            rows=[r for r in records if r['dataset']==entry['id'] and r['method']==point['name']]
            if len(rows)!=cfg['repeats']['calibration'] or any(r['status']!='evaluated' for r in rows):
                unavailable[ident]=dict(reason='incomplete_calibration',states=[r['status'] for r in rows]);continue
            full=[dict(r,null_trials=read(out/r['folder']/'null_trials.json')) for r in rows]
            thresholds[ident]=dict(threshold=freeze_threshold(full),calibration_instances=len(rows),
                negative_key_families=len(rows)*cfg['calibration_families'],
                positive_scores_not_used=True,source_folders=[r['folder'] for r in rows])
    dump(out/'thresholds.json',thresholds);dump(out/'calibration_unavailable.json',unavailable)
    dump(out/'threshold_lock.json',dict(sha256=sha256(out/'thresholds.json'),frozen_before_all_validation=True,
        calibration_summary_sha256=sha256(out/'calibration/summary.json')))
    return dict(calibrated=len(thresholds),unavailable=unavailable)
