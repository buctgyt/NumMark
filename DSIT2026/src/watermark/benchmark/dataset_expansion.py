"""Sidecar for field-specific ticks; legacy experiment implementations unchanged."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .common import ROOT, dump, sha256, json_value, quality
from .common_panel import read, project, METHOD_NAMES
from .coverage2_methods import make_method
from .datasets import load_dataset
from .runner import derive, root_key, detect_case, error_record
from .detection_protocol import key_trials, freeze_threshold, summarize_validation
from .input_checks import check_constraints, field_quality
from .expansion_tasks import ExpansionTask

PHASES=('development','calibration','validation')


def validate_config(cfg):
    assert cfg['version']=='dataset-expansion-v1'
    assert [e['id'] for e in cfg['datasets']]==['D08','D09','D10']
    assert cfg['repeats']==dict(development=1,calibration=3,validation=3)
    assert cfg['calibration_families']==99 and cfg['validation_families']==199
    for e in cfg['datasets']:
        assert e['budget_ticks']==1 and e['coverage_quantum']==1.
        assert tuple(p['name'] for p in e['methods'])==METHOD_NAMES
        assert len(e['physical_quantum'])==len(e['bounds_ticks'])
        assert all(q>0 for q in e['physical_quantum'])
        for p in e['methods']:
            assert set(p)=={'name','adapter','parameters','literature_id','function','identity_note'}
            assert p['function'] in ['message','presence']
            assert p['parameters'].get('budget_ticks',1)==1
    for ph in PHASES:
        assert len(cfg['messages_hex'][ph])==cfg['repeats'][ph]
        assert all(len(bytes.fromhex(m))==8 for m in cfg['messages_hex'][ph])
    return cfg


def locked(cfg_path, out):
    cfg=validate_config(read(cfg_path)); lock=read(Path(out)/'execution_lock.json')
    assert sha256(cfg_path)==lock['configuration_sha256']
    for p,h in {**lock['code'],**lock['inputs']}.items():
        assert sha256(ROOT/p)==h,p
    return cfg


def row_mask(data, phase):
    return data.metadata['split']==data.config['panel_splits'][phase]


def selected_table(data, mask):
    # Only identities reach methods; target labels, references and evaluation
    # arrays are never available through the selected Dataset object.
    return replace(data, config=dict(id=data.config['id'],kind='csv',domain=data.config['domain']),
        values=data.values[mask], metadata=dict(row_ids=data.metadata['row_ids'][mask],
        column_ids=data.metadata['column_ids']), raw=None)


def instance(cfg,did,phase,repeat):
    assert 0<=repeat<cfg['repeats'][phase]
    label=f'dataset-expansion-v1/{did}/{phase}/r{repeat}'
    return label,derive(root_key(cfg),label+'/embedding'),bytes.fromhex(cfg['messages_hex'][phase][repeat])


def context(cfg,entry,point,phase,repeat):
    data=load_dataset(entry); mask=row_mask(data,phase);selected=selected_table(data,mask)
    label,key,payload=instance(cfg,entry['id'],phase,repeat)
    method=make_method(point['name'],dict(point['parameters'],base_method=point['adapter']),selected,8)
    assert method.capability['function']==point['function']
    return data,mask,selected,method,label,key,payload


def physical_quality(entry, original, candidate, train):
    quant=np.asarray(entry['physical_quantum']); delta=(candidate-original)*quant
    scales=(train*quant).std(axis=0);scales[scales==0]=1.
    return dict(per_field=[dict(field=str(name),unit=unit,grid=float(q),
        rmse=float(np.sqrt(np.mean(delta[:,j]**2))),max_abs=float(np.max(abs(delta[:,j]))),
        changed_fraction=float(np.mean(delta[:,j]!=0))) for j,(name,unit,q) in enumerate(
            zip(entry['column_names'],entry['physical_units'],quant))],
        training_std_normalized_rmse=float(np.sqrt(np.mean((delta/scales)**2))),
        representation='per-field integer ticks; no mixed-unit physical aggregate RMSE')


def preflight(cfg_path,out):
    cfg=locked(cfg_path,out); out=Path(out); folder=out/'preflight';folder.mkdir(exist_ok=False)
    audits=[]
    for e in cfg['datasets']:
        data=load_dataset(e)
        masks={ph:row_mask(data,ph) for ph in PHASES}
        assert not any((masks[a]&masks[b]).any() for a in PHASES for b in PHASES if a<b)
        assert check_constraints(data.values,data.metadata['column_ids'],e['value_constraints'])['valid']
        task=ExpansionTask(e,data)
        dump(folder/f"{e['id']}_baseline.json",dict(task=e['task'],metrics=task.baseline,
            raw_before_quantization=task.raw_baseline,preprocessing_output_change=task.preprocessing_prediction_change,
            training_targets=int(task.fit_rows.sum()),scoring_targets=int(task.score.sum()),
            raw_record_windows='formed only after embedding; exact entity/time lookup' if task.lags else None,
            physical_precision=e['physical_quantum']))
        with (folder/f"{e['id']}_baseline_arrays.npz").open('xb') as f:
            np.savez_compressed(f,prediction=task.original_prediction,raw_prediction=task.raw_prediction,
                truth=task.y[task.score],target_rows=task.targets[task.score])
        task_masks={ph:None for ph in PHASES}
        audits.append(dict(dataset=e['id'],shape=list(data.values.shape),
            phase_rows={ph:int(m.sum()) for ph,m in masks.items()},
            train_targets=int(task.fit_rows.sum()),test_targets=int(task.score.sum()),
            input_and_target_split_separation=True,
            source_private_reference_excluded_from_method=True))
    dump(folder/'data_audit.json',audits)
    return audits


def run_case(args):
    cfg_path,out_path,phase,did,name,repeat=args
    out=Path(out_path);cfg=locked(cfg_path,out)
    e=next(e for e in cfg['datasets'] if e['id']==did)
    p=next(p for p in e['methods'] if p['name']==name)
    folder=out/phase/did/f'{name}_r{repeat}';folder.mkdir(parents=True,exist_ok=False)
    label,key,payload=instance(cfg,did,phase,repeat)
    r=dict(dataset=did,method=name,phase=phase,repeat=repeat,folder=str(folder.relative_to(out)),
        adapter=p['adapter'],literature_id=p['literature_id'],function=p['function'],
        information_bits=64 if p['function']=='message' else 0,budget_ticks=e['budget_ticks'],
        physical_max_abs_budget=e['physical_quantum'],
        key_sha256=hashlib.sha256(key).hexdigest(),message_hex=payload.hex(),timings_seconds={})
    started=time.monotonic();stage='method_initialization'
    try:
        data,mask,sel,m,label,key,payload=context(cfg,e,p,phase,repeat)
        r.update(implementation=m.capability['identity'],original_access=m.capability['original_access'],
            embedding_rows=int(mask.sum()),embedding_shape=list(sel.values.shape),
            parameter_json_bytes=len(json.dumps(p['parameters']).encode()))
        stage='embedding';timer=time.monotonic();proposal,side,diag=m.embed(sel.values,key,payload)
        r['timings_seconds']['embedding']=time.monotonic()-timer
        stage='projection_serialization'
        y,projection=project(sel.values,proposal,e)
        full=data.values.copy();full[mask]=y
        candidate=folder/'candidate.npz';data.save(full,candidate);saved=data.read_candidate(candidate)
        assert np.array_equal(saved[~mask],data.values[~mask]) and np.array_equal(saved[mask],y)
        dump(folder/'side.json',side)
        r.update(embedding=diag,projection=projection,quality=quality(sel.values,saved[mask]),
            physical_quality=physical_quality(e,sel.values,saved[mask],data.values[data.metadata['split']=='train']),
            input_validity=check_constraints(saved[mask],sel.metadata['column_ids'],e['value_constraints']),
            budget_pass=bool(np.max(abs(saved[mask]-sel.values))<=e['budget_ticks']),
            precision_pass=bool(np.array_equal(saved[mask],np.rint(saved[mask]))),
            candidate_sha256=sha256(candidate),side_bytes=(folder/'side.json').stat().st_size,
            detector_original_array_bytes=sel.values.nbytes if m.capability['original_access'] else 0,
            protected_fields_and_unselected_rows_preserved=True)
        dump(folder/'field_quality.json',field_quality(sel.values,saved[mask],sel.metadata['column_ids']))
        if phase=='validation':
            stage='task_evaluation';timer=time.monotonic()
            task=ExpansionTask(e,data);metrics,arrays=task.evaluate(saved)
            r['task']=metrics;dump(folder/'task.json',metrics)
            with (folder/'task_arrays.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            r['timings_seconds']['task']=time.monotonic()-timer
        stage='correct_key_detection'
        r['positive']=detect_case(m,sel.values,saved[mask],side,key,payload)
        r['unmarked_control']=detect_case(m,sel.values,sel.values,side,key,payload)
        if phase!='development':
            stage='negative_key_detection';timer=time.monotonic()
            trials=key_trials(m,sel.values,saved[mask],side,payload,root_key(cfg),label+'/null',cfg[phase+'_families'])
            dump(folder/'null_trials.json',trials)
            r['timings_seconds']['negative_detection']=time.monotonic()-timer
            if phase=='validation':
                thresholds=read(out/'thresholds.json');ident=did+'/'+name
                r['detection']=summarize_validation(r['positive'],r['unmarked_control'],trials,
                    thresholds[ident]['threshold'],cfg['target'],cfg['confidence']) if ident in thresholds else dict(assessment='unavailable_complete_calibration')
        r['status']='evaluated'
    except Exception as exc:
        r.update(error_record(exc,stage))
    r.update(task_completed='task' in r,total_seconds=time.monotonic()-started)
    dump(folder/'record.json',r)
    return dict(dataset=did,method=name,phase=phase,repeat=repeat,status=r['status'],reason=r.get('reason'))


def freeze_calibration(cfg,out):
    out=Path(out);records=read(out/'calibration/summary.json');thresholds={};unavailable=[]
    for e in cfg['datasets']:
        for p in e['methods']:
            rows=[r for r in records if r['dataset']==e['id'] and r['method']==p['name']]
            ident=e['id']+'/'+p['name']
            if len(rows)!=3 or any(r['status']!='evaluated' for r in rows):
                unavailable.append(dict(combination=ident,reasons=[r.get('reason',r['status']) for r in rows]));continue
            full=[dict(r,null_trials=read(out/r['folder']/'null_trials.json')) for r in rows]
            thresholds[ident]=dict(threshold=freeze_threshold(full),calibration_instances=3,
                negative_key_families=297,positive_scores_not_used=True,source_folders=[r['folder'] for r in rows])
    dump(out/'thresholds.json',thresholds);dump(out/'calibration_unavailable.json',unavailable)
    dump(out/'threshold_lock.json',dict(sha256=sha256(out/'thresholds.json'),
        calibration_summary_sha256=sha256(out/'calibration/summary.json'),frozen_before_all_validation=True))
    return dict(thresholds=len(thresholds),unavailable=len(unavailable))
