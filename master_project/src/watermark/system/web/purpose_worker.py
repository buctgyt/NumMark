"""Isolated-process executor and artifact verifier for purpose experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import secrets
import sys
import time

import numpy as np
from watermark.benchmark.numerical_tabular_v1 import metrics
from . import csv_data, extensions, purpose, qim_text, research, selection
from .service import ROOT, InputError, checked_id, now, read_json, write_json


def hash_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def predict(model,x,classes):
    scores=np.column_stack([np.ones(len(x)),(x-model['mean'])/model['scale']])@model['weight']
    return (scores.argmax(1),scores) if classes else (scores,None)


def task_result(model,x,y,column,original,marked,classes):
    a=x.copy();a[:,column]=original
    w=x.copy();w[:,column]=marked
    pa,sa=predict(model,a,classes);pw,sw=predict(model,w,classes)
    if classes:
        ma=metrics(y,pa,'classification',np.arange(len(classes)),sa if len(classes)==2 else None)
        mw=metrics(y,pw,'classification',np.arange(len(classes)),sw if len(classes)==2 else None)
    else:
        ma=metrics(y,pa,'regression');mw=metrics(y,pw,'regression')
    keys=['accuracy','macro_f1','auroc'] if classes else ['mae','rmse','r2']
    return {'original':{k:ma.get(k) for k in keys},'watermarked':{k:mw.get(k) for k in keys},
        'delta':{k:mw[k]-ma[k] if ma.get(k) is not None and mw.get(k) is not None else None for k in keys},
        'evaluation_rows':len(y)},pa,pw


def extract(codec,values,key,config,frame):
    result=qim_text.evaluate_extraction(codec.extract(values,key,config['strength'],frame),config['message'].encode(),config['repetition'])
    return {k:v for k,v in result.items() if k not in ('coded_bits','decoded_frame_bits')}


def phase_csv(source,destination,indices):
    wanted=set(map(int,indices));destination.parent.mkdir(parents=True,exist_ok=True)
    with source.open(encoding='utf-8',newline='') as src,destination.open('w',encoding='utf-8',newline='') as dst:
        reader=csv.reader(src);writer=csv.writer(dst);writer.writerow(next(reader))
        for i,row in enumerate(reader):
            if i in wanted:writer.writerow(row)


def marked_csv(source,destination,column,values,integer):
    with source.open(encoding='utf-8',newline='') as src,destination.open('w',encoding='utf-8',newline='') as dst:
        reader=csv.reader(src);writer=csv.writer(dst);writer.writerow(next(reader))
        for i,row in enumerate(reader):
            row[column]=str(int(values[i])) if integer else format(values[i],'.17g');writer.writerow(row)


def noncarrier_unchanged(original,marked,column):
    with original.open(encoding='utf-8',newline='') as a,marked.open(encoding='utf-8',newline='') as b:
        return all(x[:column]==y[:column] and x[column+1:]==y[column+1:] for x,y in zip(csv.reader(a),csv.reader(b),strict=True))


def csv_report(directory,report):
    from .selection_service import safe_cell
    fields=['phase','parameter_index','method','strength','repeat','condition','status','ber','task_loss','data_rmse','error']
    with (directory/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for phase in purpose.PHASES:
            for r in report['trials'][phase]:
                for c in r.get('conditions',[]) or [{'condition_id':'','status':r['status']}]:
                    row={'phase':phase,'parameter_index':r['parameter_index'],'method':r['method'],'strength':r['strength'],'repeat':r['repeat'],
                        'condition':c['condition_id'],'status':c['status'],'ber':c.get('detection',{}).get('payload_ber'),
                        'task_loss':purpose.primary_loss(c['task'],report['plan']['purpose']['task_metric_schema']) if 'task' in c else None,
                        'data_rmse':c.get('incremental_rmse'),'error':c.get('error',r.get('error',''))}
                    w.writerow({k:safe_cell(v) for k,v in row.items()})
    fields=['strategy','name','selected_ids','selected_count','confirmed_count','violated_count','unknown_count','confirmed_fraction']
    with (directory/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in report['comparison']:
            w.writerow({k:safe_cell(';'.join(row[k]) if isinstance(row[k],list) else row[k]) for k in fields})


def run(storage,identity):
    storage=Path(storage);directory=storage/'purpose_runs'/checked_id(identity)
    started=time.perf_counter();plan=read_json(directory/'plan.json');config=plan['configuration']
    state=read_json(directory/'state.json')
    def update(**values):
        state.update(values,updated_at=now());write_json(directory/'state.json',state)
    update(status='running',stage='training',worker_pid=os.getpid(),progress=1)
    try:
        for name,expected in plan['engine'].items():
            if csv_data.file_hash(ROOT/name)!=expected:raise InputError('实现版本已改变；已冻结方案不能继续执行')
        dataset_path=storage/'datasets'/config['dataset_id'];info=read_json(dataset_path/'dataset.json')
        if csv_data.file_hash(dataset_path/'input.csv')!=plan['dataset']['input_sha256'] or csv_data.file_hash(dataset_path/'numeric.bin')!=plan['dataset']['numeric_sha256']:
            raise InputError('数据或数值缓存已改变')
        data=csv_data.matrix(dataset_path,info);y,names=purpose.targets(dataset_path,info,data,config['task'])
        columns=[info['columns'].index(f) for f in config['task']['features']]
        splits,split,groups=purpose.split_rows(data,columns,y,names,config['task']['seed'],purpose.load_ids(dataset_path,info,config['id_column']))
        if split!=plan['split']:raise InputError('数据划分与冻结方案不一致')
        for name,ix in splits.items():np.save(directory/(name+'_rows.npy'),ix)
        with (directory/'partitions.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['row_index','group_id','partition'])
            for phase,ix in splits.items():
                for i in ix:w.writerow([int(i),int(groups[i]),phase])
        t=time.perf_counter();model=purpose.numeric.fit(data,columns,y,splits['train'],len(names) if names else None)
        np.savez(directory/'model.npz',**model,classes=np.asarray(names));train_seconds=time.perf_counter()-t
        model_sha=csv_data.file_hash(directory/'model.npz');keys=directory/'credentials';keys.mkdir()
        report={'id':identity,'protocol':purpose.PROTOCOL,'plan':plan,'model':{'sha256':model_sha,'training_rows':len(splits['train']),
            'training_seconds':train_seconds,'fit_count':1,'training_data':'clean training partition only'},'trials':{},'decisions':{},'baselines':{}}
        global_column=info['columns'].index(config['column']);feature_column=config['task']['features'].index(config['column'])
        completed=0
        for phase in purpose.PHASES:
            if phase=='confirmation':
                lock=read_json(directory/'selection_lock.json')
                if selection.sha(report['decisions']['selection'])!=lock['decisions_sha256'] or csv_data.file_hash(directory/'plan.json')!=lock['plan_sha256']:
                    raise InputError('验收前检测到选择名单或方案改变')
                report['confirmation_started_at']=now()
            update(stage=phase,progress=5+int(90*completed/plan['estimate']['evaluations']))
            ids=splits[phase];phase_dir=directory/phase;phase_dir.mkdir()
            phase_csv(dataset_path/'input.csv',phase_dir/'original.csv',ids)
            original=csv_data.read_column(phase_dir/'original.csv',config['column'],len(ids),info['columns'])
            x=np.asarray(data[ids][:,columns]);yy=y[ids]
            clean_task,_,_=task_result(model,x,yy,feature_column,original,original,names)
            if names:
                majority=int(np.bincount(y[splits['train']],minlength=len(names)).argmax())
                trivial=metrics(yy,np.full(len(ids),majority),'classification',np.arange(len(names)))
            else:trivial=metrics(yy,np.full(len(ids),float(np.mean(y[splits['train']]))),'regression')
            report['baselines'][phase]={'clean_model':clean_task['original'],'training_only_simple_reference':trivial}
            trials=[];report['trials'][phase]=trials
            for p in plan['parameters']:
                for repeat in range(1,plan['research']['repeats']+1):
                    trial={'parameter_index':p['index'],'method':p['method'],'strength':p['strength'],'repeat':repeat,'status':'running','conditions':[]}
                    trials.append(trial);dest=phase_dir/f"p{p['index']}"/f'r{repeat}';dest.mkdir(parents=True)
                    trial['directory']=str(dest.relative_to(directory))
                    try:
                        local={**config,**p};codec=extensions.method(p['method']).codec(local)
                        eligible=np.ones(len(ids),dtype=bool)
                        for bound,lower in zip(config['bounds'],(True,False)):
                            if bound is not None:eligible&=original>=bound+p['strength'] if lower else original<=bound-p['strength']
                        selected=np.flatnonzero(eligible)
                        if len(selected)!=p['carrier_rows'][phase]:raise InputError('载体范围与冻结方案不一致')
                        np.save(dest/'carrier_rows.npy',selected)
                        key=secrets.token_bytes(32);key_path=keys/f"{phase}-p{p['index']}-r{repeat}.bin"
                        with key_path.open('xb') as f:os.chmod(key_path,0o600);f.write(key)
                        trial['key_id']=hashlib.sha256(key).hexdigest()[:16]
                        t=time.perf_counter();marked=original.copy();marked[selected]=codec.embed(original[selected],config['message'].encode(),key,p['strength'],config['repetition'])
                        trial['algorithm_embed_seconds']=time.perf_counter()-t
                        marked_csv(phase_dir/'original.csv',dest/'watermarked.csv',global_column,marked,config['preserve_integer'])
                        if not noncarrier_unchanged(phase_dir/'original.csv',dest/'watermarked.csv',global_column):raise InputError('非嵌入字段被修改')
                        marked=csv_data.read_column(dest/'watermarked.csv',config['column'],len(ids),info['columns'])
                        if config['preserve_integer'] and not np.equal(marked,np.rint(marked)).all():raise InputError('整数约束未保持')
                        for bound,lower in zip(config['bounds'],(True,False)):
                            if bound is not None and np.any(marked<bound if lower else marked>bound):raise InputError('成品超出字段边界')
                        trial['modified_rows']=int(np.count_nonzero(marked!=original));trial['protected_fields_unchanged']=True
                        for condition in plan['research']['conditions']:
                            result={'condition_id':condition['id'],'status':'running'};trial['conditions'].append(result)
                            condition_dir=dest/condition['id'];condition_dir.mkdir()
                            try:
                                seed=purpose.phase_seed(plan['research']['seed'],phase,repeat)
                                if condition['kind']=='clean':a,w=original,marked;meta={}
                                else:
                                    a,am=research.perturb(original,condition,seed,config['preserve_integer'],config['bounds'])
                                    w,wm=research.perturb(marked,condition,seed,config['preserve_integer'],config['bounds']);meta={'original':am,'watermarked':wm}
                                np.savez_compressed(condition_dir/'columns.npz',original=a,watermarked=w)
                                with np.load(condition_dir/'columns.npz',allow_pickle=False) as z:a,w=z['original'],z['watermarked']
                                t=time.perf_counter();detection=extract(codec,w[selected],key,local,plan['watermark']);extract_seconds=time.perf_counter()-t
                                controls={'original':extract(codec,a[selected],key,local,plan['watermark']),
                                    'wrong_key':extract(codec,w[selected],hashlib.sha256(key+b'negative-control').digest(),local,plan['watermark'])}
                                task,pa,pw=task_result(model,x,yy,feature_column,a,w,names)
                                task['total_delta']= {m:task['watermarked'][m]-clean_task['original'][m] if task['watermarked'][m] is not None and clean_task['original'].get(m) is not None else None for m in task['watermarked']}
                                with (condition_dir/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
                                    writer=csv.writer(f);writer.writerow(['row_index','target','original_prediction','watermarked_prediction'])
                                    writer.writerows(zip(map(int,ids),yy.tolist(),pa.tolist(),pw.tolist()))
                                (condition_dir/'extracted_watermark.txt').write_text(detection['extracted_text'] if detection['extracted_text'] is not None else 'UTF-8 无效；实际字节 hex: '+detection['payload_hex'],encoding='utf-8')
                                result.update(status='completed',detection=detection,controls=controls,task=task,
                                    incremental_rmse=research.rmse(w,a),total_rmse=research.rmse(w,original),perturbation=meta,
                                    noise_seed=str(seed),model_sha256=model_sha,scoring_rows_sha256=hash_array(ids),
                                    control_column_sha256=hash_array(a),algorithm_extract_seconds=extract_seconds)
                                # Same phase/repeat/condition across candidates must share its control.
                                for previous in trials[:-1]:
                                    if previous['repeat']!=repeat:continue
                                    other=next((c for c in previous['conditions'] if c['condition_id']==condition['id'] and c['status']=='completed'),None)
                                    if other and other['control_column_sha256']!=result['control_column_sha256']:raise InputError('配对原始扰动控制不一致')
                            except Exception as e:result.update(status='failed',error=str(e)[:600])
                            write_json(condition_dir/'report.json',result)
                            completed+=1;update(progress=5+int(90*completed/plan['estimate']['evaluations']))
                        trial['status']='completed' if all(c['status']=='completed' for c in trial['conditions']) else 'partial'
                    except Exception as e:
                        trial.update(status='failed',error=str(e)[:600]);completed+=len(plan['research']['conditions'])
                    write_json(dest/'trial.json',trial);write_json(phase_dir/'trials.json',trials)
            decisions=purpose.decide(plan,phase,trials);report['decisions'][phase]=decisions
            write_json(phase_dir/'decisions.json',decisions)
            if phase=='selection':
                lock={'created_at':now(),'plan_sha256':csv_data.file_hash(directory/'plan.json'),'model_sha256':model_sha,
                    'partition_sha256':csv_data.file_hash(directory/'partitions.csv'),'decisions_sha256':selection.sha(decisions),
                    'selection_trials_sha256':csv_data.file_hash(phase_dir/'trials.json'),
                    'selected_ids':{k:[r['candidate']['id'] for r in d['results'] if r['status']=='retained'] for k,d in decisions.items()}}
                write_json(directory/'selection_lock.json',lock)
                report['selection_lock_sha256']=csv_data.file_hash(directory/'selection_lock.json')
        report['comparison']=purpose.compare(report['decisions']['selection'],report['decisions']['confirmation'])
        report['resources']={'wall_seconds':time.perf_counter()-started,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'scope':'isolated worker process; wall includes training, embedding, persistence and evaluation; Linux peak RSS includes imports',
            'threads':1,'python':sys.version.split()[0],'numpy':np.__version__}
        report['completed_at']=now();report['status']='completed' if all(r['status']=='completed' for rows in report['trials'].values() for r in rows) else 'partial'
        write_json(directory/'report.json',report);csv_report(directory,report)
        files={str(p.relative_to(directory)):csv_data.file_hash(p) for p in directory.rglob('*') if p.is_file() and 'credentials' not in p.parts and p.name not in ('state.json','worker.log','manifest.json','verification.json')}
        write_json(directory/'manifest.json',{'protocol':purpose.PROTOCOL,'files':files,'engine':plan['engine']})
        verification=verify(directory,deep=False);write_json(directory/'verification.json',verification)
        update(status=report['status'],stage='finished',progress=100,summary=report['comparison'],resources=report['resources'])
    except Exception as e:
        update(status='failed',stage='failed',error=str(e)[:1000]);raise


def verify(directory, deep=False):
    directory=Path(directory);manifest=read_json(directory/'manifest.json')
    for name,expected in manifest['files'].items():
        path=(directory/name).resolve();path.relative_to(directory.resolve())
        if csv_data.file_hash(path)!=expected:raise InputError('产物哈希不一致: '+name)
    for name,expected in manifest['engine'].items():
        if csv_data.file_hash(ROOT/name)!=expected:raise InputError('计算实现版本已改变: '+name)
    plan=read_json(directory/'plan.json');report=read_json(directory/'report.json');lock=read_json(directory/'selection_lock.json')
    if lock['plan_sha256']!=csv_data.file_hash(directory/'plan.json') or lock['model_sha256']!=csv_data.file_hash(directory/'model.npz') or lock['partition_sha256']!=csv_data.file_hash(directory/'partitions.csv'):
        raise InputError('冻结记录绑定不一致')
    if plan['created_at']>lock['created_at'] or lock['created_at']>report['confirmation_started_at']:raise InputError('验收发生在冻结之前')
    splits={name:np.load(directory/(name+'_rows.npy'),allow_pickle=False) for name in ('train',*purpose.PHASES)}
    if len(np.unique(np.concatenate(list(splits.values()))))!=sum(map(len,splits.values())):raise InputError('分区记录发生重叠')
    partitions=list(csv.DictReader((directory/'partitions.csv').open()))
    partition_groups={name:{r['group_id'] for r in partitions if r['partition']==name} for name in splits}
    if any(partition_groups[a]&partition_groups[b] for a in splits for b in splits if a<b):raise InputError('特征／实体组跨越分区')
    decisions={phase:purpose.decide(plan,phase,read_json(directory/phase/'trials.json')) for phase in purpose.PHASES}
    if selection.canonical(decisions)!=selection.canonical(report['decisions']) or selection.sha(decisions['selection'])!=lock['decisions_sha256']:
        raise InputError('筛选判断与冻结记录不一致')
    if selection.canonical(purpose.compare(decisions['selection'],decisions['confirmation']))!=selection.canonical(report['comparison']):raise InputError('策略对照表不一致')
    if lock['selection_trials_sha256']!=csv_data.file_hash(directory/'selection/trials.json'):raise InputError('筛选实验记录改变')
    expected_ids={k:[r['candidate']['id'] for r in d['results'] if r['status']=='retained'] for k,d in decisions['selection'].items()}
    if expected_ids!=lock['selected_ids']:raise InputError('冻结名单与筛选结果不一致')
    if not np.array_equal(np.sort(np.concatenate(list(splits.values()))),np.arange(plan['dataset']['rows'])):
        raise InputError('三个分区未完整覆盖输入数据')
    count=0
    if deep:
        dataset_path=directory.parent.parent/'datasets'/plan['dataset']['id'];info=read_json(dataset_path/'dataset.json')
        if csv_data.file_hash(dataset_path/'input.csv')!=plan['dataset']['input_sha256'] or csv_data.file_hash(dataset_path/'numeric.bin')!=plan['dataset']['numeric_sha256']:
            raise InputError('源数据或数值缓存发生改变')
        data=csv_data.matrix(dataset_path,info);task_spec=plan['configuration']['task']
        yy,names=purpose.targets(dataset_path,info,data,task_spec)
        cols=[info['columns'].index(f) for f in task_spec['features']]
        rebuilt,meta,groups=purpose.split_rows(data,cols,yy,names,task_spec['seed'],purpose.load_ids(dataset_path,info,plan['configuration']['id_column']))
        if meta!=plan['split']:raise InputError('从源数据重建的分区信息不一致')
        for name in rebuilt:np.testing.assert_array_equal(rebuilt[name],splits[name])
        for row in partitions:
            if int(row['group_id'])!=int(groups[int(row['row_index'])]):raise InputError('特征／实体分组标识不一致')
        refit=purpose.numeric.fit(data,cols,yy,splits['train'],len(names) if names else None)
        with np.load(directory/'model.npz',allow_pickle=False) as z:
            for name in ('mean','scale','weight'):np.testing.assert_allclose(refit[name],z[name],rtol=1e-9,atol=1e-11)

        with np.load(directory/'model.npz',allow_pickle=False) as z:model={k:z[k] for k in ('mean','scale','weight')};names=z['classes'].tolist()
        config=plan['configuration'];headers=plan['dataset']['columns'];col=headers.index(config['column']);features=[headers.index(f) for f in config['task']['features']]
        for phase in purpose.PHASES:
            with (directory/phase/'original.csv').open(encoding='utf-8',newline='') as f:
                reader=csv.reader(f);assert next(reader)==headers;raw=list(reader)
            x=np.array([[float(r[j]) for j in features] for r in raw]);yy=np.array([names.index(r[headers.index(config['label_column'])]) if names else float(r[headers.index(config['label_column'])]) for r in raw])
            original=np.array([float(r[col]) for r in raw]);ids=splits[phase];fc=config['task']['features'].index(config['column'])
            for trial in read_json(directory/phase/'trials.json'):
                if trial['status']=='failed':continue
                dest=directory/trial['directory'];local={**config,'method':trial['method'],'strength':trial['strength']};codec=extensions.method(trial['method']).codec(local)
                marked=csv_data.read_column(dest/'watermarked.csv',config['column'],len(ids),headers)
                if not noncarrier_unchanged(directory/phase/'original.csv',dest/'watermarked.csv',col):raise InputError('非载体字段改变')
                selected=np.load(dest/'carrier_rows.npy',allow_pickle=False)
                key=(directory/'credentials'/f"{phase}-p{trial['parameter_index']}-r{trial['repeat']}.bin").read_bytes()
                if hashlib.sha256(key).hexdigest()[:16]!=trial['key_id']:raise InputError('凭据发生改变')
                for result in trial['conditions']:
                    if result['status']!='completed':continue
                    condition=next(c for c in plan['research']['conditions'] if c['id']==result['condition_id'])
                    destc=dest/condition['id'];seed=purpose.phase_seed(plan['research']['seed'],phase,trial['repeat'])
                    if condition['kind']=='clean':a,w=original,marked
                    else:
                        a,_=research.perturb(original,condition,seed,config['preserve_integer'],config['bounds'])
                        w,_=research.perturb(marked,condition,seed,config['preserve_integer'],config['bounds'])
                    with np.load(destc/'columns.npz',allow_pickle=False) as z:
                        np.testing.assert_array_equal(a,z['original']);np.testing.assert_array_equal(w,z['watermarked'])
                    detected=extract(codec,w[selected],key,local,plan['watermark'])
                    if detected!=result['detection']:raise InputError('实际提取与保存记录不同')
                    for name,values,control_key in [('original',a[selected],key),('wrong_key',w[selected],hashlib.sha256(key+b'negative-control').digest())]:
                        if extract(codec,values,control_key,local,plan['watermark'])!=result['controls'][name]:raise InputError('负对照提取与记录不同')
                    for metric,actual in [('incremental_rmse',research.rmse(w,a)),('total_rmse',research.rmse(w,original))]:
                        if not np.isclose(actual,result[metric],rtol=1e-10,atol=1e-12):raise InputError('数据失真复算不一致')
                    task,pa,pw=task_result(model,x,yy,fc,a,w,names)
                    for side in ('original','watermarked','delta'):
                        for k,value in task[side].items():
                            old=result['task'][side][k]
                            if value is None:
                                if old is not None:raise InputError('未定义指标不一致')
                            elif old is None or not np.isclose(value,old,rtol=1e-10,atol=1e-12):raise InputError('任务指标复算不一致')
                    predictions=list(csv.DictReader((destc/'predictions.csv').open()))
                    np.testing.assert_array_equal(ids,[int(r['row_index']) for r in predictions])
                    for values,name in [(yy,'target'),(pa,'original_prediction'),(pw,'watermarked_prediction')]:
                        np.testing.assert_allclose(values,[float(r[name]) for r in predictions],rtol=1e-10,atol=1e-12)
                    count+=1
    return {'status':'verified','deep':deep,'artifact_files':len(manifest['files']),'recomputed_evaluations':count,
            'partition_overlap':0,'frozen_before_confirmation':True,'decision_replay':True,
            'scope':'冻结快照及计算正确性；不能证明未建模依赖不存在或跨数据总体推广'}

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
