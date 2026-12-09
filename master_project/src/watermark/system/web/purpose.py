"""Frozen-use protocol: clean training, selection, then untouched confirmation.

No existing experiment engine is modified. Identical feature vectors and repeated
entity IDs remain together. Confirmation never feeds back into candidate selection.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import numpy as np

from . import classification_task as numeric, extensions, qim_text, research, selection
from .service import InputError

PROTOCOL = 'purpose-select-confirm-v1'
STRATEGIES = {'ber': '仅 BER', 'distortion': 'BER＋数据失真', 'purpose': 'BER＋完整用途要求'}
PHASES = ('selection', 'confirmation')


def targets(directory, info, data, task):
    if extensions.task(task).kind == 'classification':
        return numeric.targets(Path(directory)/'input.csv',info,task['label'])
    return np.asarray(data[:,info['columns'].index(task['label'])]), []


def split_rows(data, columns, y, classes, seed, id_values=None):
    """Approximate 60/20/20 by groups, with deterministic class strata."""
    _, inverse = numeric.feature_groups(data,columns)
    count=int(inverse.max())+1
    parents=np.arange(count)
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=int(parents[i])
        return i
    if id_values is not None:
        first={}
        for row,value in enumerate(id_values):
            if not value.strip():raise InputError('作为实体分组依据的 ID 不能为空')
            group=int(inverse[row])
            if value in first:parents[root(group)]=root(first[value])
            else:first[value]=group
    roots=np.array([root(int(g)) for g in inverse])
    unique,groups=np.unique(roots,return_inverse=True)
    if len(unique)<6:raise InputError('用途实验至少需要 6 个不同的特征／实体组')
    strata=np.zeros(len(unique),dtype=int)
    mixed=0
    if classes:
        counts=np.zeros((len(unique),len(classes)),dtype=int)
        np.add.at(counts,(groups,y),1)
        strata=counts.argmax(axis=1);mixed=int(((counts>0).sum(axis=1)>1).sum())
    rng=np.random.default_rng(seed);assigned=np.zeros(len(unique),dtype=int)
    for label in np.unique(strata):
        ids=np.flatnonzero(strata==label)
        if len(ids)<3:raise InputError('每个分层至少需要 3 个不同的特征／实体组以分离训练、筛选和验收')
        rng.shuffle(ids);n=max(1,min((len(ids)-1)//2,round(len(ids)*.2)))
        assigned[ids[:n]]=1;assigned[ids[n:2*n]]=2
    splits={name:np.flatnonzero(assigned[groups]==i) for i,name in enumerate(('train',*PHASES))}
    if classes and any(set(np.unique(y[ix]))!=set(range(len(classes))) for ix in splits.values()):
        raise InputError('当前按组划分不能让三个分区都覆盖所有类别，请提供更多样本或调整分组设置')
    meta={'policy':'60/20/20 grouped; identical features + repeated IDs stay together; classification stratified by group-majority label',
        'seed':seed,'row_counts':{k:len(v) for k,v in splits.items()},'unique_groups':len(unique),
        'mixed_label_groups':mixed,'group_overlap':0,'classes':classes,
        'scope':'固定数据与模型上的独立留出验收；不是独立来源样本或跨总体保证'}
    if classes:meta['class_counts']={k:np.bincount(y[ix],minlength=len(classes)).tolist() for k,ix in splits.items()}
    return splits,meta,groups


def load_ids(directory, info, column):
    if not column:return None
    with (Path(directory)/'input.csv').open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        return [row[column] for row in reader]


def validate_purpose(spec, task):
    required={'title','rationale','task_metric','task_limit','ber_limit','distortion_limit','summary_mode'}
    if not isinstance(spec,dict) or set(spec)!=required:raise InputError('用途要求字段不完整或含未知字段')
    for key,maximum in [('title',120),('rationale',2000)]:
        if not isinstance(spec[key],str) or not spec[key].strip() or len(spec[key])>maximum:
            raise InputError('请填写用途名称和阈值依据（可标注为探索性示例）')
    metrics={m['id']:m for m in extensions.task(task).metrics}
    if not isinstance(spec['task_metric'],str) or spec['task_metric'] not in metrics:raise InputError('用途任务指标无效')
    for k in ('task_limit','ber_limit','distortion_limit'):
        if not selection.finite(spec[k]) or spec[k]<0:raise InputError('用途上限须为有限非负数')
    if spec['ber_limit']>1:raise InputError('BER 上限需在 0–1 之间')
    if spec['summary_mode'] not in ('mean','observed_max'):raise InputError('统计方式无效')
    return {**spec,'task_metric_schema':metrics[spec['task_metric']]}


def inspect(service, body):
    if not isinstance(body,dict) or set(body)!={'configuration','parameters','research','purpose'}:
        raise InputError('请提交数据任务配置、候选参数、重复扰动和用途要求')
    c=body['configuration'];allowed={'dataset_id','column','message','repetition','task','label_column','id_column','protected_columns','preserve_integer','bounds'}
    if not isinstance(c,dict) or set(c)!=allowed:raise InputError('用途实验配置字段无效')
    info,data=service._ready(c['dataset_id'],verify=True)
    adapter=extensions.task(c['task'])
    if adapter.kind not in ('classification','regression'):raise InputError('用途实验需选择通用分类或回归任务')
    task=adapter.validate(info,c['task'])
    if task['label']!=c['label_column'] or c['id_column'] in task['features']:raise InputError('目标配置须一致，ID 不能作为特征')
    payload=qim_text.encode_message(c['message']);frame=qim_text.framing(len(payload),c['repetition'])
    ps=body['parameters']
    if not isinstance(ps,list) or not 1<=len(ps)<=8:raise InputError('用途实验需 1–8 组候选参数')
    seen=set();parameters=[];roles=None
    # Validate roles before reading a user-selected ID column or building groups.
    if not isinstance(c['id_column'],str) or (c['id_column'] and c['id_column'] not in info['columns']):
        raise InputError('实体 ID 字段不存在')
    y,names=targets(service._dataset_dir(info['id']),info,data,task)
    columns=[info['columns'].index(f) for f in task['features']]
    splits,split,groups=split_rows(data,columns,y,names,task['seed'],load_ids(service._dataset_dir(info['id']),info,c['id_column']))
    for index,p in enumerate(ps,1):
        if not isinstance(p,dict) or set(p)!={'method','strength'} or not isinstance(p['method'],str) or not selection.finite(p['strength']):
            raise InputError('候选参数需包含 method 与有限 strength')
        key=(p['method'],p['strength'])
        if key in seen:raise InputError('候选参数不能重复')
        seen.add(key)
        selected,roles=service._selection_generic(info,data,{**c,**p})
        sizes={phase:int(np.isin(splits[phase],selected).sum()) for phase in PHASES}
        if min(sizes.values())<frame['coded_bits']:
            raise InputError(f"{p['method']} {p['strength']}: 筛选／验收载体 {sizes['selection']}/{sizes['confirmation']}，水印编码需 {frame['coded_bits']}；请缩短消息、减少编码重复或增加数据")
        parameters.append({**p,'index':index,'carrier_rows':sizes})
    spec=research.validate(body['research'],roles['preserve_integer'],len(parameters)*2)
    spec['key_policy']='independent_saved_random_key_per_phase_parameter_repeat'
    spec['noise_policy']='PCG64 shared vector per phase/repeat; selection and confirmation use independent domain-separated seeds'
    purpose=validate_purpose(body['purpose'],task)
    if c['column'] not in task['features']:raise InputError('用途实验的嵌入字段需进入任务特征，才能检验下游影响')
    # Task's legacy test_fraction is not used by this three-part protocol.
    checked={**c,**roles,'task':task}
    return dict(protocol=PROTOCOL,configuration=checked,parameters=parameters,research=spec,purpose=purpose,
                dataset={'id':info['id'],'filename':info['filename'],'rows':info['rows'],'columns':info['columns'],
                         'input_sha256':info['sha256'],'numeric_sha256':info['numeric_sha256']},
                split=split,watermark=frame,
                estimate={'embeddings':spec['trial_count'],'evaluations':spec['evaluation_count'],
                          'artifact_bytes':int(spec['trial_count']*(Path(service._dataset_dir(info['id']))/'input.csv').stat().st_size*2+spec['evaluation_count']*max(split['row_counts'][x] for x in PHASES)*120+info['rows']*len(task['features'])*32)},
                notes=['用途要求与参数在执行前固定，所有选择名单在独立验收前保存并绑定哈希。',
                       '训练仅使用干净训练分区；三个分区按相同特征和实体 ID 分组，独立验收全部候选以保留失败及基线对照。',
                       '独立验收不会自动修改阈值、参数或筛选名单；再次使用同一留出结果调参将失去本次确认性解释。',
                       '此划分用于表格推断。时间序列、空间外推或其他依赖结构需要另行设计分区。'])


def primary_loss(task, schema):
    value=task['delta'].get(schema['id'])
    if value is None:return None
    return float(value*(-1 if schema['higher_is_better'] else 1)*(100 if schema['unit']=='fraction' else 1))


def phase_seed(seed,phase,repeat):
    return int.from_bytes(hashlib.sha256(f'{PROTOCOL}/{seed}/{phase}/{repeat}'.encode()).digest()[:8],'big')


def constraints(plan, strategy):
    purpose=plan['purpose'];items=[]
    for condition in plan['research']['conditions']:
        key=condition['id']
        items.append({'metric':key+':ber','limit':0 if key=='clean' else purpose['ber_limit']})
        if strategy in ('distortion','purpose'):
            items.append({'metric':key+':distortion','limit':purpose['distortion_limit']})
        if strategy=='purpose':items.append({'metric':key+':task_loss','limit':purpose['task_limit']})
    return items


def evidence(plan, phase, trials):
    candidates=[];task_metric=plan['purpose']['task_metric_schema']
    for p in plan['parameters']:
        rows=[r for r in trials if r['parameter_index']==p['index']]
        mm={};complete=all(r['status']=='completed' for r in rows) and len(rows)==plan['research']['repeats']
        for condition in plan['research']['conditions']:
            key=condition['id'];values=[next((x for x in r.get('conditions',[]) if x['condition_id']==key and x['status']=='completed'),None) for r in rows]
            good=[x for x in values if x]
            for suffix,label,unit,observed in [
              ('ber','消息 BER','0–1',[x['detection']['payload_ber'] for x in good]),
              ('distortion','配对数据失真 RMSE','嵌入字段单位',[x['incremental_rmse'] for x in good]),
              ('task_loss','配对 '+task_metric['name']+' 损失','百分点' if task_metric['unit']=='fraction' else '目标单位' if task_metric['unit']=='target_units' else '无量纲',[primary_loss(x['task'],task_metric) for x in good])]:
                mm[key+':'+suffix]=selection.metric(condition['name']+' · '+label,unit,observed,expected=plan['research']['repeats'],scope='input' if suffix!='task_loss' else 'full',source=f'{phase}/trials.json')
        candidates.append(dict(id=str(p['index']),dataset=plan['dataset']['id'],dataset_name=plan['dataset']['filename'],
            method=p['method'],group=plan['id']+'/'+phase,input_rows=plan['split']['row_counts'][phase],input_sha256=plan['dataset']['input_sha256'],
            message_bits=plan['watermark']['payload_bits'],original_required=False,parameter_summary=f"{p['method']} · {p['strength']}",parameters=p,
            known_fields=plan['dataset']['columns'],modified_fields=[plan['configuration']['column']] if any(r.get('modified_rows',0)>0 for r in rows) else [],
            fields_complete=complete,scope_counts={'full':[plan['split']['row_counts'][phase]]},dependency=None,metrics=mm,
            evidence={'phase':phase,'plan_id':plan['id']}))
    return dict(source={'kind':'purpose','id':plan['id'],'phase':phase},candidates=candidates,notes=plan['notes'])


def decide(plan, phase, trials):
    e=evidence(plan,phase,trials)
    return {strategy:selection.evaluate(e,{'dataset':plan['dataset']['id'],'summary_mode':plan['purpose']['summary_mode'],
        'constraints':constraints(plan,strategy),'protected_fields':plan['configuration']['protected_columns'] if strategy=='purpose' else []}) for strategy in STRATEGIES}


def compare(locked, confirmation):
    confirmed={r['candidate']['id']:r for r in confirmation['purpose']['results']}
    rows=[]
    for strategy,decision in locked.items():
        kept=[r['candidate']['id'] for r in decision['results'] if r['status']=='retained']
        counts={s:sum(confirmed[k]['status']==s for k in kept) for s in selection.STATES}
        rows.append(dict(strategy=strategy,name=STRATEGIES[strategy],selected_ids=kept,selected_count=len(kept),
            confirmed_count=counts['retained'],violated_count=counts['excluded'],unknown_count=counts['insufficient'],
            confirmed_fraction=counts['retained']/len(kept) if kept else None,
            confirmation_rule='所有策略均按同一完整用途要求验收；空候选不计为100%成功'))
    return rows
