"""Structural preflight only. This module never imports a watermark executor."""
from __future__ import annotations

import hashlib
import math
from .catalog import catalog
from .schemas import PlanSpec
from .storage import InputError, canonical

PROTECTED_ROLES={'id','target','time','coordinate'}
STATUS_LABELS={'pending_trial':'待试验','blocked':'条件不符合','needs_information':'待补充条件','not_integrated':'接口未接入'}


def check(code,status,reason,field=None):
    return dict(code=code,status=status,reason=reason,field=field)


def make_plan(dataset:dict,spec:PlanSpec):
    capabilities=catalog();methods={m['id']:m for m in capabilities['methods']}
    stats={f['name']:f for f in dataset['fields']};rules={f.name:f for f in spec.fields}
    if set(stats)!=set(rules):
        raise InputError('字段清单必须与已登记数据完全一致；不接受不存在、遗漏或重复的字段')
    if any(m.method not in methods for m in spec.methods):
        raise InputError('存在未登记的方法标识')
    utility=spec.utility
    if set(utility.feature_columns)-set(stats) or utility.target_column and utility.target_column not in stats:
        raise InputError('任务字段必须来自当前数据集')
    global_checks=[]
    unknown=[f.name for f in spec.fields if f.permission=='unknown']
    if unknown:
        global_checks.append(check('field_permissions','needs_information','请确认所有字段的修改权限：'+', '.join(unknown[:10])))
    else:
        global_checks.append(check('field_permissions','pass','全部字段权限已明确登记'))
    for f in spec.fields:
        if f.role in PROTECTED_ROLES and f.permission=='allow':
            global_checks.append(check('protected_role','blocked',f'{f.name} 标为标识、目标、时间或坐标字段，不能同时允许修改',f.name))
        if f.permission=='allow' and f.max_abs_change is None:
            global_checks.append(check('distortion_budget','needs_information',f'{f.name} 缺少单值最大改变量预算（原始字段单位）',f.name))
    allowed=[f for f in spec.fields if f.permission=='allow']
    if not allowed:
        global_checks.append(check('no_carrier','needs_information' if unknown else 'blocked','尚未指定任何允许修改的字段'))
    if spec.protection.task!='message':
        global_checks.append(check('protection_task','not_integrated','当前前置检查只接入消息恢复；存在性检测和零水印不能套用 BER'))
    if utility.nrmse_max is not None:
        global_checks.append(check('nrmse_requirement','pass','已登记总 NRMSE 上限；实际值须在试验后计算'))
    if utility.downstream_task!='none':
        if not utility.task_reference.strip():
            global_checks.append(check('task_reference','needs_information','请登记任务或模型的引用名称；此处只保存引用，不加载或执行模型'))
        if not utility.feature_columns:
            global_checks.append(check('task_features','needs_information','请指定下游任务使用的输入列'))
        if utility.downstream_task in ('classification','regression') and not utility.target_column:
            global_checks.append(check('task_target','needs_information','分类或回归任务需要指定目标列'))
        if utility.target_column:
            target=rules[utility.target_column]
            if target.permission!='protect' or target.role!='target':
                global_checks.append(check('target_protection','blocked','任务目标列必须标为目标字段并禁止修改',target.name))
            if target.name in utility.feature_columns:
                global_checks.append(check('target_leakage','blocked','任务目标列不能同时列为模型输入特征',target.name))
        if utility.task_loss_max is not None:
            global_checks.append(check('task_loss_requirement','pass','已登记任务指标阈值，尚未计算任务影响'))
    elif utility.target_column or utility.feature_columns or utility.task_reference or utility.task_loss_max is not None:
        global_checks.append(check('task_unspecified','blocked','填写了任务约束但未选择任务类型'))
    planned=sum(len(m.parameters)*max(1,len(allowed)) if methods[m.method]['preflight_supported'] else 1 for m in spec.methods)
    if planned>128:
        raise InputError('本版一次最多生成 128 组候选，请减少字段或参数点')
    candidates=[]
    for grid in spec.methods:
        meta=methods[grid.method]
        if not meta['preflight_supported']:
            candidates.append(dict(id='c_'+hashlib.sha256(grid.method.encode()).hexdigest()[:16],method=grid.method,field=None,parameters={},
                status='not_integrated',checks=[check('method_adapter','not_integrated',meta['implementation_note'])],
                capacity=None,metrics=None,execution_ready=False))
            continue
        for field in allowed or [None]:
            for strength in grid.parameters:
                checks=list(global_checks)
                capacity=None
                if not math.isfinite(strength) or strength<=0 or strength>1e6:
                    checks.append(check('parameter_range','blocked','参数须大于 0 且不超过本接口检查范围 1,000,000'))
                if field is not None:
                    f=stats[field.name]
                    if not f['complete_numeric']:
                        checks.append(check('numeric_values','blocked',f"{field.name} 有缺失 {f['missing']}、非数值 {f['non_numeric']}、非有限值 {f['nonfinite']}；本版不自动填补或删除",field.name))
                    else:
                        checks.append(check('numeric_values','pass',f'{field.name} 为完整有限数值列',field.name))
                    if field.value_min is not None or field.value_max is not None:
                        outside=(field.value_min is not None and f['minimum'] is not None and f['minimum']<field.value_min) or (field.value_max is not None and f['maximum'] is not None and f['maximum']>field.value_max)
                        checks.append(check('value_interval','blocked' if outside or not f['complete_numeric'] else 'pass',
                            '原始字段不满足登记的数值范围；不自动修正' if outside or not f['complete_numeric'] else '已登记数值范围，保存水印数据后逐值检查；前置通过不保证输出通过',field.name))
                    if max(abs(f['minimum'] or 0),abs(f['maximum'] or 0))>1e12:
                        checks.append(check('numeric_range','blocked','字段绝对值超过当前数值接口的 1e12 检查范围',field.name))
                    if field.preserve_integer and f['kind']!='integer':
                        checks.append(check('integer_preservation','blocked','要求保持整数，但原始列并非完整整数列；不自动取整',field.name))
                    if grid.method=='QIM' and field.preserve_integer and strength!=int(strength):
                        checks.append(check('integer_step','blocked','整数 QIM 要求整数间隔',field.name))
                    if grid.method=='LSB' and (f['kind']!='integer' or not field.preserve_integer):
                        checks.append(check('integer_carrier','blocked','LSB 需要完整整数列，并启用保持整数',field.name))
                    if grid.method=='LSB' and strength!=1:
                        checks.append(check('lsb_step','blocked','当前整数最低位替换只接受步长 1',field.name))
                    if grid.method=='Shehab':
                        ids=[r for r in spec.fields if r.role=='id']
                        if len(ids)!=1 or ids[0].permission!='protect':
                            checks.append(check('stable_id','blocked','Shehab 需要一个禁止修改的稳定标识字段；执行时核验非空且唯一'))
                        if field.preserve_integer:
                            checks.append(check('shehab_real','blocked','当前 Shehab 连续优化实现不保证整数保持',field.name))
                        if dataset['row_count']>20000 or spec.protection.message_bits>256:
                            checks.append(check('shehab_limit','blocked','Shehab 当前接口最多 20,000 行和 256 个消息位'))
                        if dataset['row_count']<10*max(128,spec.protection.message_bits):
                            checks.append(check('shehab_groups','blocked','记录数不足以支持每组至少 10 行的必要条件；不会自动增加或填补记录'))
                    bound=1 if grid.method=='LSB' else strength
                    if field.max_abs_change is not None:
                        if bound>field.max_abs_change:
                            checks.append(check('parameter_budget','blocked',f'该原语的理论最大位移 {bound:g} 超过单值预算 {field.max_abs_change:g}；这是保守前置规则，不是实测失真',field.name))
                        else:
                            checks.append(check('parameter_budget','pass',f'理论位移界 {bound:g} ≤ 单值预算 {field.max_abs_change:g}；实际改变量尚未测量',field.name))
                    available=f['finite'] if f['complete_numeric'] else 0
                    capacity=dict(available_cells=available,requested_bits=spec.protection.message_bits,
                        kind='necessary_carrier_count_only',effective_capacity_bits=None)
                    if available<spec.protection.message_bits:
                        checks.append(check('carrier_count','blocked',f'当前列有 {available} 个完整数值单元，少于 {spec.protection.message_bits} 个消息位；按逐值载体规则不能进入试验',field.name))
                    else:
                        checks.append(check('carrier_count','pass',f'{available} 个载体单元 ≥ {spec.protection.message_bits} 个消息位；只是必要条件，不代表可恢复容量',field.name))
                statuses={c['status'] for c in checks}
                status='blocked' if 'blocked' in statuses else 'not_integrated' if 'not_integrated' in statuses else 'needs_information' if 'needs_information' in statuses else 'pending_trial'
                ident=canonical([grid.method,field.name if field else None,strength])
                candidates.append(dict(id='c_'+hashlib.sha256(ident.encode()).hexdigest()[:16],method=grid.method,
                    field=field.name if field else None,parameters={'strength':strength},parameter_unit=meta['parameter_unit'],
                    status=status,checks=checks,capacity=capacity,metrics=None,execution_ready=False,
                    scope_note='只检查本列；其他列须保持不变。未调用旧编码器或任何水印实现。'))
    summaries=[]
    for grid in spec.methods:
        subset=[c for c in candidates if c['method']==grid.method]
        counts={s:sum(c['status']==s for c in subset) for s in STATUS_LABELS}
        status=next((s for s in ('pending_trial','needs_information','not_integrated','blocked') if counts[s]),'needs_information')
        summaries.append(dict(method=grid.method,status=status,counts=counts,candidate_count=len(subset)))
    pending=['提交执行时固定原始消息与密钥','攻击与用途须分别登记评价；待试验不代表指标已测']
    if utility.downstream_task!='none':pending.append('绑定并验证任务或模型引用、共同评分目标与评分范围')
    return dict(kind='candidate_plan',schema_version=1,dataset=dict(id=dataset['id'],name=dataset['name'],sha256=dataset['sha256'],version=dataset['version']),
        spec=spec.model_dump(),global_checks=global_checks,candidates=candidates,method_summaries=summaries,
        execution_enabled=True,experiments_run=0,metrics=None,catalog=capabilities,
        pending_execution_requirements=pending,
        note='待试验仅表示通过当前前置检查；没有产生水印数据、BER、用途指标或推荐排名。')
