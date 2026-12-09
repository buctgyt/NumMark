"""Single-condition local execution with durable artifacts and independent scoring."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

from . import codec, shehab_codec, shehab_codec_v2
from .measurement import measure, score_bits
from .planning import make_plan
from .schemas import ExecutionSpec, PlanSpec
from .storage import Store, InputError, canonical, profile_csv, sha


def sources():
    root=Path(__file__).parent
    result={name:sha((root/name).read_bytes()) for name in
            ('execution.py','codec.py','measurement.py','planning.py','schemas.py','shehab_codec.py','shehab_codec_v2.py')}
    result['shehab_core.py']=sha(shehab_codec.CORE.read_bytes())
    return result


def prepare_execution(store:Store, spec:ExecutionSpec):
    plan=store.plan(spec.plan_id)
    original=store.raw_dataset(plan['dataset']['id'])
    if sha(original)!=plan['dataset']['sha256']:
        raise InputError('方案与原始数据版本不一致',409)
    candidate=next((c for c in plan['candidates'] if c['id']==spec.candidate_id),None)
    if not candidate or candidate['status']!='pending_trial':
        raise InputError('只能执行该方案中前置检查通过的候选',422)
    # Recheck saved plans against current rules, using a fresh profile of raw bytes.
    profile=profile_csv(original,plan['dataset']['name']);profile['id']=plan['dataset']['id']
    current=make_plan(profile,PlanSpec.model_validate(plan['spec']))
    checked=next((c for c in current['candidates'] if c['id']==spec.candidate_id),None)
    if not checked or checked['status']!='pending_trial':
        raise InputError('当前规则检查未通过，请重新保存需求',409)
    if len(spec.message)!=plan['spec']['protection']['message_bits']:
        raise InputError('消息位数必须与已保存方案一致')
    if checked['method']=='Shehab':
        ids=[f['name'] for f in plan['spec']['fields'] if f['role']=='id']
        h,rows,ix=codec.parse_csv(original)
        shehab_codec.primary_keys(rows,ix,h.index(ids[0]))
        if set(spec.message)!={'0','1'}:raise InputError('Shehab 阈值拟合要求原始消息同时包含 0 和 1')
        checked['parameters']={**checked['parameters'],'id_field':ids[0]}
    rule=next(f for f in plan['spec']['fields'] if f['name']==checked['field'])
    bounded=any(rule.get(k) is not None for k in ('value_min','value_max'))
    if checked['method']!='Shehab' and spec.shehab_profile!='native':raise InputError('求解设置仅适用于 Shehab')
    protocol=shehab_codec.PROTOCOL if checked['method']=='Shehab' else codec.PROTOCOL
    if checked['method']=='Shehab' and (bounded or spec.shehab_profile=='training_sd'):
        protocol=shehab_codec_v2.PROTOCOL
        solver=(shehab_codec_v2.settings(store,spec.scale_task_id,original,checked['field'],profile['sha256'])
                if spec.shehab_profile=='training_sd' else dict(profile='native-v2',alpha_f=8.))
        checked['parameters']={**checked['parameters'],'solver_settings':solver,
                               'value_min':rule.get('value_min'),'value_max':rule.get('value_max')}
    key_hash=sha(spec.key.encode('utf-8'));message_hash=sha(spec.message.encode('ascii'))
    source_hashes=sources()
    condition=dict(protocol=protocol,data_sha256=profile['sha256'],method=checked['method'],
        field=checked['field'],parameters=checked['parameters'],
        message_sha256=message_hash,message_bits=len(spec.message),key_sha256=key_hash,
        executor_sources=source_hashes)
    record=dict(kind='watermark_execution',origin_plan_id=plan['id'],candidate_id=checked['id'],
        dataset=plan['dataset'],method=checked['method'],field=checked['field'],parameters=checked['parameters'],
        protocol=protocol,condition=condition,field_constraints=plan['spec']['fields'],metrics=None,artifacts=[],error=None,
        attack_evaluation=dict(status='not_evaluated',seed=20261112,seed_used=False),
        downstream_evaluation=dict(status='not_evaluated'),nrmse_evaluation=dict(status='not_evaluated'),
        overall_requirements='not_evaluated',basic_checks_passed=None,
        auxiliary_information='提取上下文与密钥；不需要原始数据或原始消息',
        key_storage='密钥与消息仅保存在本地数据库的执行私有配置中；报告只包含其 SHA-256',
        environment=dict(python=platform.python_version(),platform=platform.platform()),
        timings_seconds={},note='仅执行无攻击恢复与逐字段数值检查；不是全部保护与用途要求通过。')
    private=dict(message=spec.message,key=spec.key)
    # Changes to planning/scoring or another adapter do not change a saved watermark.
    # Re-assess current field constraints separately in results_for_plan.
    relevant=['codec.py']
    if checked['method']=='Shehab':relevant+=['shehab_codec.py','shehab_core.py']
    if protocol==shehab_codec_v2.PROTOCOL:relevant+=['shehab_codec_v2.py']
    with store.connect() as db:
        previous=db.execute('SELECT payload FROM executions ORDER BY rowid').fetchall()
    for (payload,) in previous:
        old=store.checked_record(payload);oc=old['condition']
        if ({k:v for k,v in oc.items() if k!='executor_sources'}=={k:v for k,v in condition.items() if k!='executor_sources'}
                and all(oc['executor_sources'].get(k)==source_hashes.get(k) for k in relevant)):
            return store.reserve_execution(old['condition_sha256'],record,private,plan['id'],checked['id'])
    return store.reserve_execution(sha(canonical(condition).encode()),record,private,plan['id'],checked['id'])


def results_for_plan(store:Store, plan_id:str):
    """Reuse measurements across requirements; recheck constraints without re-embedding."""
    plan=store.plan(plan_id)
    links=store.executions_for_plan(plan_id)
    for link in links:
        record=link['record'];link['assessment']=None
        if record['status']!='completed':continue
        assessment=store.assessment(plan_id,record['id'])
        if assessment is None:
            distortion=measure(store.raw_dataset(plan['dataset']['id']),store.artifact(record['id'],'watermarked.csv'),
                plan['spec']['fields'],record['field'])
            assessment=store.save_assessment(plan_id,record['id'],dict(plan_id=plan_id,execution_id=record['id'],
                plan_sha256=plan['record_sha256'],execution_sha256=record['record_sha256'],distortion=distortion,
                basic_checks_passed=distortion['constraints_passed'] and record['metrics']['recovery']['ber']==0,
                overall_requirements='not_evaluated'))
        link['assessment']=assessment
    return links


def execute(store:Store, identity:str):
    record=store.execution(identity)
    if record['status']!='running':return
    timings={};started=time.perf_counter();stage='embedding'
    try:
        private=store.execution_private(identity)
        if (sha(private['message'].encode('ascii'))!=record['condition']['message_sha256'] or
                sha(private['key'].encode('utf-8'))!=record['condition']['key_sha256'] or
                len(private['message'])!=record['condition']['message_bits']):
            raise InputError('消息或密钥与已登记指纹不一致，本次任务停止。')
        if sources()!=record['condition']['executor_sources']:
            raise InputError('执行代码已改变，本次任务停止；未重复运行')
        original=store.raw_dataset(record['dataset']['id'])
        store.update_execution(identity,phase=stage)
        tick=time.perf_counter()
        diagnostics=None
        if record['protocol']==shehab_codec_v2.PROTOCOL:
            output,context,diagnostics=shehab_codec_v2.encode(original,field=record['field'],message=private['message'],key=private['key'],**record['parameters'])
        elif record['method']=='Shehab':
            output,context=shehab_codec.encode(original,field=record['field'],strength=record['parameters']['strength'],
                message=private['message'],key=private['key'],id_field=record['parameters']['id_field'])
        else:
            output,context=codec.encode(original,method=record['method'],field=record['field'],
                strength=record['parameters']['strength'],message=private['message'],key=private['key'])
        timings['embed_and_serialize']=time.perf_counter()-tick
        stage='saving';store.update_execution(identity,phase=stage)
        tick=time.perf_counter()
        artifact=store.save_artifact(identity,'watermarked.csv',output)
        store.update_execution(identity,artifacts=[artifact])
        # Reload only after the SQLite transaction has committed.
        persisted=store.artifact(identity,'watermarked.csv')
        timings['save_and_reload']=time.perf_counter()-tick
        context_artifact=store.save_artifact(identity,'extraction_context.json',
            (json.dumps(context,ensure_ascii=False,indent=2)+'\n').encode())
        store.update_execution(identity,artifacts=[artifact,context_artifact],extraction_context=context)
        stage='extracting';store.update_execution(identity,phase=stage)
        tick=time.perf_counter()
        extracted=(shehab_codec_v2.extract if record['protocol']==shehab_codec_v2.PROTOCOL else shehab_codec.extract if record['method']=='Shehab' else codec.extract)(persisted,context,private['key'])
        timings['extract']=time.perf_counter()-tick
        extracted_artifact=store.save_artifact(identity,'extracted_bits.json',
            (json.dumps({'bits':extracted,'message_length':len(extracted)})+'\n').encode())
        artifacts=[artifact,context_artifact,extracted_artifact]
        if diagnostics is not None:
            artifacts.append(store.save_artifact(identity,'solver_diagnostics.json',(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n').encode()))
        store.update_execution(identity,artifacts=artifacts)
        stage='scoring';store.update_execution(identity,phase=stage)
        tick=time.perf_counter()
        recovery=score_bits(private['message'],extracted)
        distortion=measure(original,persisted,record['field_constraints'],record['field'])
        timings['score_and_constraints']=time.perf_counter()-tick
        timings['total']=time.perf_counter()-started
        store.update_execution(identity,status='completed',phase='completed',
            metrics=dict(recovery=recovery,distortion=distortion),
            artifacts=artifacts,timings_seconds=timings,
            basic_checks_passed=recovery['ber']==0 and distortion['constraints_passed'])
    except Exception as exc:
        timings['total']=time.perf_counter()-started
        reason=exc.message if isinstance(exc,InputError) else '执行器内部异常；本次记录保留，不自动重试。'
        store.update_execution(identity,status='failed',phase=stage,error=reason,timings_seconds=timings)
