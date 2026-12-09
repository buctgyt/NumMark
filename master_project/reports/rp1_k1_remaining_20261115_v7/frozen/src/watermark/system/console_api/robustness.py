"""Attack saved products once; keep measurements separate from user thresholds."""
import json
import inspect
import time
from pathlib import Path
from . import attacks, codec, shehab_codec, shehab_codec_v2
from .execution import results_for_plan
from .measurement import score_bits
from .storage import InputError, Store, canonical, sha


def sources():
    root=Path(__file__).parent
    result={name:sha((root/name).read_bytes()) for name in
            ('attacks.py','robustness.py','robustness_storage.py','codec.py','measurement.py','shehab_codec.py','shehab_codec_v2.py')}
    result['shehab_core.py']=sha(shehab_codec.CORE.read_bytes())
    return result


def donor_check(store,plan,donor_id,fields):
    if donor_id is None:return None
    original=store.dataset(plan['dataset']['id']);donor=store.dataset(donor_id)
    if donor['sha256']==original['sha256']:raise InputError('供体不能是当前输入数据')
    headers=[f['name'] for f in original['fields']]
    if [f['name'] for f in donor['fields']]!=headers:raise InputError('供体须具有相同字段和列顺序')
    ids=[f['name'] for f in plan['spec']['fields'] if f['role']=='id']
    if len(ids)!=1:raise InputError('使用供体前须在数据需求中指定一个唯一标识字段，以检查输入与供体不重叠')
    col=headers.index(ids[0]);sets=[]
    for identity in (original['id'],donor_id):
        _,rows,indices=codec.parse_csv(store.raw_dataset(identity))
        values=[rows[i][col].strip() for i in indices]
        if any(not v for v in values) or len(values)!=len(set(values)):raise InputError('输入和供体的标识字段均须非空且唯一')
        sets.append(set(values))
    if sets[0]&sets[1]:raise InputError('输入与供体存在重叠标识，不能作为独立供体')
    for f in donor['fields']:
        if f['name'] in fields and not f['complete_numeric']:raise InputError('供体的攻击属性须为完整有限数值列')
    return dict(id=donor_id,sha256=donor['sha256'],name=donor['name'],row_count=donor['row_count'],
                id_field=ids[0],disjoint_check='unique trimmed public IDs; disjoint from input; not semantic provenance verification')


def prepare_plan(store,rs,spec):
    plan=store.plan(spec.plan_id)
    if plan['spec']['protection']['task']!='message':raise InputError('当前攻击接口仅支持消息 BER 评价')
    profile=store.dataset(plan['dataset']['id'])
    numeric={f['name'] for f in profile['fields'] if f['complete_numeric']}
    fields=[f['name'] for f in plan['spec']['fields'] if f['permission']=='allow' and f['role']=='attribute' and f['name'] in numeric]
    if not fields:raise InputError('未登记可攻击的完整数值属性')
    donor=donor_check(store,plan,spec.donor_dataset_id,fields)
    requirements=sorted([r.model_dump() for r in spec.requirements],key=lambda x:(x['attack'],x['intensity_percent']))
    return rs.save_plan(dict(plan_id=plan['id'],plan_sha256=plan['record_sha256'],dataset=plan['dataset'],
        row_count=profile['row_count'],fields=fields,donor=donor,requirements=requirements,
        requirements_scope='本次攻击计划的保护要求；不覆盖候选方案的原始要求',
        protocol=attacks.PROTOCOL,seed=attacks.SEED,sources=sources(),
        definitions=attacks.DEFINITIONS,mixed_percentages=attacks.MIX,
        unit='完整记录；强度按原始行数计算并向下取整',
        attacker_access='水印 CSV、公开字段与行位置、独立供体；不使用密钥、真实消息或载体位置',
        sampler='SHA-256 输入文件哈希、行索引及固定种子；相同输入共享位置；供体映射另含供体哈希',
        historical_relation='沿用五类攻击语义、强度与混合比例；任意 CSV 使用新采样协议，不合并历史结果。',
        scope='仅已登记条件的保护筛选；不代表用途或全部需求通过'))


def issue(ap,record,requirement):
    if ap['sources']!=sources():return 'not_evaluated','攻击实现已更新，请重新登记攻击计划；旧结果保留。'
    if record['protocol'] not in (codec.PROTOCOL,shehab_codec.PROTOCOL,shehab_codec_v2.PROTOCOL) or record['condition']['executor_sources'].get('codec.py')!=sources()['codec.py']:
        return 'unsupported','提取器版本与水印产物不匹配；未改用其他提取器。'
    if record['method']=='Shehab' and (record['condition']['executor_sources'].get('shehab_codec.py')!=sources()['shehab_codec.py'] or record['condition']['executor_sources'].get('shehab_core.py')!=sources()['shehab_core.py']):
        return 'unsupported','Shehab 提取器版本不匹配'
    if record['protocol']==shehab_codec_v2.PROTOCOL and record['condition']['executor_sources'].get('shehab_codec_v2.py')!=sources()['shehab_codec_v2.py']:
        return 'unsupported','Shehab v2 提取器版本不匹配'
    if requirement['attack'] in ('delete','multifaceted') and record['method']!='Shehab':
        return 'unsupported','当前逐值提取器依赖原始行数和位置，不支持删除后压紧；不补零或提供原位置映射。'
    if requirement['attack'] in ('update','replace','multifaceted') and ap['donor'] is None:
        return 'not_evaluated','缺少独立供体；请上传同表头且标识不重叠的 CSV 后另存攻击计划。'
    if ap['row_count']*requirement['intensity_percent']//100==0:
        return 'not_evaluated','当前行数与强度取整后影响 0 行，不记作攻击测量。'
    return None,None


def condition(ap,record,requirement):
    donor=ap['donor'] if requirement['attack'] in ('update','replace','multifaceted') else None
    artifact=next(a for a in record['artifacts'] if a['name']=='watermarked.csv')
    return dict(protocol=ap['protocol'],execution_id=record['id'],execution_sha256=record['record_sha256'],
        watermark_sha256=artifact['sha256'],data_sha256=ap['dataset']['sha256'],row_count=ap['row_count'],
        fields=ap['fields'],donor=donor,attack=requirement['attack'],intensity_percent=requirement['intensity_percent'],
        seed=ap['seed'],sources=ap['sources'])


def existing_run(rs,c):
    """Reuse unchanged transforms/extractors and the verified legacy BER scorer."""
    exact=rs.find(sha(canonical(c).encode()))
    if exact is not None:return exact
    # Legacy v5/v6 scorer is byte-identical; unrelated range checks changed later.
    score_hash='a6847ea4d6150223ca2834147e40c84d6269925ea797528413cf4bdeeee6fecb'
    if sha(inspect.getsource(score_bits).encode())!=score_hash:return None
    with rs.store.connect() as db:rows=db.execute('SELECT payload FROM robustness_runs ORDER BY rowid').fetchall()
    for (payload,) in rows:
        r=rs.store.checked_record(payload);old=r['condition']
        if {k:v for k,v in old.items() if k!='sources'}!={k:v for k,v in c.items() if k!='sources'}:continue
        if old['sources'].get('measurement.py') not in (c['sources']['measurement.py'],'5c26e9951a52f46ea8694246065c07cd151f9714e9de78b0d34b833fe5e78034'):continue
        relevant=['attacks.py','codec.py','shehab_codec.py','shehab_core.py']
        if 'shehab_codec_v2.py' in old['sources']:relevant.append('shehab_codec_v2.py')
        if all(old['sources'].get(k)==c['sources'].get(k) for k in relevant):return r
    return None


def prepare_runs(store,rs,ap_id,spec):
    ap=rs.plan(ap_id);links={l['record']['id']:l for l in results_for_plan(store,ap['plan_id'])}
    # Validate the whole request before reserving any background work.
    for identity in spec.execution_ids:
        if identity not in links:raise InputError('执行记录未关联到当前候选方案',422)
        if links[identity]['record']['status']!='completed':raise InputError('须先完成水印嵌入与无攻击测量',409)
    if ap['sources']!=sources():raise InputError('攻击实现已更新，请重新登记计划',409)
    submitted=[];skipped=[]
    for identity in spec.execution_ids:
        record=links[identity]['record']
        for requirement in ap['requirements']:
            status,reason=issue(ap,record,requirement)
            if status:
                skipped.append(dict(execution_id=identity,**requirement,status=status,reason=reason));continue
            c=condition(ap,record,requirement);run=existing_run(rs,c)
            if run is not None:reused=True
            else:run,reused=rs.reserve(c)
            submitted.append(dict(record=run,reused=reused))
    return submitted,skipped


def execute_attack(store,rs,identity):
    run=rs.run(identity)
    if run['status']!='running':return
    started=time.perf_counter();stage='attack_preparation';files=[]
    try:
        c=run['condition']
        if c['sources']!=sources():raise InputError('攻击代码版本改变，停止任务，不自动重试')
        record=store.execution(c['execution_id'])
        if record['record_sha256']!=c['execution_sha256']:raise InputError('水印执行记录版本不一致')
        # The attack transform sees no private inputs or original data.
        watermarked=store.artifact(record['id'],'watermarked.csv')
        if sha(watermarked)!=c['watermark_sha256']:raise InputError('水印文件与攻击登记哈希不一致')
        donor=store.raw_dataset(c['donor']['id']) if c['donor'] else None
        if donor is not None and sha(donor)!=c['donor']['sha256']:raise InputError('供体哈希不一致')
        selection=attacks.mapping(c['row_count'],c['data_sha256'],c['attack'],c['intensity_percent'],
            c['donor']['row_count'] if c['donor'] else 0,c['donor']['sha256'] if c['donor'] else None)
        files.append(rs.save_artifact(identity,'attack_selection.json',(json.dumps(selection,ensure_ascii=False)+'\n').encode()))
        rs.update(identity,phase=stage,selection_summary={k:selection[k] for k in ('original_rows','affected_rows','remaining_rows','actual_fraction')},artifacts=files)
        stage='attacking';rs.update(identity,phase=stage)
        attacked=attacks.transform(watermarked,c['fields'],selection,donor)
        files.append(rs.save_artifact(identity,'attacked.csv',attacked));rs.update(identity,phase='reloading',artifacts=files)
        persisted=rs.artifact(identity,'attacked.csv')
        stage='extracting';rs.update(identity,phase=stage)
        private=store.execution_private(record['id'])
        if sha(private['key'].encode())!=record['condition']['key_sha256'] or sha(private['message'].encode())!=record['condition']['message_sha256']:
            raise InputError('消息或密钥与原执行记录不一致')
        context=json.loads(store.artifact(record['id'],'extraction_context.json'))
        if context!=record['extraction_context']:raise InputError('提取上下文不一致')
        tick=time.perf_counter();bits=(shehab_codec_v2.extract if record['protocol']==shehab_codec_v2.PROTOCOL else shehab_codec.extract if record['method']=='Shehab' else codec.extract)(persisted,context,private['key']);extract_seconds=time.perf_counter()-tick
        files.append(rs.save_artifact(identity,'extracted_bits.json',(json.dumps({'bits':bits,'message_length':len(bits)})+'\n').encode()))
        rs.update(identity,artifacts=files,phase='scoring')
        metrics=score_bits(private['message'],bits);metrics['clean']=False
        rs.update(identity,status='completed',phase='completed',metrics=metrics,artifacts=files,
            timings_seconds=dict(total=time.perf_counter()-started,extract=extract_seconds))
    except Exception as exc:
        rs.update(identity,status='failed',phase=stage,error=exc.message if isinstance(exc,InputError) else '攻击执行异常；记录与已有文件保留，不自动重试。',
            timings_seconds=dict(total=time.perf_counter()-started))


def assess_cell(rs,ap,record,requirement):
    result=dict(**requirement,ber=None,record=None)
    problem,reason=issue(ap,record,requirement)
    if problem:return dict(result,status=problem,reason=reason)
    c=condition(ap,record,requirement);run=existing_run(rs,c)
    if run is None:return dict(result,status='not_evaluated',reason='尚未执行该攻击条件')
    result['record']=run
    if run['status']=='completed':
        ber=run['metrics']['ber'];passed=ber<=requirement['ber_max']
        return dict(result,ber=ber,status='met' if passed else 'not_met',reason=f'实测 BER={ber:.8g}，要求 ≤{requirement["ber_max"]:.8g}')
    return dict(result,status=run['status'],reason=run['error'] or '攻击任务正在执行')


def assessment(store,rs,ap_id):
    ap=rs.plan(ap_id);plan=store.plan(ap['plan_id']);links=results_for_plan(store,plan['id']);rows=[]
    for candidate in plan['candidates']:
        relevant=[l for l in links if l['candidate_id']==candidate['id']]
        if not relevant:
            status='unsupported' if candidate['status']=='not_integrated' else 'not_met' if candidate['status']=='blocked' else 'not_evaluated'
            rows.append(dict(candidate=candidate,execution_id=None,execution_group=None,status=status,
                reason='；'.join(c['reason'] for c in candidate['checks'] if c['status']!='pass') or '尚无水印执行记录',conditions=[],basic_checks_passed=None))
        for link in relevant:
            r=link['record'];basic=link['assessment'];cells=[]
            if r['status']=='completed':cells=[assess_cell(rs,ap,r,q) for q in ap['requirements']]
            if r['status']!='completed':status=r['status'];reason='无攻击执行尚未完成或发生异常'
            elif not basic['basic_checks_passed']:status='not_met';reason='无攻击 BER 或当前字段约束未通过'
            else:
                statuses={c['status'] for c in cells}
                status=next((s for s in ('not_met','failed','interrupted','unsupported','running','not_evaluated') if s in statuses),'met')
                reason={'not_met':'至少一项攻击 BER 超过上限','failed':'存在执行异常，无法完成判定','interrupted':'存在中断任务，无法完成判定','unsupported':'存在接口不支持的攻击条件','running':'攻击任务执行中','not_evaluated':'尚缺攻击测量或供体','met':'满足本次全部已登记保护要求；用途尚未评价'}[status]
            rows.append(dict(candidate=candidate,execution_id=r['id'],execution_group=r['condition'],
                status=status,reason=reason,conditions=cells,basic_checks_passed=basic['basic_checks_passed'] if basic else None,
                clean_ber=r['metrics']['recovery']['ber'] if r['metrics'] else None))
    return Store.signed_record(dict(attack_plan=ap,rows=rows,scope='本次已登记保护要求；不代表未测攻击或用途要求通过',
        requirements_source='attack_plan.requirements',overall_requirements='not_evaluated',new_embeddings=0))
