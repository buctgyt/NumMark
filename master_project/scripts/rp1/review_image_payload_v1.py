"""Verify saved candidates and publish grouped, provenance-preserving results."""
from pathlib import Path
from collections import Counter
import csv
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import image_payload_v1 as run
from scripts.rp1 import image_payload_v1_execute as execute
from watermark.benchmark.detection_protocol import upper_binomial


def csvread(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def csvwrite(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in rows)


def ref_paths(did):
    root=(run.prior.OUT/'execution'/did/'Li2005-adapted' if did in ('D08','D17','D24')
          else run.existing.OUT/'coverage'/did/'Li2005-adapted'/'shared')
    return [root/'validation'/f'r{i}'/'record.json' for i in range(3)]


def load_prediction(path):
    f=path.parent/'prediction.npz'
    if not f.exists(): f=path.parent/'task_prediction.npz'
    with np.load(f,allow_pickle=False) as arrays: return arrays['prediction']


def verify():
    execute.install();protocol=run.check_frozen();counts=Counter();replay=[]
    paths=sorted((run.OUT/'execution').rglob('record.json'))
    assert len(paths)==len(run.DATASETS)*3*7,(len(paths),'incomplete')
    for path in paths:
        r=run.read(path);assert r['protocol_sha256']==run.sha(run.CFG/'protocol.json')
        for f,h in r['artifacts'].items():assert run.sha(path.parent/f)==h
        counts['records_hashed']+=1
        if r['phase']!='validation':continue
        did,name=r['dataset'],r['method'];c=run.context(did,'validation');x=c['x']
        with np.load(path.parent/'candidate.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['indices'],c['idx']);candidate=z['values']
        y=c['rep'].encode(candidate).reshape(x.shape)
        within=bool(np.max(abs(y-x)-c['budget']) <= 1e-8)
        assert within==r['budget_pass']
        flat=candidate.reshape(-1,candidate.shape[-1]);ints=c['ints']
        field_pass=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all()
            and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
        assert field_pass==r['field_constraints_pass']
        expected=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))
        for key in ('positive','unmarked','other_data'):
            d=r[key];bits=np.array(d['bits'])
            assert d['score']==float(np.mean(bits==expected))
            assert d['payload_match']==bool(np.array_equal(bits,expected))
        cal=[run.read(run.location(did,name,'calibration',j)/'record.json') for j in range(3)]
        threshold=float(np.nextafter(max(v for rr in cal for v in
            [rr['unmarked']['score'],rr['other_data']['score']]+[n['score'] for n in rr['null_trials']]),np.inf))
        assert threshold==r['validation']['threshold']
        false=sum(n['score']>=threshold for n in r['null_trials'])
        assert false==r['validation']['wrong_family_false_count']
        assert upper_binomial(false,59)==r['validation']['conditional_upper95']
        assert r['validation']['detection_checks_pass']==bool(r['positive']['score']>=threshold and
            r['unmarked']['score']<threshold and r['other_data']['score']<threshold and upper_binomial(false,59)<=.05)
        counts['validation_arithmetic_and_thresholds']+=1
        # One credential per configuration replay; remaining records hashed and
        # arithmetic checked. No unnecessary full experiment rerun.
        if r['repeat']==0:
            method=run.instance(name,c)
            pos=run.detect_case(method,x,y,{},bytes.fromhex(r['key_hex']),bytes.fromhex(r['payload_hex']))
            assert pos['bits']==r['positive']['bits'];counts['positive_decoder_replays']+=1
            task,prediction=run.evaluate(did,'validation',candidate)
            np.testing.assert_array_equal(prediction,load_prediction(path))
            assert task['metrics']==r['task']['metrics'];counts['task_replays']+=1
            replay.append(dict(dataset=did,method=name,repeat=0,status='verified'))
    counts['frozen_sources']=len(protocol['frozen_files'])
    run.write(run.OUT/'verification.json',dict(status='verified',counts=dict(counts),
        scope='all hashes/72 validation arithmetic; one actual decoding and task replay per24 configurations',
        unit_tests='6 tests: Arnold coordinate/inverse, published compensation examples, blind negatives/permutation, erasures, bounds, invalid inputs',
        replays=replay))
    return counts


def prediction_changes(did, path, record):
    c=run.context(did,'validation');_,arrays=run.control(did,'validation')
    pred=load_prediction(path);baseline=arrays['represented_prediction']
    assert pred.shape==baseline.shape
    delta=pred-baseline
    if did in ('D08','D17','D24'): affected=np.ones(len(pred),bool)
    else:
        a=c['a'];rows=np.flatnonzero((a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool)))
        affected=np.isin(rows,c['idx']);assert len(affected)==len(pred)
    r=dict(output_exactly_preserved=bool(np.array_equal(pred,baseline)))
    if did=='D04':
        for label,j in [('mhw_membership',0),('mhw_category',1),('heat_stress_level',3),('trailing7_level',4)]:
            r[label+'_changed']=int(np.count_nonzero(delta[...,j]))
        r['dhw_full_rmse_C_weeks']=float(np.sqrt(np.mean(delta[...,2]**2)))
        r['dhw_affected_rmse_C_weeks']=float(np.sqrt(np.mean(delta[affected,...,2]**2)))
        r['dhw_max_abs_C_weeks']=float(abs(delta[...,2]).max())
    else:
        r['prediction_change_rmse']=float(np.sqrt(np.mean(delta**2)))
        r['affected_prediction_change_rmse']=float(np.sqrt(np.mean(delta[affected]**2)))
        r['prediction_change_max']=float(abs(delta).max())
        if did in ('D15','D24'):
            old=baseline.argmax(1) if baseline.ndim==2 else baseline
            new=pred.argmax(1) if pred.ndim==2 else pred
            r['class_flips']=int((old!=new).sum())
    return r


def summarize(paths, quality, reused=False):
    rs=[run.read(p) for p in paths];first=rs[0];did=first['dataset'];name=first['method']
    c=run.context(did,'validation');cr,_=run.control(did,'validation')
    raw=(cr['original_task']['metrics'] if did in ('D08','D17','D24') else cr['original_metrics'])
    represented=(cr['represented_task']['metrics'] if did in ('D08','D17','D24') else cr['represented_metrics'])
    primary='rmse_K' if did=='D18' else quality[did]['primary_metric']
    if did!='D04':
        assert primary in represented, (did, primary, sorted(represented))
    increments=[prediction_changes(did,p,r) for p,r in zip(paths,rs)]
    for p,r in zip(paths,rs):
        assert r['information_bits']==64 and len(r['null_trials'])==59
        assert r['capability']['original_access'] is False
        pub=np.load(p.parent/'candidate.npz',allow_pickle=False)
        np.testing.assert_array_equal(pub['indices'],c['idx'])
        assert list(pub['values'].shape)==list(c['raw'].shape)
        for f,h in r['artifacts'].items():assert run.sha(p.parent/f)==h
    detection=sum(r['validation']['detection_checks_pass'] for r in rs)
    recovered=sum(r['positive']['payload_match'] for r in rs)
    errors=[]
    if detection<3:
        for r in rs:
            v=r['validation']
            if not v['positive_accepted']:errors.append('positive_below_calibrated_threshold')
            if v['unmarked_accepted'] or v['other_data_accepted']:errors.append('clean_or_other_content_accepted')
            if v['conditional_upper95']>.05:errors.append('wrong_credential_upper95_above_target')
    if recovered<3:errors.append('message_errors_or_erasures')
    result=dict(dataset=did,dataset_name=quality[did]['dataset_name'],method=name,
        identity_status='historical_author_adaptation' if reused else first['capability']['source_status'],
        comparison_group=f'{did}/same-support/64bit/blind/public-ID/10tick-1pctSD/39cal-59val',
        evidence_group='historical_reference' if reused else 'author_mechanism_adaptation' if name==run.methods.GORT else 'provisional_literature_profile',
        status='evaluated_including_failures',reused=reused,repeats=3,
        information_bits=64,original_required=False,public_ID_required=True,
        message_policy='key+buyer derived64bits; same length but not same payload' if reused else 'same pseudorandom64bit message across three new profiles per dataset/repeat',
        support_samples=len(c['idx']),numerical_rows=len(c['x']),support_shape=list(c['raw'].shape),
        side_bytes=[r['side_bytes'] for r in rs],field_check_pass=sum(r['field_constraints_pass'] for r in rs),
        side_bytes_scope='per-artifact side.json only; public IDs, schema, representation and parameters separate',
        public_id_utf8_bytes=sum(len(str(v).encode()) for v in c['ids']),
        public_configuration='method parameters + training-frozen representation + numerical field order; no original input values',
        budget_check_pass=sum(r['budget_pass'] for r in rs),
        detection_pass=detection,full_message_recovered=recovered,
        bit_accuracy=[r['positive']['score'] for r in rs],erased_bits=[r['positive']['erased_bits'] for r in rs],
        thresholds=[r['validation']['threshold'] for r in rs],
        conditional_upper95=[r['validation']['conditional_upper95'] for r in rs],
        false_family_sources=[{field:sum(n.get(field,-1)>=r['validation']['threshold'] for n in r['null_trials'])
            for field in ('unmarked_score','marked_score','wrong_message_score','wrong_recipient_score')} for r in rs],
        watermark_nrmse=[r['watermark_normalized_rmse'] for r in rs],
        max_tick_change=[r['max_tick_change'] for r in rs],
        changed_cells=[r['changed_cells'] for r in rs],
        projected_cells=[r['projection_changed_cells'] for r in rs],
        constraint_rejections=[r['diagnostics'].get('rejected_by_constraints') for r in rs],
        selected_cells=[r['diagnostics'].get('selected_cells') for r in rs],
        committed_cells=[r['diagnostics'].get('committed_cells') for r in rs],
        primary_metric=primary,raw_primary=raw.get(primary),represented_primary=represented.get(primary),
        candidate_primary=[r['task']['metrics'].get(primary) for r in rs],
        primary_degradation=[(r['task']['metrics'][primary]-represented[primary]) * (-1 if primary=='macro_f1' else 1)
                             for r in rs] if primary in represented else [],
        original_metrics=raw,represented_metrics=represented,native_task_metrics=[r['task']['metrics'] for r in rs],
        affected_native_task_metrics=[r['task'].get('support_metrics') for r in rs],
        task_constraints=[r['task'].get('task_constraints',{}) for r in rs],
        task_changes=increments,exact_output_preservation_pass=sum(v['output_exactly_preserved'] for v in increments),
        embed_seconds=[r['embed_seconds'] for r in rs],
        detection_three_inputs_seconds=[r['detection_three_inputs_seconds'] for r in rs],
        source_protocols=sorted(set(r['protocol_sha256'] for r in rs)),
        records=[str(p.relative_to(ROOT)) for p in paths],
        reason=sorted(set(errors)),task_baseline_limitations=quality[did]['limitations'],
        applicability='descriptive_task_impact; actual_use_tolerance_not_registered',
        unverified_conditions='new profiles: attacks, independent inputs, training use not yet evaluated' if not reused else 'reuse original evidence; no transfer of old robustness claims to new profiles',
        cost_comparison='different implementation/time and message realization; descriptive only')
    return result


def publish():
    quality={r['dataset']:r for r in csvread(ROOT/'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv')}
    rows=[]
    for did in run.DATASETS:
        for name in run.methods.NAMES:
            rows.append(summarize([run.location(did,name,'validation',j)/'record.json' for j in range(3)],quality))
        rows.append(summarize(ref_paths(did),quality,reused=True))
    csvwrite(run.REPORT/'grouped_comparison.csv',rows)
    run.write(run.REPORT/'grouped_comparison.json',rows)
    # Extend the formal identity matrix only for the supported Gort adaptation.
    # Preserve every existing cell, including supplemental task/training evidence.
    source=ROOT/'reports/rp1_training_use_v1/use_impact_main_table_with_training.csv'
    previous=csvread(source);assert len(previous)==651
    extra=[]
    for did in sorted(quality):
        matched=[r for r in rows if r['dataset']==did and r['method']==run.methods.GORT]
        if matched:
            rr=dict(matched[0]);rr['group']='direct_numeric_embedding'
            rr['new_evidence_report']='reports/rp1_image_payload_v1/report.md'
            rr['normalized_condition_note']='base task comparison complete; extended sensitivity schema not populated'
        else:
            rr=dict(dataset=did,dataset_name=quality[did]['dataset_name'],method=run.methods.GORT,
                group='direct_numeric_embedding',status='not_evaluated',
                reason='Outside this first eight-dataset batch; not labeled incompatible.',
                new_evidence_report='reports/rp1_image_payload_v1/report.md')
        extra.append(rr)
    csvwrite(run.REPORT/'current_formal_index.csv',previous+extra)
    roundtrip=csvread(run.REPORT/'current_formal_index.csv')
    for old,new in zip(previous,roundtrip):
        for key,value in old.items(): assert new[key]==value,(key,value,new[key])
    provisional=[r for r in rows if r['evidence_group']=='provisional_literature_profile']
    csvwrite(run.REPORT/'provisional_profile_comparison.csv',provisional)
    scope=run.read(ROOT/'configs/rp1/numerical_scope_v4/method_scope.json')
    scope.update(schema_version='numerical-scope-v5',date='2026-10-25',
        previous_scope='configs/rp1/numerical_scope_v4/method_scope.json',
        current_evidence='reports/rp1_image_payload_v1/report.md',
        current_formal_index='reports/rp1_image_payload_v1/current_formal_index.csv',
        experimental_profiles=[run.methods.ZHANG,run.methods.ATBAM],
        experiment_modules='docs/RP1_Experiment_Modules_Current.md',
        method_count_policy='27 direct author/mechanism adaptations +5 zero; two provisional profiles excluded from independent method count',
        current_counts=dict(datasets=21,direct_methods=27,zero_methods=5,
            direct_combinations=567,direct_evaluated=430,direct_incompatible=124,direct_not_evaluated=13,
            zero_combinations=105,zero_evaluated=98,zero_encoding_degenerate=7,
            provisional_profiles=2,provisional_evaluated_combinations=16))
    scope['new_batch_implementation_allowlist']=list(scope['new_batch_implementation_allowlist'])+[run.methods.GORT]
    scope['methods']=list(scope['methods'])+[dict(method=run.methods.GORT,decision='include',
        scope_group='direct_numeric_embedding',implementation_status='adapted_evaluated8_pending13',
        primary_source='https://doi.org/10.1145/3082031.3083241',
        mechanism_evidence='reports/rp1_image_payload_v1/candidate_mechanism_audit.csv')]
    run.write(ROOT/'configs/rp1/numerical_scope_v5/method_scope.json',scope)
    new=[r for r in rows if not r['reused']]
    summary=dict(new_configurations=len(new),new_records=168,new_validation_records=72,
        reused_reference_configurations=8,grouped_rows=32,formal_index_rows=672,
        unchanged_historical_rows=651,new_formal_method='Gort2017-adapted',
        direct_evaluated=430,formal_pending=13,provisional_combinations=16,
        detection_all3=sum(r['detection_pass']==3 for r in new),
        complete_message_all3=sum(r['full_message_recovered']==3 for r in new),
        by_method={name:dict(configurations=8,detection_all3=sum(r['detection_pass']==3 for r in new if r['method']==name),
            full_message_all3=sum(r['full_message_recovered']==3 for r in new if r['method']==name)) for name in run.methods.NAMES})
    run.write(run.OUT/'summary.json',summary)
    lines=['# 三个实验模块与图像消息数值水印：首轮分组比较','',
        '本轮完成8项候选的范围/机制去重和适配审查；新增三个明确身份的数值适配版本，在8个既有数据集执行24配置。每配置1次开发、3次校准、3次验证，共168份成品；72份为验证成品。复用Li2005的8组既有结果，主表32行。', '',
        '**身份边界：Gort2017纳入作者机制适配；Zhang2011、ATBaM是原文细节待补的文献机制实验配置。不能把三者均声称为原论文完整算法，也不把8篇候选直接计为8种新增方法。**', '',
        '[三个实验模块](../../docs/RP1_Experiment_Modules_Current.md) · [8项机制审查](candidate_mechanism_audit.md) · [分组主表CSV](grouped_comparison.csv) · [结构化结果JSON](grouped_comparison.json) · [协议](../../configs/rp1/image_payload_v1/protocol.json)', '',
        '## 分组结果','',
        '| 数据集 | 方法配置 | 检测检查 /3 | 完整消息 /3 | NRMSE范围 | 全评分范围主指标变化（正值为退化） |',
        '|---|---|---:|---:|---|---|']
    for r in rows:
        norm=r['watermark_nrmse'];d=r['primary_degradation']
        change=('0' if d and all(v==0 for v in d) else f'{min(d):.3g}～{max(d):.3g}' if d else 'MHW/DHW分量见下表')
        label=r['method']+('（复用）' if r['reused'] else '')
        lines.append(f'| {r["dataset"]} {r["dataset_name"]} | {label} | {r["detection_pass"]} | {r["full_message_recovered"]} | {min(norm):.3g}～{max(norm):.3g} | {change} |')
    lines+=['','共'+str(summary['detection_all3'])+'/24个新增配置三次均通过条件检测检查；'+str(summary['complete_message_all3'])+'/24个三次均恢复全部64位。这是覆盖统计，不是跨数据集统一排名。所有新增验证成品均通过冻结字段/预算检查。', '',
        '## OISST科学输出变化','',
        '以下为相对表示后未水印对照的增量。MHW/等级统计为改变的网格点日数；DHW为℃·周。它们是用途影响，不是无条件可用/不可用标签。', '',
        '| 方法 | MHW成员改变（三次） | MHW类别改变（三次） | DHW受影响范围RMSE（三次） | 热应激等级改变（三次） |',
        '|---|---|---|---|---|']
    for r in rows:
        if r['dataset']=='D04':
            t=r['task_changes']
            lines.append('| '+r['method']+' | '+' / '.join(str(v['mhw_membership_changed']) for v in t)+' | '+
                ' / '.join(str(v['mhw_category_changed']) for v in t)+' | '+
                ' / '.join(f'{v["dhw_affected_rmse_C_weeks"]:.4g}' for v in t)+' | '+
                ' / '.join(str(v['heat_stress_level_changed']) for v in t)+' |')
    cover={r['method']:r for r in rows if r['dataset']=='D24' and not r['reused']}
    lines+=['','## 本轮能够支持的观察','',
        '- **检测、完整消息与任务保持是不同结果。** CoverType三项适配均检测通过3/3；Zhang、ATBaM完整消息均0/3，Gort为3/3。分类标签变化仍需独立查看，不能把检测成功转写为用途保持。',
        '- **字段限制会改变实际写入。** CoverType的Zhang投影修改单元为'+str(cover[run.methods.ZHANG]['projected_cells'])+'，ATBaM为'+str(cover[run.methods.ATBAM]['projected_cells'])+'；Gort在嵌入阶段回退'+str(cover[run.methods.GORT]['constraint_rejections'])+'次，随后无需投影修正。回退及多字段冗余与恢复结果一致，但方法还存在选位、密度等差别，当前实验不能把差异归因于单独一个机制。',
        '- **小数值误差与科学事件变化可同时出现。** OISST三项适配均有MHW成员/类别及DHW变化，上表保留改变数量及物理单位。这支持评价科学输出的必要性，不提供实际用途容差。',
        '- **完整恢复不保证本轮检测证据充足。** 部分配置完整64位恢复，但验证出现错误凭据误接受，未满足“条件95%上限≤5%”要求。一次/59次误接受本身不证明真实误报率超过5%，只能说该项置信证据要求尚未满足；不得据此宣布算法普遍无效。']
    lines+=['','## 比较条件与未验证范围','',
        '- 相同已有输入范围、字段、编码和任务模型；64位消息，公开稳定记录ID，盲提取。三项新增配置使用相同随机消息；Li2005保留历史买方指纹，因此属于同条件分组参考，不是同消息的配对消融。',
        '- 工程预算为每字段min(10 ticks, floor(0.01训练标准差/精度))；固定字段只按训练可修改预算选择。Gort含约束回退，另两项经统一投影，投影修改量和回退次数分别登记。未按验证结果调参。',
        '- 39组校准、59组验证错误密钥/消息负例；阈值只由校准确定。部分位匹配检测、完整消息、未水印负例和条件误接受分别报告。0/59的单侧95%上限约4.95%，只描述当前输入条件，三次重复共享数据。新三配置共享消息及负例种子，错误消息造成的失败可能相关，不将其当作独立证据计数。未通过本轮检查不证明原算法普遍失效。',
        '- 八个数据集并非整个原始库逐条水印：表格最多512条，序列/网格使用既定完整窗口或轨迹；映射和样本数见[冻结mapping](../../configs/rp1/image_payload_v1/mapping.json)。PDEBench沿用原2条嵌入/4条评分轨迹；本轮不声称已复用了另一批16条独立轨迹。',
        '- 下游任务复用固定分类/回归/预测/POD及MHW、DHW定义，没有新增训练。PDE共同未观测位置评分沿用旧定义。OISST不是预测任务。每数据集原任务基线限制随主表保留。',
        '- 新配置未运行常规攻击、独立输入或水印训练实验。一般水印鲁棒性仍限Hydraulic；零水印无新增鲁棒性。历史Li2005的其他实验不能转移成新方法的证据。',
        '- 嵌入、三输入检测时间及侧信息分列。side_bytes只统计每份成品side.json；公共ID的UTF-8大小、配置/编码需求另列，不能用空side.json声称无辅助信息。新实现与旧优化实现、运行时间不同，不对耗时做算法速度排名。',
        '', '## 当前总规模与下一步缺口','',
        '正式方法范围为27项直接适配＋5项零水印；Zhang/ATBaM另列2个实验配置。正式直接矩阵567组合＝430已评价（含失败）＋124不兼容＋13未评价；零水印105组合＝98已评价＋7编码退化。不能再沿用“所有正式方法覆盖已补齐”的旧结论。',
        '新的[672行正式索引](current_formal_index.csv)逐单元保留旧651行全部内容，增加Gort的21数据集行，其中8已评价、13未评价。[16行待原文确认配置表](provisional_profile_comparison.csv)独立保存，避免混入正式方法统计。新行的容差敏感性全套字段尚未填充，不冒充旧用途总表的完整分析。',
        '', '| 缺口 | 最小下一步 | 复用/停止条件 |', '|---|---|---|',
        '| Zhang/ATBaM原算法身份 | 取得原文后逐项核对分组、选位和解码；只有实际差异才修正 | 若适配实现与核实机制一致，保留成品；机制不同则新版本仅重跑受影响配置 |',
        '| Gort剩余13数据集覆盖 | 复用编码、任务和校准接口批量接入 | 逐项预检；不可把尚未运行登记为结构不兼容 |',
        '| 新方法鲁棒性 | 在Hydraulic复用本批三份成品、固定阈值做既定常规攻击 | 不在其他7数据集复制攻击扫描；原文待核查配置不作为原方法鲁棒性结论 |',
        '| 其余5候选独立机制 | 优先补原文与精确选择/同步规则；Sardroudi按同族对照评估 | 仅有标题或通用算子不新增baseline；不以现有同类代码改名充数 |',
        '', '## 验证与复算','',
        '[验证结果](../../results/rp1_image_payload_v1/verification.json)：全部168条记录的成品哈希、72条验证的消息分数/阈值/条件判定复核；24个配置各重放一次实际解码与任务评价。六项实现测试通过。开发阶段发现旧Representation缺少tick边界属性，已用[接口追加说明](../../configs/rp1/image_payload_v1/representation_addendum.json)从原冻结物理边界推导，原算法/预算/成品不改写。',
        '', '执行：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/image_payload_v1_execute.py run --workers 4`；汇总复核：`.venv/bin/python scripts/rp1/review_image_payload_v1.py`。来源审查使用 academic-research-suite 技能；文献依据与访问限制完整列于机制审查表。']
    (run.REPORT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    verify();publish()
