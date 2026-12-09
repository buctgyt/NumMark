"""Recompute saved publications and build current grouped evidence, without reruns."""
from pathlib import Path
from collections import Counter
import argparse, csv, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import coverage_scale_v1 as run
from scripts.rp1.review_covertype_expansion_v1 import csvread,csvwrite
from watermark.benchmark.li2005_numeric_v1 import Li2005
from watermark.benchmark.classic_execution_v2 import reference_zero_features
from scripts.rp1 import coverage_scale_task_addendum_v1 as task_addendum
run.task_result=task_addendum.task_result
read,write,sha=run.read,run.write,run.sha


def records(did,name,size=0):
    return [read(run.profile(did,name,size)/'validation'/f'r{i}'/'record.json') for i in range(3)]


def verify():
    run.check_frozen()
    add=read(task_addendum.CFG)
    assert add['code_sha256']==sha(Path(task_addendum.__file__))
    counts=Counter();details=[]
    paths=sorted((run.OUT/'coverage').rglob('record.json'))+sorted((run.OUT/'scale').rglob('record.json'))
    assert len(paths)==168, len(paths)
    for p in paths:
        r=read(p);assert r['protocol_sha256']==sha(run.CFG/'protocol.json')
        if r['dataset'] in task_addendum.DATASETS:
            assert r['task_output_addendum_sha256']==sha(task_addendum.CFG)
        for f,h in r['artifacts'].items():assert sha(p.parent/f)==h,(p,f)
        counts['direct_records_hashed']+=1
        if r['phase']!='validation':continue
        did,name,size,phase=r['dataset'],r['method'],r['size_profile'],r['phase']
        c=run.context(did,phase,size);rep=c['rep'];publication=dict(np.load(p.parent/'candidate.npz',allow_pickle=False))
        np.testing.assert_array_equal(publication['indices'],c['idx'])
        candidate=publication['values'];assert candidate.shape==c['raw'].shape
        y=rep.encode(candidate).reshape(c['x'].shape);x=c['x'];other=rep.encode(c['a']['values'][c['neg']]).reshape(x.shape)
        bounds=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
        assert bool((abs(y-x)<=bounds+1e-9).all())==r['budget_pass']
        flat=candidate.reshape(-1,candidate.shape[-1]);ints=c['ints']
        valid=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all() and
            (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
        assert valid==r['field_constraints_pass']
        # The original scalar-loop Li implementation independently checks optimized results.
        method=Li2005(c['ids']) if name==run.li.NAME else run.instance(name,c,did,phase)
        side=read(p.parent/'side.json');key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
        for field,values in [('positive',y),('unmarked',x),('other_data',other)]:
            result=run.detect_case(method,x,values,side,key,payload)
            assert result['score']==r[field]['score'] and result['bits']==r[field]['bits'],(p,field)
            counts['direct_detection_recomputations']+=1
        for k in [0,58]:
            bad=run.seed(did,phase,r['repeat'],'wrong-key',k)
            for field,values in [('unmarked_score',x),('marked_score',y)]:
                result=run.detect_case(method,x,values,side,bad,payload)
                assert result['score']==r['null_trials'][k][field]
                counts['wrong_key_score_spotchecks']+=1
        cal=[read(run.profile(did,name,size)/'calibration'/f'r{i}'/'record.json') for i in range(3)]
        threshold=run.threshold_from(cal)
        expected=run.decisions(r['positive'],r['unmarked'],r['other_data'],r['null_trials'],threshold)
        assert expected==r['validation']
        task,pred=run.task_result(did,phase,candidate,size)
        np.testing.assert_allclose(pred,np.load(p.parent/'prediction.npz',allow_pickle=False)['prediction'],rtol=1e-12,atol=1e-12)
        assert task['metrics']==r['task']['metrics']
        assert task['affected_scored_samples']==r['task']['affected_scored_samples']
        counts['task_replays']+=1
        if size:
            stored=dict(np.load(p.parent/'precision2.npz',allow_pickle=False))
            py=run.prior.precision2(c,y);px=run.prior.precision2(c,x);po=run.prior.precision2(c,other)
            np.testing.assert_array_equal(stored['values'],rep.decode(py).astype(candidate.dtype))
            for field,values in [('positive',py),('unmarked',px),('other_data',po)]:
                d=run.detect_case(method,px,values,side,key,payload)
                assert d['score']==r['precision2'][field]['score'] and d['bits']==r['precision2'][field]['bits']
                counts['processed_detection_recomputations']+=1
            for k in [0,58]:
                bad=run.seed(did,phase,r['repeat'],'wrong-key',k)
                for field,values in [('unmarked_score',px),('marked_score',py)]:
                    result=run.detect_case(method,px,values,side,bad,payload)
                    assert result['score']==r['precision2']['null_trials'][k][field]
                    counts['processed_wrong_key_score_spotchecks']+=1
            pr=r['precision2'];assert run.decisions(pr['positive'],pr['unmarked'],pr['other_data'],pr['null_trials'],threshold)==pr['validation']
            pt,pp=run.task_result(did,phase,stored['values'],size,processed=True)
            np.testing.assert_allclose(pp,stored['prediction'],rtol=1e-12,atol=1e-12)
            assert pt['metrics']==pr['task']['metrics'];counts['processed_task_replays']+=1
        details.append(dict(path=str(p.relative_to(ROOT)),recomputed=True))
    zeros=sorted((run.OUT/'zero').rglob('record.json'))
    expected_zero=sum(a['decision']=='run' and a['method']!=run.li.NAME for a in read(run.CFG/'compatibility.json'))*6
    assert len(zeros)==expected_zero
    for p in zeros:
        r=read(p);assert r['protocol_sha256']==sha(run.CFG/'protocol.json')
        for f,h in r['artifacts'].items():assert sha(p.parent/f)==h
        counts['zero_records_hashed']+=1
        if r['phase']!='validation':continue
        c=run.context(r['dataset'],r['phase']);x=c['raw'].reshape(c['x'].shape)
        ids=c['ids'];key=bytes.fromhex(r['key_hex']);cert=read(p.parent/'certificate.json')
        assert r['modified_cells']==0 and run.prior.z1.content_hash(x,ids)==r['data_hash']
        for label,values in [('same_data',x),('different_values_same_ids',c['a']['values'][c['neg']].reshape(x.shape))]:
            result=run.classic.verify(values,ids,key,cert,cert['certificate_sha256'],c['names'])
            old=next(o for o in r['outcomes'] if o['case']==label)
            assert result['accepted']==old['accepted'] and result['score']==old['score']
            counts['zero_detection_recomputations']+=1
        altered=x.copy();edit=r['integrity_edit'];altered[edit['row'],edit['column']]+=edit['amount']
        challenges=[('one_cell_change',altered,key,cert),
            ('wrong_key',x,run.prior.seed('zero-wrong-key',r['dataset'],r['phase'],r['repeat'],0),cert),
            ('certificate_tampering',x,key,dict(cert,owner='forged'))]
        for label,values,challenge_key,challenge_cert in challenges:
            result=run.classic.verify(values,ids,challenge_key,challenge_cert,cert['certificate_sha256'],c['names'])
            old=next(o for o in r['outcomes'] if o['case']==label)
            assert result['accepted']==old['accepted'] and result['score']==old['score']
            counts['zero_integrity_and_credential_recomputations']+=1
        # Once per dataset compare certificate features with the unoptimized reference.
        if r['repeat']==0:
            assert reference_zero_features(r['method'],x,ids,key,c['rep'].quantum)==cert['features']
            counts['reference_zero_feature_recomputations']+=1
    # Verify all precheck skips are zero MSBs, not inferred "completed" experiments.
    for a in read(run.CFG/'compatibility.json'):
        if a['decision']!='known_encoding_degeneracy':continue
        for phase in run.PHASES:
            c=run.context(a['dataset'],phase)
            vals=c['a']['values'][np.r_[c['idx'],c['neg']]]
            assert (np.rint(vals/c['rep'].quantum)>=0).all()
        counts['known_degeneracy_prechecks_verified']+=1
    result=dict(passed=True,counts=dict(counts),source_code_model_hashes_verified=True,
        negative_replay_scope='two of59 wrong-key families per validation artifact, both unmarked and marked; all recorded families enter recomputed decisions',
        zero_replay_scope='self,other content,one-cell change,first wrong-key challenge,certificate tampering per validation artifact; reference feature computation once per dataset-method',
        statistical_scope='descriptive repeats on one split; no confidence interval across datasets or clinical/domain usability claim',
        review_code_sha256=sha(Path(__file__)))
    write(run.OUT/'verification.json',result);write(run.OUT/'verification_details.json',details)
    print('VERIFIED',json.dumps(result),flush=True)
    return result


def grouped(did,name,size=0):
    rs=records(did,name,size);first=rs[0]
    ctrl,arrays=run.control(did,'validation',size)
    original=ctrl['original_task']['metrics'] if size else ctrl['original_metrics']
    represented=ctrl['represented_task']['metrics'] if size else ctrl['represented_metrics']
    component_changes=[]
    if did=='D04':
        for i in range(3):
            prediction=np.load(run.profile(did,name,size)/'validation'/f'r{i}'/'prediction.npz',allow_pickle=False)['prediction']
            delta=prediction-arrays['represented_prediction']
            component_changes.append(dict(mhw_membership_change_fraction=float(np.mean(delta[...,0]!=0)),
                mhw_category_change_fraction=float(np.mean(delta[...,1]!=0)),
                dhw_change_rmse_C_weeks=float(np.sqrt(np.mean(delta[...,2]**2))),
                heat_stress_level_change_fraction=float(np.mean(delta[...,3]!=0)),
                trailing7_level_change_fraction=float(np.mean(delta[...,4]!=0)),
                reference='same representation without watermark; all phase scored positions'))
    return dict(dataset=did,dataset_name=run.prior.data(did)[1]['name'],method=name,
        configuration=f'{name}/{size or "shared"}',status='complete',validation_repeats=3,
        detection_pass=sum(r['validation']['detection_checks_pass'] for r in rs),
        payload_recovered=sum(r['positive']['payload_match'] for r in rs),
        paper_exact_fingerprint_pass=sum(r['validation']['paper_exact_fingerprint_pass'] for r in rs) if name==run.li.NAME else None,
        precision2_detection_pass=sum(r['precision2']['validation']['detection_checks_pass'] for r in rs) if size else None,
        precision2_payload_recovered=sum(r['precision2']['positive']['payload_match'] for r in rs) if size else None,
        information_bits=64,original_required=first['capability']['original_access'],secret_key=True,
        support_samples=first['support_samples'],numeric_rows=first['numeric_rows'],support_shape=first['support_shape'],
        comparison_group='CoverType-nested-scale' if size else 'v9-shared-input-support-with-classic-calibration',
        support_by_phase={p:list(run.context(did,p,size)['raw'].shape) for p in run.PHASES},
        budget_pass=all(r['budget_pass'] for r in rs),field_constraints_pass=all(r['field_constraints_pass'] for r in rs),
        watermark_normalized_rmse=[r['watermark_normalized_rmse'] for r in rs],
        max_tick_change=[r['max_tick_change'] for r in rs],changed_cells=[r['changed_cells'] for r in rs],
        projection_changed_cells=[r['projection_changed_cells'] for r in rs],
        uncovered_bits=[r['diagnostics'].get('uncovered_bits') for r in rs],
        message_ber=[r['positive']['message_ber'] for r in rs],
        task_metrics=[r['task']['metrics'] for r in rs],
        original_task_metrics=original,represented_task_metrics=represented,
        task_change_components=component_changes,
        task_change_interpretation='D04 component-wise units only; generic pooled RMSE mixes indicator categories and C-weeks' if did=='D04' else first['task'].get('task_output_kind','native fixed-task output'),
        task_affected_prediction_change=[r['task']['affected_prediction_change_rmse'] for r in rs],
        task_class_flips=[r['task'].get('class_flips') for r in rs],
        task_affected_class_flip_fraction=[r['task'].get('class_flips',0)/r['task']['affected_scored_samples'] if 'class_flips' in r['task'] and r['task']['affected_scored_samples'] else None for r in rs],
        scored_samples=first['task']['total_scored_samples'],affected_scored_samples=first['task']['affected_scored_samples'],
        side_bytes=[r['side_bytes'] for r in rs],embed_seconds=[r['embed_seconds'] for r in rs],
        detection_seconds=[r['detection_three_inputs_seconds'] for r in rs],null_seconds=[r['null_seconds'] for r in rs],
        protocol='coverage-scale-v1',protocol_path=str((run.CFG/'protocol.json').relative_to(ROOT)),
        records_paths=[str((run.profile(did,name,size)/'validation'/f'r{i}'/'record.json').relative_to(ROOT)) for i in range(3)],
        current_applicability='fixed input mapping,64 bits,budget,model and conditional negatives; task preservation needs use-specific requirements')


def zero_grouped(did,name):
    rs=[read(run.OUT/'zero'/did/name/'validation'/f'r{i}'/'record.json') for i in range(3)]
    def accepted(case):return sum(o['accepted'] for r in rs for o in r['outcomes'] if o['case']==case)
    return dict(dataset=did,dataset_name=run.prior.data(did)[1]['name'],method=name,group='fragile_integrity',
        validation_repeats=3,self_accepted=accepted('same_data'),different_content_accepted=accepted('different_values_same_ids'),
        one_cell_change_missed=accepted('one_cell_change'),wrong_key_accepted=accepted('wrong_key'),wrong_key_trials=27,
        certificate_tamper_accepted=accepted('certificate_tampering'),support_samples=rs[0]['support_samples'],
        numeric_rows=rs[0]['records'],support_shape=rs[0]['support_shape'],modified_cells=0,embedded_bits=0,
        external_message_bits=0,certificate_bytes=[r['certificate_bytes'] for r in rs],
        registration_seconds=[r['registration_seconds'] for r in rs],verification_seconds=[r['self_verification_seconds'] for r in rs],
        task='unchanged original; frozen task control reused',robustness='not run',
        records_paths=[str((run.OUT/'zero'/did/name/'validation'/f'r{i}'/'record.json').relative_to(ROOT)) for i in range(3)])


def tables():
    verification=read(run.OUT/'verification.json');assert verification['passed']
    audit=read(run.CFG/'compatibility.json')
    new=[grouped(d,run.li.NAME) for d in run.DATASETS]
    scale=[grouped('D24',n,s) for s in run.SIZES for n in run.SCALE_METHODS]
    zero=[zero_grouped(a['dataset'],a['method']) for a in audit if a['decision']=='run' and a['method']!=run.li.NAME]
    csvwrite(run.REPORT/'coverage_main_table.csv',new)
    oldscale=csvread(run.prior.REPORT/'grouped_main_table.csv')
    oldscale=[dict(r,result_origin='reused previous support/negative protocol') for r in oldscale if r['dataset']=='D24' and r['method'] in run.SCALE_METHODS]
    csvwrite(run.REPORT/'scale_main_table.csv',oldscale+[dict(r,result_origin='new nested positive support and disjoint common negative pool') for r in scale])
    csvwrite(run.REPORT/'zero_main_table.csv',zero)
    details=[]
    for did,name,size in [(d,run.li.NAME,0) for d in run.DATASETS]+[('D24',n,s) for s in run.SIZES for n in run.SCALE_METHODS]:
        for r in records(did,name,size):
            details.append(dict(dataset=did,method=name,size=size,repeat=r['repeat'],validation=r['validation'],
                positive=r['positive'],task=r['task'],precision2=r.get('precision2'),diagnostics=r['diagnostics']))
    csvwrite(run.REPORT/'validation_details.csv',details)
    for a in audit:
        if a['decision']=='run':a['status']='complete' if a['method']==run.li.NAME else 'evaluated_including_failures'
        else:a['status']=a['decision']
    csvwrite(run.REPORT/'compatibility_audit.csv',audit)
    old=csvread(run.prior.REPORT/'current_main_table.csv');newmap={(r['dataset'],r['method']):r for r in new}
    current=[newmap.get((r['dataset'],r['method']),r) for r in old]
    assert len(current)==546 and len({(r['dataset'],r['method']) for r in current})==546
    csvwrite(run.REPORT/'current_main_table.csv',current)
    matrix=[]
    for name in sorted({r['method'] for r in current}):
        entries=[r for r in current if r['method']==name]
        matrix.append(dict(method=name,**{r['dataset']:r['status'] for r in entries},**dict(Counter(r['status'] for r in entries))))
    csvwrite(ROOT/'docs/RP1_Method_Dataset_Coverage_Current.csv',matrix)
    snapshot=run.OUT/'previous_zero_coverage.json'
    if not snapshot.exists():write(snapshot,csvread(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv'))
    zero_current=read(snapshot);zm={(r['dataset'],r['method']):r for r in audit if r['method']!=run.li.NAME}
    for r in zero_current:
        a=zm.get((r['dataset'],r['method']))
        if a:r.update(status=a['status'],note=a['reason'],report=str((run.REPORT/'report.md').relative_to(ROOT)),
            support_profiles=[list(run.context(r['dataset'],'validation')['raw'].shape)])
    csvwrite(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv',zero_current)
    csvwrite(run.REPORT/'zero_coverage_current.csv',zero_current)
    # All previous zero evidence remains available in one index, including v2.
    zerohistory=csvread(ROOT/'reports/rp1_zero_expansion_v2/grouped_main_table.csv')
    zerohistory+=csvread(run.prior.REPORT/'zero_grouped_main_table.csv')
    csvwrite(run.REPORT/'zero_evidence_index.csv',zerohistory+zero)
    consolidated=[]
    for r in zero_current:
        evidence=[e for e in zerohistory+zero if e.get('dataset')==r['dataset'] and e.get('method')==r['method']]
        consolidated.append(dict(r,evidence_profiles=evidence,
            interpretation='one row per method-data pair; nested historical profiles/cases retain their own protocol, not extra pairs'))
    assert len(consolidated)==105 and len({(r['dataset'],r['method']) for r in consolidated})==105
    csvwrite(run.REPORT/'zero_current_main_table.csv',consolidated)
    summary=dict(data_sources=21,direct_methods=26,zero_methods=5,direct_registered_pairs=546,
        direct_status_counts=dict(Counter(r['status'] for r in current)),zero_registered_pairs=105,
        zero_status_counts=dict(Counter(r['status'] for r in zero_current)),
        reviewed_combinations=len(audit),new_direct_pairs=len(new),new_zero_pairs=len(zero),
        skipped_known_degeneracy=sum(a['decision']=='known_encoding_degeneracy' for a in audit),
        new_scale_configurations=len(scale),new_direct_records=168,new_direct_validation_records=72,
        new_zero_registration_records=len(zero)*6,
        new_direct_validation_passes=sum(r['detection_pass'] for r in new),
        new_direct_full_fingerprints=sum(r['payload_recovered'] for r in new),
        new_direct_paper_exact_passes=sum(r['paper_exact_fingerprint_pass'] for r in new),
        scale_detection_passes=sum(r['detection_pass'] for r in scale),
        scale_precision_detection_passes=sum(r['precision2_detection_pass'] for r in scale),
        inherited_direct_validation_records=1212,current_basic_direct_validation_records=1212+len(new)*3,
        extra_scale_validation_records=18,failed_experiments_count_as_evaluated=True)
    write(run.OUT/'summary.json',summary)
    return new,scale,zero,summary


def report(new,scale,zero,s):
    def triple(v):return '/'.join(str(x) for x in v)
    lines=['# 新增方法覆盖补齐与输入规模验证',
        '', '状态：已执行并复核。数据与方法数量仍为21个数据源、26项直接嵌入和5项零水印。未把规模配置、展开数值行或重复密钥计作新方法/新数据集。',
        '', '## 本批完成内容', '',
        '| 交付 | 本批数量 | 当前覆盖 |','|---|---:|---|',
        f'| 新三项兼容审查 | {s["reviewed_combinations"]}组合 | {s["new_direct_pairs"]}直接嵌入＋{s["new_zero_pairs"]}零水印实测；{s["skipped_known_degeneracy"]}项已知编码退化复用证据 |',
        '| CoverType规模验证 | 3方法×2新增规模＝6配置 | 4096、16384行；每配置1次开发＋3次校准＋3次验证 |',
        '| 直接嵌入总矩阵 | 546组合 | 422已评价（含失败）＋124结构不兼容；无未评价项 |',
        '| 零水印总矩阵 | 105组合 | 50已评价＋7已知编码退化预检＋48未评价 |',
        '', '共168条新直接实验记录、174次零水印登记。直接实验含72次验证，其中54次来自新增数据覆盖、18次来自规模配置；新增覆盖与新增规模分开计数。',
        '', '入口：[新增覆盖主表](coverage_main_table.csv)、[规模对照主表](scale_main_table.csv)、[零水印主表](zero_main_table.csv)、[54组合审查](compatibility_audit.csv)、[546组合统一索引](current_main_table.csv)、[零水印当前索引](zero_current_main_table.csv)。',
        '', '## 共同条件与适配边界', '',
        '- Li2005仍为论文第2节主指纹算法的数值适配，64位接收方指纹；未声称复现第5节抗合谋编码。通用部分匹配检测和完整指纹判据分别报告。',
        '- 覆盖扩展复用v9输入与任务模型：表格最多512行、时序完整窗口、PDE完整轨迹。记录ID采用原样本ID与内部坐标的可逆映射，物理字段不改名；恢复原形状后运行原任务。映射明细见[冻结协议](../../configs/rp1/coverage_scale_v1/protocol.json)与[mapping](../../configs/rp1/coverage_scale_v1/mapping.json)。',
        '- 预算为每字段min(10 ticks, floor(0.01×训练标准差/精度))，保留整数与物理约束。它是工程比较预算，不是领域用途容差。',
        '- 开发、校准、验证数据分离；每配置阈值只由校准未水印、不同内容、错误密钥/接收方负例确定。39个校准与59个验证错误凭据组；三次重复共享数据划分，不能看成三个独立数据集。0/59的单侧95%条件上限约4.95%，不等于总体误报率保证，也不控制全表多重比较。',
        '- 新规模保留512/2048配置的原密钥；4096与16384正例嵌套，负例来自16384之后的独立记录池。旧配置负例池不同，旧/新规模不是完全配对实验。没有验证后择优选规模。',
        '- Li2005使用等价的位置缓存/向量化投票，BC将相同整表整数转换移到分组循环外。独立等价测试及原实现输出复算通过；优化版本成本保留实现标识，不与旧耗时直接作算法排名。',
        '- 零水印不运行鲁棒性实验，仅原数据核验、内容负例、错误密钥、证书篡改和单值完整性诊断；原始任务结果直接复用。',
        '- 五个分类数据集的一维输出曾触发汇总异常，已通过[任务输出追加说明](../../configs/rp1/coverage_scale_v1/task_output_addendum.json)修复并恢复；开发成品哈希保持一致。原模型、算法、预算、阈值与数据不改写，错误日志保留。这些接口错误不算水印方法失败。',
        '', '## Li2005新增覆盖结果', '',
        '| 数据 | 原始样本数 / 数值行数 | 通用检测 /3 | 完整指纹 /3 | 原文精确判据及负例 /3 | 预算/约束 |',
        '|---|---:|---:|---:|---:|---|']
    for r in new:
        lines.append(f'| {r["dataset"]} {r["dataset_name"]} | {r["support_samples"]} / {r["numeric_rows"]} | {r["detection_pass"]} | {r["payload_recovered"]} | {r["paper_exact_fingerprint_pass"]} | {r["budget_pass"]}/{r["field_constraints_pass"]} |')
    lines += ['',f'新增54份验证成品：通用检测通过{s["new_direct_validation_passes"]}/54，完整指纹恢复{s["new_direct_full_fingerprints"]}/54，完整指纹与精确负例联合通过{s["new_direct_paper_exact_passes"]}/54。这些计数包含不同结构和输入规模，只描述覆盖结果，不构成跨数据集统一排名。',
        '', '## CoverType输入规模对照', '',
        '| 方法 | 新增真实记录数 | 检测 /3 | 完整消息 /3 | 2q检测 /3 | 2q消息 /3 | 分类改变数（三次） |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in scale:
        lines.append(f'| {r["method"]} | {r["support_samples"]} | {r["detection_pass"]} | {r["payload_recovered"]} | {r["precision2_detection_pass"]} | {r["precision2_payload_recovered"]} | {triple(r["task_class_flips"])} |')
    lines += ['', '旧配置复用：Li2005/512行检测3/3、完整消息0/3；QIM/512行检测3/3、完整消息2/3；Shehab/2048行检测0/3。旧结果及协议标识一并列在规模主表。新2q检测包含同处理未水印、不同内容及59个错误凭据组，沿用原数据校准阈值；不只检查正例是否仍得高分。',
        '', '## 典型适用条件与失败原因', '',
        'Li2005在高维但记录较少的数据上可能仍有容量问题：每条记录只贡献一次指纹投票，字段更多不等于指纹投票更多。RNA-Seq、Concrete的未覆盖指纹位数列在覆盖主表；没有把字段数或展开行数当成独立数据量。',
        '', 'CoverType较大规模的Li2005恢复改善与更多投票相符；受预算保护字段仍可能取消写入，因此结论限于当前字段组成、预算和样本。Shehab是否随规模改善以表中结果为准，不能假定“够大就成功”。QIM即使完整消息恢复，也可能因验证错误凭据误接受而未通过联合检测；检测判据和消息判据分列。',
        '', 'OISST主表同时给出原数据、表示后对照、候选任务指标，并新增按物理量分别计算的水印增量：MHW成员/类别、DHW ℃·周、热应激等级、7日等级。全任务指标相对原数据的变化含表示误差，不能全部归因于水印；混合这些输出的总体RMSE不作科学解释。',
        '', '## 零水印覆盖与完整性边界', '',
        '| 方法 | 新增数据源 | 自核验通过 /全部重复 | 不同内容误接受 | 单值变化漏检 |',
        '|---|---:|---:|---:|---:|']
    for name in (run.classic.BC,run.classic.DCT):
        rows=[r for r in zero if r['method']==name]
        lines.append(f'| {name} | {len(rows)} | {sum(r["self_accepted"] for r in rows)}/{len(rows)*3} | {sum(r["different_content_accepted"] for r in rows)}/{len(rows)*3} | {sum(r["one_cell_change_missed"] for r in rows)}/{len(rows)*3} |')
    lines += ['', 'BC2009跳过的7项仅是编码预检：全非负int64最高位恒定，已有内容碰撞足以说明当前编码边界；未计为完成登记/核验实验。DCT保留既有正比例缩放碰撞结论，不按数据集重复该案例。自核验成功与内容认证能力是两件事，详细错误密钥与证书结果见零水印主表。',
        '', '本批明确反例：DCT/OISST单字段配置的子块为1×1，正温度的DCT符号不能区分不同内容，3/3不同内容被接受。DCT/RNA-Seq与Gas Sensor的数值行数不超过字段数，ceil(n/p)=1导致只有一个分组，当前分组密钥失去区分作用；各27/27错误密钥被接受。BC/Appliances即使包含负值，当前不同输入仍保留相同符号特征，3/3不同内容被接受。以上均限当前数值适配和输入配置，没有改动算法来消除失败。',
        '', '零水印统一索引为105个唯一方法—数据组合；每格保留历史配置/挑战的证据条目。另有[逐条证据索引](zero_evidence_index.csv)，其行数不能当成独立组合数。',
        '', '## 复核与解释限制', '',
        '复核收据：[verification.json](../../results/rp1_coverage_scale_v1/verification.json)。全部新成品哈希、冻结数据/模型/代码、验证阈值与决定复查；原Li标量实现复算检测，固定模型重放任务。错误密钥每个验证成品抽查第1与第59组，其余组使用保存分数重算判定；没有把抽查称作全部负例重跑。',
        '', '任务结果同时保留完整评分范围和受影响位置。数值误差、分类改变数和科学事件变化是观测结果；缺少具体用途容差时，不扩写为普遍科学可用/不可用。输入记录增加是实验自变量，不是独立重复数量。计时为当前实现与机器上的实测值，缓存和并行调度影响成本比较。',
        '', '## Material Passport', '',
        '模式：run＋输出复算；身份：RP1 coverage-scale-v1；证据：冻结协议、保存的数值成品、逐次记录、复核收据；分析范围：本表配置与既有固定任务；未进行论文写作、系统开发、模型重训或新增外部文献判断。',
        '', '复算命令：`OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/rp1/review_coverage_scale_v1.py verify`。表格生成：同脚本`tables`。运行命令与监控日志见`artifacts/domain_expansion_v5_tmp/coverage_scale_run.log`。']
    lines += ['', '本批核心结果：Li2005在CoverType两个新规模均为检测3/3、完整指纹3/3，但2q后均失败；QIM在16384行检测/消息及2q检测/消息均3/3，但分类预测改变60/61/61条（约占修改范围0.37%）；Shehab两个规模均检测0/3。此处统计不能替代具体用途是否容忍这些变化的判断。']
    (run.REPORT/'report.md').write_text('\n'.join(lines)+'\n')


def update_current(summary):
    """Update only live navigation; retain frozen experiment reports as history."""
    current='''# 当前数值数据水印 benchmark

**已完成：新增方法覆盖补齐＋代表方法的输入规模验证。**

[本轮综合报告](reports/rp1_coverage_scale_v1/report.md) · [研究总览](docs/RP1_Benchmark_Overview_Current.md) · [当前架构](docs/Project_Architecture_Current_v6.md) · [适用条件](docs/RP1_Applicability_Conditions_Current.md)

| 内容 | 当前状态 |
|---|---|
| 数据与方法 | 21个数值数据源；26项直接嵌入＋5项零水印 |
| 直接嵌入矩阵 | 546组合＝422已评价（含失败）＋124结构不兼容；未评价0 |
| 零水印矩阵 | 105组合＝50已评价＋7已知编码退化预检＋48未评价 |
| 新三项覆盖 | Li2005评价21/21数据源；DCT2018评价21/21；BC2009评价14/21，其余7项编码退化复用证据 |
| 本批新实验 | 18个直接组合＋29个零水印组合；另有6个CoverType规模配置，合计342条登记/实验记录 |
| CoverType规模 | Li2005、QIM、Shehab新增4096和16384行；旧512/2048行结果保留，不代表全量58万行嵌入 |
| 复核 | 新成品哈希、冻结数据/模型/代码、检测复算、任务重放及阈值重算通过，详见收据 |
| 候选边界 | Kamran2013整体适配未完成；Hamadou2011已按用户决定撤出 |

结果入口：

- [546组合统一主表](reports/rp1_coverage_scale_v1/current_main_table.csv) · [直接覆盖矩阵](docs/RP1_Method_Dataset_Coverage_Current.csv)
- [新增Li2005覆盖主表](reports/rp1_coverage_scale_v1/coverage_main_table.csv) · [CoverType规模对照](reports/rp1_coverage_scale_v1/scale_main_table.csv)
- [新增零水印主表](reports/rp1_coverage_scale_v1/zero_main_table.csv) · [零水印覆盖](docs/RP1_Zero_Method_Dataset_Coverage_Current.csv)
- [54组合审查](reports/rp1_coverage_scale_v1/compatibility_audit.csv) · [逐次验证](reports/rp1_coverage_scale_v1/validation_details.csv) · [复核收据](results/rp1_coverage_scale_v1/verification.json)

关键结果：Li2005在CoverType扩大记录数后完整恢复改善，但2q精度处理仍失败；QIM在16384行的检测、完整消息及2q验证均3/3，存在分类变化；Shehab扩大记录数后仍未通过。功能、消息量、原数据依赖、输入规模与辅助信息分别保留，不以一项总分决定科学可用性。

范围：通用/科学数值表、真实序列与数值时空网格；排除图像、音视频、模型权重及生成数据水印。零水印本批无鲁棒性实验，原值不变复用任务输出。论文和系统暂缓。

历史：[CoverType初批](reports/rp1_covertype_expansion_v1/report.md)、[v10整合](reports/rp1_evidence_completion_v10/report.md)、[零水印v2](reports/rp1_zero_expansion_v2/report.md)、[综述全文核查](reports/rp1_rani2022_coverage_audit_v1/report.md)。历史冻结结果不改写。
'''
    (ROOT/'CURRENT.md').write_text(current)
    scope_path=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json'
    scope=read(scope_path)
    if 'previous_counts_covertype_v1' not in scope:scope['previous_counts_covertype_v1']=scope['current_counts']
    scope['current_counts']=summary
    scope['current_evidence']='reports/rp1_coverage_scale_v1/report.md'
    scope['comparison_policy']='direct and zero separately counted; scale points not new pairs; historical supports/null protocols kept; known encoding degeneracy is prechecked, not a new experiment'
    write(scope_path,scope)
    overview=ROOT/'docs/RP1_Benchmark_Overview_Current.md'
    text=overview.read_text()
    start=text.index('**26项直接方法：**')
    end=text.index('数据量、字段、划分、模型与来源') if '数据量、字段、划分、模型与来源' in text else text.index('每个数据源的实际选取范围')
    preserved=text[start:end]
    overview.write_text('''# 数值数据水印Benchmark：目标与当前进度

当前已完成新增三项方法覆盖补齐及CoverType输入规模验证。研究重点仍是实验覆盖与评价有效性，论文和系统暂缓。

目标：在通用数值数据与科学数值数据上，比较检测/消息恢复、扰动与字段约束、科学指标或固定任务变化、辅助信息及成本。允许失败配置；未登记用途容差时报告实际变化，不自行判定普遍科学可用性。范围排除原论文面向图像、音视频、模型权重或生成数据的水印方案。

| 内容 | 当前进度 | 证据 |
|---|---|---|
| 数据与方法 | 21数据源；26直接方法＋5零水印方法 | 下方清单 |
| 直接覆盖 | 422已评价＋124结构不兼容＝546，未评价0 | [统一主表](../reports/rp1_coverage_scale_v1/current_main_table.csv) |
| 零水印覆盖 | 50已评价＋7编码退化预检＋48未评价＝105 | [覆盖矩阵](RP1_Zero_Method_Dataset_Coverage_Current.csv) |
| 新三项 | Li2005与DCT各21数据源实测；BC14实测＋7预检退化 | [审查](../reports/rp1_coverage_scale_v1/compatibility_audit.csv) |
| 输入规模 | CoverType三方法×4096/16384行，共6配置；复用旧512/2048结果 | [规模主表](../reports/rp1_coverage_scale_v1/scale_main_table.csv) |
| 验证与任务 | 本批72份直接验证成品＋174次零水印登记；原模型/任务复用 | [复核收据](../results/rp1_coverage_scale_v1/verification.json) |

'''+preserved+'''
每个数据源的实际选取范围与字段以metadata和协议为准。表格行、完整时间窗口、空间轨迹及其展开数值行分别登记；不是21数据源全部数据都逐方法嵌入。开发、校准、验证分离，密钥重复与规模配置不计作独立数据源。

本批发现：Li2005扩大CoverType输入后能完整恢复，但2q处理后失败；QIM/16384行通过本批检测与消息检查但改变少量分类；Shehab扩大规模后仍检测失败。RNA-Seq和Concrete的记录数不足以覆盖全部指纹位，字段多不等于投票次数多。零水印自核验通过不意味着能发现所有内容变化。

54个待审组合已处理：18直接＋29零水印新实测，7项BC编码退化复用证据；五个分类输出接口错误已修复并复核，保留初始错误记录。全体比较条件、反例、任务增量、成本见[综合报告](../reports/rp1_coverage_scale_v1/report.md)及[适用条件](RP1_Applicability_Conditions_Current.md)。

当前尚有48个零水印组合未评价，均来自其他三项零水印方法；这不属于本批新三项的遗漏。Kamran2013整体适配未完成，不阻塞已完成比较。Hamadou2011已按用户决定撤出。Rani–Halder2022的15项实测方法对应情况仍见[方法身份对照](../reports/rp1_covertype_expansion_v1/experimental15_crosswalk_current.csv)，不因跨数据覆盖扩大而改变文献机制覆盖数。

下一步应优先处理会影响结论的剩余覆盖：评估其余三项零水印的48个组合是否提供新增证据，并用现有结果确定必要处理条件；不再自动扩大全部方法×全部规模×全部扰动的实验乘积。

入口：[当前总入口](../CURRENT.md)、[总体规划](RP1_Benchmark_Master_Plan.md)、[评价方案](RP1_Evaluation_Design_v1.md)、[范围登记](../configs/rp1/numerical_scope_v4/method_scope.json)、[架构](Project_Architecture_Current_v6.md)。
''')
    condition=ROOT/'docs/RP1_Applicability_Conditions_Current.md';old=condition.read_text()
    historical=old[old.index('## 历史v10'):]
    condition.write_text('''# 当前适用条件简表

当前26项直接方法、5项零水印、21数据源；直接422已评价组合与124结构不兼容分开，零水印50实测与7编码退化预检分开。以下结论只对已验证配置成立。

| 配置 | 本批结果 | 适用边界 |
|---|---|---|
| Li2005 / CoverType /4096与16384行 | 两个规模均检测3/3、完整指纹3/3；旧512行完整恢复0/3 | 2q后检测和完整指纹均0/3；扩大输入改善恢复，不代表处理鲁棒 |
| QIM / CoverType /4096行 | 完整消息3/3，但检测与2q检测均2/3 | 一次错误凭据组误接受使条件误报率上限超过门槛；消息正确不能替代负例检查 |
| QIM / CoverType /16384行 | 检测、完整消息及2q检测/消息均3/3 | 分类改变60/61/61条，约占修改范围0.37%；用途是否接受需明确要求 |
| Shehab / CoverType /2048、4096、16384行 | 各配置检测0/3 | 达到容量且增加记录数仍未通过当前预算与检测协议；不支持无限外推 |
| Li2005 / RNA-Seq、Concrete | 未覆盖部分64位指纹，完整恢复0/3 | 每条记录贡献一次投票；高维特征不补足记录数。主表记录实际样本数和未覆盖位数 |
| Li2005 / OISST、PDEBench | 完整指纹均3/3；通用检测分别1/3、2/3 | 部分匹配分数判据比完整指纹精确判据更易受负例得分影响；两种功能分别看 |
| BC2009 int64适配 | 14数据源实测；7数据源在选取正/负输入上全非负而跳过重复实验 | 最高位特征不能发现大量保持符号的数值变化；不是所有原文编码的结论 |
| DCT2018适配 | 21数据源实测；原数据自核验与内容/单值变化分别报告 | 既有正比例缩放碰撞仍成立，不能认定完整内容认证 |
| DCT2018 / OISST单字段 | 不同内容误接受3/3 | 1×1子块只保留符号，正数内容变化无法区分 |
| DCT2018 / RNA-Seq、Gas Sensor | 两者错误密钥各接受27/27 | 行数不超过字段数导致单分组，当前分组密钥失去作用 |

[新增覆盖](../reports/rp1_coverage_scale_v1/coverage_main_table.csv) · [规模主表](../reports/rp1_coverage_scale_v1/scale_main_table.csv) · [零水印结果](../reports/rp1_coverage_scale_v1/zero_main_table.csv) · [综合报告](../reports/rp1_coverage_scale_v1/report.md)。

任务结果包括原数据、表示对照和候选。OISST按MHW、DHW及等级输出分别解释水印增量；不能将表示误差算作水印影响。CoverType同时保留整个验证集和实际修改范围的任务变化。3次重复来自同一划分，0/59条件错误凭据检查不保证总体误报率或多数据集同时有效。

零水印本批不做鲁棒性实验；未修改数值，复用原始任务结果。旧512/2048与新增规模的负例池不同，比较保留协议差异。

'''+historical)
    arch=ROOT/'docs/Project_Architecture_Current_v6.md';text=arch.read_text()
    text=text.replace('../results/rp1_covertype_expansion_v1/summary.json','../results/rp1_coverage_scale_v1/summary.json').replace('../reports/rp1_covertype_expansion_v1/current_main_table.csv','../reports/rp1_coverage_scale_v1/current_main_table.csv')
    marker='<!-- coverage-scale-current -->'
    if marker not in text:
        text+='''\n<!-- coverage-scale-current -->
## 当前覆盖与规模实验

| 位置 | 内容 |
|---|---|
| scripts/rp1/coverage_scale_v1.py | 映射预检、冻结协议、覆盖与规模执行；复用旧准备数据和模型 |
| scripts/rp1/coverage_scale_task_addendum_v1.py | 五个一维分类输出的汇总适配；未改变实验算法与阈值 |
| scripts/rp1/review_coverage_scale_v1.py | 检测/任务复算、分组主表和当前导航更新 |
| src/watermark/benchmark/classic_execution_v2.py | Li位置缓存及BC整数转换优化；原方法输出等价测试 |
| configs/rp1/coverage_scale_v1/ | 54组合审查、可逆记录映射、冻结协议、任务输出追加说明 |
| results/rp1_coverage_scale_v1/coverage/ | 新18项Li2005数据组合的成品和检测/任务结果 |
| results/rp1_coverage_scale_v1/scale/ | CoverType三方法×两个新增记录数配置 |
| results/rp1_coverage_scale_v1/zero/ | 29个零水印组合的证书与基本/完整性核验；无水印数据副本 |
| results/rp1_coverage_scale_v1/controls/ | 仅新增规模任务对照；旧覆盖对照直接引用 |
| reports/rp1_coverage_scale_v1/ | 当前总表、新覆盖表、规模表、零水印表、54组合审查与报告 |

当前注册仍为21数据源、26直接＋5零水印；规模点不增加数据源/方法计数。系统与论文未扩展。本批没有复制全部原数据或重新训练模型。旧报告生成器会生成对应历史批次，更新当前入口请使用coverage_scale的tables命令。
'''
    arch.write_text(text)
    plan=ROOT/'docs/RP1_Next_Batch_Coverage_Scale_v1.md';text=plan.read_text()
    text=text.replace('状态：执行建议与验收范围，尚未启动本批实验。','状态：本批已完成并复核；结果见[综合报告](../reports/rp1_coverage_scale_v1/report.md)。下文保留执行前的计划与验收范围。')
    plan.write_text(text)
    master=ROOT/'docs/RP1_Benchmark_Master_Plan.md';text=master.read_text()
    notice='当前数量与执行状态以[研究总览](RP1_Benchmark_Overview_Current.md)和[CURRENT](../CURRENT.md)为准。已完成新增三项覆盖与六个规模配置；下方批次数字保留历史含义，不覆盖当前26直接＋5零水印、21数据源的范围。'
    if notice not in text:text=text.replace('# RP1 Benchmark总体研究与实施规划','# RP1 Benchmark总体研究与实施规划\n\n'+notice,1)
    master.write_text(text)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['verify','tables']);args=ap.parse_args()
    if args.action=='verify':verify()
    else:
        new,scale,zero,s=tables();report(new,scale,zero,s);update_current(s);print(json.dumps(s),flush=True)


if __name__=='__main__':main()
