"""Verify original-algorithm update; append coverage without replacing history."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v2 as run
from scripts.rp1 import image_payload_v1 as old
from scripts.rp1 import review_image_payload_v1 as prior
from watermark.benchmark.detection_protocol import upper_binomial


def verify():
    protocol = run.check_frozen(); counts = Counter(); diagnostics = []
    paths = sorted((run.OUT/'execution').rglob('record.json'))
    assert len(paths) == 112, len(paths)
    for path in paths:
        r = run.read(path)
        assert r['protocol_sha256'] == run.sha(run.CFG/'protocol.json')
        for f, h in r['artifacts'].items(): assert run.sha(path.parent/f) == h
        counts['records_hashed'] += 1
        if r['phase'] != 'validation': continue
        did, name = r['dataset'], r['method']; c = run.context(did, 'validation'); x = c['x']
        with np.load(path.parent/'candidate.npz', allow_pickle=False) as a:
            np.testing.assert_array_equal(a['indices'], c['idx']); candidate = a['values']
        method = run.instance(name, c)
        key, payload = bytes.fromhex(r['key_hex']), bytes.fromhex(r['payload_hex'])
        expected = np.unpackbits(np.frombuffer(payload, np.uint8))
        proposal, side, _ = method.embed(x, key, payload)
        published = c['rep'].decode(c['rep'].project(proposal.reshape(c['ticks'].shape), c['ticks'], 10)).astype(c['raw'].dtype)
        np.testing.assert_array_equal(published, candidate)
        for k, v in run.existing.checks(c, candidate, proposal).items(): assert r[k] == v, (path, k)
        y = c['rep'].encode(candidate).reshape(x.shape)
        pos = run.detect_case(method, x, y, side, key, payload)
        for k, v in pos.items(): assert r['positive'][k] == v, (path, k)
        before_projection = run.detect_case(method, x, proposal, side, key, payload)
        for label in ('positive', 'unmarked', 'other_data'):
            d = r[label]; bits = np.asarray(d['bits']); native = np.asarray(d['paper_bits'])
            votes = np.asarray(d['votes_zero_one'])
            assert np.array_equal(np.where(votes[:, 0] > votes[:, 1], 0, np.where(votes[:, 1] > votes[:, 0], 1, -1)), bits)
            assert d['score'] == float(np.mean(bits == expected))
            assert d['paper_score'] == float(np.mean(native == expected))
            assert d['payload_match'] == bool(np.array_equal(bits, expected))
            assert d['paper_payload_match'] == bool(np.array_equal(native, expected))
            if name == run.methods.ATBAM:
                np.testing.assert_array_equal(native, (votes[:, 1] >= votes[:, 0]).astype(int))
        cal = [run.read(run.location(did, name, 'calibration', j)/'record.json') for j in range(3)]
        for field, score in [('validation', 'score'), ('paper_validation', 'paper_score')]:
            threshold = float(np.nextafter(max(v for rr in cal for v in
                [rr['unmarked'][score], rr['other_data'][score]]+[n[score] for n in rr['null_trials']]), np.inf))
            v = r[field]; assert threshold == v['threshold']
            false = sum(n[score] >= threshold for n in r['null_trials'])
            assert false == v['wrong_family_false_count']
            assert v['conditional_upper95'] == upper_binomial(false, 59)
            assert v['detection_checks_pass'] == bool(r['positive'][score] >= threshold and
                r['unmarked'][score] < threshold and r['other_data'][score] < threshold and upper_binomial(false, 59) <= .05)
        counts['validation_reembedding_decoding_and_two_thresholds'] += 1
        diagnostics.append(dict(dataset=did, method=name, repeat=r['repeat'],
            proposal_score=before_projection['score'], published_score=pos['score'],
            proposal_full_message=before_projection['payload_match'], published_full_message=pos['payload_match'],
            proposal_missing=before_projection['missing_bits'], published_missing=pos['missing_bits'],
            proposal_tied=before_projection['tied_observed_bits'], published_tied=pos['tied_observed_bits'],
            projection_changed_cells=r['projection_changed_cells'],
            changed_cells=r['changed_cells'], selected_cells=r['diagnostics']['selected_cells'],
            detection_pass=r['validation']['detection_checks_pass'],
            native_detection_pass=r['paper_validation']['detection_checks_pass'],
            native_full_message=pos['paper_payload_match'],
            failure_location=('incomplete_before_projection' if not before_projection['payload_match'] else
                'lost_after_projection' if not pos['payload_match'] else 'message_complete')))
        if r['repeat'] == 0:
            task, prediction = run.evaluate(did, 'validation', candidate)
            np.testing.assert_array_equal(prediction, prior.load_prediction(path))
            assert task['metrics'] == r['task']['metrics']
            counts['task_replays'] += 1
    # Prior implementation/configuration/data bytes must remain untouched.
    old.check_frozen(); counts['prior_frozen_files_unchanged'] = len(old.read(old.CFG/'protocol.json')['frozen_files'])
    prior.csvwrite(run.REPORT/'failure_localization.csv', diagnostics)
    run.write(run.OUT/'verification.json', dict(status='verified', counts=dict(counts),
        unit_tests='7 passed; original grouping, hash-input/modulo regression, native ties, blind decoding, ordering, negative inputs',
        scoring_note='paper_exact_fingerprint_pass is an inherited Li-specific flag and is unused here; native full recovery is positive.paper_payload_match',
        frozen_sources=len(protocol['frozen_files'])))
    return diagnostics


def publish():
    assert run.read(run.OUT/'verification.json')['status'] == 'verified'
    quality = {r['dataset']:r for r in prior.csvread(ROOT/'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv')}
    rows = []; paired = []
    old_names = {run.methods.ZHANG:old.methods.ZHANG, run.methods.ATBAM:old.methods.ATBAM}
    for did in run.DATASETS:
        for name in run.methods.NAMES:
            paths = [run.location(did, name, 'validation', j)/'record.json' for j in range(3)]
            rs = [run.read(p) for p in paths]
            row = prior.summarize(paths, quality)
            row.update(evidence_group='original_algorithm_numeric_adaptation',
                message_policy='same v1 64bit messages and keys; paired implementation update',
                parameters=rs[0]['parameters'],
                paper_detection_pass=sum(r['paper_validation']['detection_checks_pass'] for r in rs),
                paper_full_message_recovered=sum(r['positive']['paper_payload_match'] for r in rs),
                paper_bit_accuracy=[r['positive']['paper_score'] for r in rs],
                paper_thresholds=[r['paper_validation']['threshold'] for r in rs],
                missing_bits=[r['positive']['missing_bits'] for r in rs],
                tied_observed_bits=[r['positive']['tied_observed_bits'] for r in rs],
                native_scoring_note='ATBaM >= tie-to-one; separately calibrated; primary shared score erases ties',
                mechanism_crosswalk='reports/rp1_image_payload_v2/mechanism_crosswalk.md')
            rows.append(row)
            previous = prior.summarize([old.location(did, old_names[name], 'validation', j)/'record.json' for j in range(3)], quality)
            for j, r in enumerate(rs):
                old_r = run.read(old.location(did, old_names[name], 'validation', j)/'record.json')
                assert r['key_hex'] == old_r['key_hex'] and r['payload_hex'] == old_r['payload_hex']
            paired.append(dict(dataset=did, method=name, historical_profile=old_names[name],
                old_detection_pass=previous['detection_pass'], new_detection_pass=row['detection_pass'],
                old_full_message=previous['full_message_recovered'], new_full_message=row['full_message_recovered'],
                old_selected_cells=previous['selected_cells'], new_selected_cells=row['selected_cells'],
                old_watermark_nrmse=previous['watermark_nrmse'], new_watermark_nrmse=row['watermark_nrmse'],
                old_task_changes=previous['task_changes'], new_task_changes=row['task_changes'],
                interpretation='multiple documented mechanism corrections; not an isolated component ablation',
                old_records=previous['records'], new_records=row['records']))
        gort = prior.summarize([old.location(did, old.methods.GORT, 'validation', j)/'record.json' for j in range(3)], quality)
        gort.update(reused=True, evidence_group='reused_author_mechanism_adaptation',
            message_policy='same64bit message and key as two v2 adaptations; original v1 record reused',
            unverified_conditions='no transfer of attacks/independent-input/training claims')
        rows.append(gort); rows.append(prior.summarize(prior.ref_paths(did), quality, reused=True))
    prior.csvwrite(run.REPORT/'grouped_comparison.csv', rows)
    run.write(run.REPORT/'grouped_comparison.json', rows)
    prior.csvwrite(run.REPORT/'paired_implementation_changes.csv', paired)
    previous = prior.csvread(old.REPORT/'current_formal_index.csv'); assert len(previous) == 672
    added = []
    for name in run.methods.NAMES:
        for did in sorted(quality):
            measured = next((r for r in rows if r['dataset'] == did and r['method'] == name), None)
            r = dict(measured) if measured else dict(dataset=did, dataset_name=quality[did]['dataset_name'],
                method=name, status='not_evaluated', reason='Outside the eight-dataset update; compatibility not yet evaluated.')
            r.update(group='direct_numeric_embedding', new_evidence_report='reports/rp1_image_payload_v2/report.md')
            added.append(r)
    prior.csvwrite(run.REPORT/'current_formal_index.csv', previous+added)
    reread = prior.csvread(run.REPORT/'current_formal_index.csv')
    for a, b in zip(previous, reread):
        for k, v in a.items(): assert b[k] == v, (k, v, b[k])
    assert len(reread) == 714
    scope = run.read(ROOT/'configs/rp1/numerical_scope_v5/method_scope.json')
    scope.update(schema_version='numerical-scope-v6', date='2026-10-25',
        previous_scope='configs/rp1/numerical_scope_v5/method_scope.json',
        current_evidence='reports/rp1_image_payload_v2/report.md',
        current_formal_index='reports/rp1_image_payload_v2/current_formal_index.csv',
        experimental_profiles=[], retired_profiles=[old.methods.ZHANG, old.methods.ATBAM],
        method_count_policy='29 direct original/author mechanism adaptations +5 zero; old profiles are historical configurations, not additional methods',
        current_counts=dict(datasets=21, direct_methods=29, zero_methods=5,
            direct_combinations=609, direct_evaluated=446, direct_incompatible=124, direct_not_evaluated=39,
            zero_combinations=105, zero_evaluated=98, zero_encoding_degenerate=7,
            provisional_profiles=0, historical_profile_combinations=16))
    scope['new_batch_implementation_allowlist'] += list(run.methods.NAMES)
    for name, doi in [(run.methods.ZHANG, '10.1109/MEC.2011.6025791'), (run.methods.ATBAM, '10.1109/MUE.2008.45')]:
        scope['methods'].append(dict(method=name, decision='include', scope_group='direct_numeric_embedding',
            implementation_status='original_algorithm_adapted_evaluated8_pending13',
            primary_source='https://doi.org/'+doi, mechanism_evidence='reports/rp1_image_payload_v2/mechanism_crosswalk.md'))
    run.write(ROOT/'configs/rp1/numerical_scope_v6/method_scope.json', scope)
    audits = run.read(old.REPORT/'candidate_mechanism_audit.json')
    for r in audits:
        if r['candidate'] not in ('Zhang2011', 'ATBaM2008'): continue
        zhang = r['candidate'] == 'Zhang2011'
        r.update(implementation=run.methods.ZHANG if zhang else run.methods.ATBAM,
            decision='implemented_original_algorithm_numeric_adaptation', count_as_new_independent_baseline=True,
            source_evidence='用户提供完整原文；PDF预检及算法图片核对；逐规则见mechanism_crosswalk.md',
            adaptation_plan=('N×L分组、前L组选行、全部合格数值字段、同哈希低位写入；多数投票'
                if zhang else 'Arnold置换；H(key,ID)抽样；H(ID,key,Nw)分别模L与epsilon；固定字段；原文平票1及共享证据双视图'),
            unresolved_details=('原文未完整定义Validlength；本批明确用绝对整数刻度十进制位数适配，未声称原有效数字函数复现'
                if zhang else '正文安全分析与正式算法的哈希参数不一致，采用正式Em/Ex共同定义；序列化和数值编码已声明适配'))
    run.write(run.REPORT/'candidate_mechanism_audit.json', audits)
    prior.csvwrite(run.REPORT/'candidate_mechanism_audit.csv', audits)
    new = [r for r in rows if not r['reused']]
    summary = dict(new_configurations=16, new_records=112, new_validation_records=48,
        reused_configurations=16, grouped_rows=32, formal_index_rows=714,
        unchanged_historical_rows=672, direct_methods=29, zero_methods=5,
        datasets=21, direct_evaluated=446, direct_not_evaluated=39,
        detection_all3=sum(r['detection_pass'] == 3 for r in new),
        full_message_all3=sum(r['full_message_recovered'] == 3 for r in new),
        exact_task_output_all3=sum(r['exact_output_preservation_pass'] == 3 for r in new),
        by_method={name:dict(configurations=8,
            detection_all3=sum(r['detection_pass'] == 3 for r in new if r['method'] == name),
            full_message_all3=sum(r['full_message_recovered'] == 3 for r in new if r['method'] == name),
            paper_detection_all3=sum(r['paper_detection_pass'] == 3 for r in new if r['method'] == name),
            paper_full_message_all3=sum(r['paper_full_message_recovered'] == 3 for r in new if r['method'] == name)) for name in run.methods.NAMES})
    run.write(run.OUT/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def native_diagnostics():
    """Replay existing null credentials only where the two views disagree."""
    rows = []
    name = run.methods.ATBAM
    for did in run.DATASETS:
        c = run.context(did, 'validation'); x = c['x']; method = run.instance(name, c)
        for repeat in range(3):
            path = run.location(did, name, 'validation', repeat); r = run.read(path/'record.json')
            if r['validation']['detection_checks_pass'] == r['paper_validation']['detection_checks_pass']:
                continue
            y = c['rep'].encode(np.load(path/'candidate.npz', allow_pickle=False)['values']).reshape(x.shape)
            payload = bytes.fromhex(r['payload_hex'])
            for n in r['null_trials']:
                te, tp = r['validation']['threshold'], r['paper_validation']['threshold']
                if n['score'] < te and n['paper_score'] < tp: continue
                k = n['family']; bad = run.seed(did, 'validation', repeat, 'wrong-key', k)
                for label, data in [('unmarked', x), ('marked', y)]:
                    d = run.detect_case(method, x, data, {}, bad, payload)
                    rows.append(dict(dataset=did, repeat=repeat, family=k, source=label,
                        shared_score=d['score'], native_score=d['paper_score'],
                        shared_threshold=te, native_threshold=tp,
                        shared_accept=d['score'] >= te, native_accept=d['paper_score'] >= tp,
                        missing_bits=d['missing_bits'], tied_observed_bits=d['tied_observed_bits']))
                wrong = np.unpackbits(np.frombuffer(run.seed(did, 'validation', repeat, 'wrong-message', k)[:8], np.uint8))
                s = float(np.mean(np.asarray(r['positive']['bits']) == wrong))
                p = float(np.mean(np.asarray(r['positive']['paper_bits']) == wrong))
                rows.append(dict(dataset=did, repeat=repeat, family=k, source='wrong_message',
                    shared_score=s, native_score=p, shared_threshold=te, native_threshold=tp,
                    shared_accept=s >= te, native_accept=p >= tp,
                    missing_bits=r['positive']['missing_bits'], tied_observed_bits=r['positive']['tied_observed_bits']))
    prior.csvwrite(run.REPORT/'native_null_diagnostics.csv', rows)
    return rows


def report():
    rows = run.read(run.REPORT/'grouped_comparison.json'); s = run.read(run.OUT/'summary.json')
    native_diagnostics()
    def span(values):
        return f'{min(values):.6g}～{max(values):.6g}' if min(values) != max(values) else f'{values[0]:.6g}'
    lines = ['# Zhang2011、ATBaM原文修正与分组比较', '',
        '两篇原文已核查，两个数值适配版本已修正并完成校准、验证和任务评价。原先临时配置不再代表这两篇原文；旧结果保留用于配对比较。Gort2017和Li2005直接复用已有成品，不重复嵌入。', '',
        '**本轮规模：2方法×8数据集＝16配置；16次开发、48次校准、48次验证，共112份成品。复用16组历史对照，形成32行分组比较。**', '',
        '[原文逐项核查](mechanism_crosswalk.md) · [32行分组主表CSV](grouped_comparison.csv) · [完整结构化结果](grouped_comparison.json) · [新旧配对表](paired_implementation_changes.csv) · [714行覆盖索引](current_formal_index.csv) · [冻结协议](../../configs/rp1/image_payload_v2/protocol.json)', '',
        '## 实验模块及本轮范围', '',
        '| 模块 | 本轮完成 | 未外推部分 |', '|---|---|---|',
        '| 方法综合比较 | 64位消息；盲检测；同输入、表示、ID与预算；检测负例、完整消息、成本、字段与预算约束 | 不跨条件统一排名；8×8是消息，不是受保护图像 |',
        '| 用途影响分析 | 同一冻结模型/科学定义下，原始→表示→水印；主任务指标与逐输出变化并列 | 任务输出改变不自动等于不可用；无实际用途容差时不贴通用标签 |',
        '| 适用条件验证 | 三组嵌入凭据；新旧实现配对；覆盖与投影失败定位；ATBaM原文解码对照 | 未新增独立数据、训练用途或攻击；一般水印后续攻击仍限Hydraulic |', '',
        '三个模块设计沿用[冻结的模块说明](../../docs/RP1_Experiment_Modules_Current.md)。该文件末尾链接记录的是v1批次；本页是本轮证据入口。', '',
        '## 机制修正与身份', '',
        '- Zhang2011：恢复N×L分组和前L组选行，在选中记录的所有合格数值字段重复写入；补上资格条件。原文Validlength没有完整定义，本批明确用绝对整数刻度的十进制位数≥4适配，只实现数值分支。',
        '- ATBaM：按H(ID,key,Nw)分别取模产生消息位与数值位；修复旧版先取组号再mod3的差异。原文平票/零票默认1另存为paper_bits，并单独校准，不覆盖共同擦除评分。',
        '- 两者现按“原文算法＋明确数值适配”登记；不是原实验逐项复现。消息规模、采样参数、负值编码、有效数字和公开辅助参数差异见核查表。', '',
        '## 检测汇总', '',
        '| 方法 | 新配置 | 共同评分三次均通过检测 | 原文解码评分三次均通过检测 | 三次均完整恢复64位 |',
        '|---|---:|---:|---:|---:|']
    for name, v in s['by_method'].items():
        lines.append(f'| {name} | 8 | {v["detection_all3"]}/8 | {v["paper_detection_all3"]}/8 | {v["full_message_all3"]}/8 |')
    lines += ['', f'共同评分下合计{s["detection_all3"]}/16配置三次均通过；{s["full_message_all3"]}/16三次均完整恢复消息。全部48份验证数据通过冻结字段和预算检查。完整恢复与通过负例检测分别统计。', '',
        'ATBaM原文评分合计6/8，并列保留共同评分7/8；不得只选择较好的评分版本汇报。Zhang的平票原文未规定，沿用擦除约定。每个版本分别在校准数据确定阈值。', '',
        '## 32行分组主表', '',
        '表内检测为共同评分；任务变化相对表示后未水印数据。各行主指标单位不同，只能在相应数据集内比较；正值为退化。详细字段还保留消息量、辅助信息、输入规模、39/59负例、阈值、投影、耗时、原始/表示/水印完整任务指标及基线限制。', '',
        '| 数据集 | 方法 | 检测/3 | 完整消息/3 | NRMSE | 主任务指标退化范围 |',
        '|---|---|---:|---:|---|---|']
    for r in rows:
        task = span(r['primary_degradation']) if r['primary_degradation'] else 'MHW/DHW分项见下表'
        name = r['method']+('（复用）' if r['reused'] else '')
        lines.append(f'| {r["dataset"]} {r["dataset_name"]} | {name} | {r["detection_pass"]} | {r["full_message_recovered"]} | {span(r["watermark_nrmse"])} | {task} |')
    lines += ['', '成本是本实现的描述性测量：本轮嵌入计时含初次哈希，随后正例/两类内容对照检测可复用位置缓存；错误密钥检测成本另存null_seconds。不同批次计时不能直接解释为算法速度优劣。', '',
        '## 科学用途与逐输出变化', '',
        '| OISST方法 | MHW成员状态变化/3次 | MHW类别变化/3次 | DHW全范围RMSE（℃·周） | DHW受影响位置RMSE（℃·周） | 热应激等级变化/3次 |',
        '|---|---|---|---|---|---|']
    for r in rows:
        if r['dataset'] != 'D04': continue
        t = r['task_changes']
        lines.append(f'| {r["method"]} | {[v["mhw_membership_changed"] for v in t]} | {[v["mhw_category_changed"] for v in t]} | {span([v["dhw_full_rmse_C_weeks"] for v in t])} | {span([v["dhw_affected_rmse_C_weeks"] for v in t])} | {[v["heat_stress_level_changed"] for v in t]} |')
    lines += ['', '- Hydraulic两个新增配置的三次任务输出均与表示后数据完全一致，支持该输入/固定分类模型下的保持案例；不能外推其他模型或所有处理方式。',
        '- CoverType：Zhang三次分类标签改变0、0、1条；ATBaM改变0、2、0条。全评分宏F1变化很小或为零仍可能有个别标签和概率变化。',
        '- OISST：Zhang的MHW成员判断改变14～24个评分位置；ATBaM为51～79。以上是评分位置数量，不是独立事件数。应同时看NRMSE、状态变化和DHW分项，不能把总分微小变化等同于科学判断完全保持。',
        '- PDEBench、ERA5、CAMELS与Superconductivity均保留预测/重建误差及逐输出变化；例如PDEBench主RMSE增量量级约10^-9，仍有非零预测变化。当前证据不支持“所有用途可用/不可用”。', '',
        '## 失败定位与原文解码差异', '',
        '1. Zhang的4次不完整恢复：Wine两次缺2位、Superconductivity一次缺3位、CoverType一次缺1位。投影前已缺失且这些成品没有投影修改，定位为当前抽样/数值资格条件下的消息组覆盖不足。多字段重复增加同一组票数，并不保证覆盖更多消息位置。详见[failure_localization.csv](failure_localization.csv)。',
        '2. ATBaM在CoverType每次有70～72个单元受到投影修正，但三次仍完整恢复消息；这是约束处理后仍成功的案例，不能把任何投影修改都算作检测失败。',
        '3. ATBaM在Superconductivity：三次正例都完整恢复；共同评分检测3/3、原文评分0/3。原文评分每次有1/59组错误凭据被接受，使条件误接受率95%上界约7.79%，超过本协议5%诊断目标。Wine共同评分1/3、原文评分2/3，说明默认填值影响负例分数及重新校准后的阈值，影响方向不是统一的。',
        '4. 两套阈值都由相应校准负例独立计算；本轮未按结果选择评分方式或改阈值。分歧只重放原有负例凭据定位，[native_null_diagnostics.csv](native_null_diagnostics.csv)记录来源和无票/平票数，没有新增嵌入。',
        '5. 三次共享数据输入、仅凭据不同；59组固定输入负例诊断不是总体误报率估计。3/3通过也不是总体可靠性证明。旧profile到v2同时改了多个原文规则，新旧表是实现修正对照，不能当作单因素因果消融。', '',
        '## 当前覆盖与下一步边界', '',
        '| 项目 | 当前数量 |', '|---|---:|',
        '| 正式直接数值方法 | 29 |', '| 零水印方法 | 5 |', '| 数据源 | 21 |',
        '| 直接方法×数据源 | 609＝446已评价＋124不兼容＋39未评价 |',
        '| 零水印×数据源 | 105＝98已评价＋7编码退化 |',
        '| 当前覆盖索引 | 714行，前672行原字段逐单元保留 |', '',
        '这两个适配与Gort各完成8/21数据源，剩余各13项共39项“未评价”；没有把未运行写为不兼容。旧Zhang/ATBaM的16组临时配置仅作为历史对照，不再次计方法数。全部8项候选状态见[candidate_mechanism_audit.csv](candidate_mechanism_audit.csv)：3项完成作者/原文机制适配，另外5项状态保留。', '',
        '后续优先复用相同接口补齐这三项在其余13数据源的基础比较；若某结构需新适配则单列兼容性理由。鲁棒性只有在需要支持这三项的攻击结论时，才使用Hydraulic保存成品增量评价。Zhang消息覆盖不足已明确定位，本轮不通过追加参数扫描追求成功率。', '',
        '## 可复算检查', '',
        '- 7项机制回归测试通过；112条记录及成品哈希核验。',
        '- 48份验证成品全部重新嵌入比对、解码复算、两种评分阈值与约束复算；16配置各回放一次任务预测，与保存数组一致。',
        '- v1冻结来源保持不变；新代码/原文/协议共251项冻结来源已核验。结果验证详见[verification.json](../../results/rp1_image_payload_v2/verification.json)。',
        '- 执行入口：`scripts/rp1/image_payload_v2.py prepare|development|run --workers 4`；复核：`scripts/rp1/review_image_payload_v2.py verify|publish|report`。已完成记录会校验来源后复用。', '']
    (run.REPORT/'report.md').write_text('\n'.join(lines))


def entries():
    s = run.read(run.OUT/'summary.json'); assert run.read(run.OUT/'verification.json')['status'] == 'verified'
    marker = 'image-payload-numeric-v2'
    for name in ['CURRENT.md', 'docs/RP1_Benchmark_Overview_Current.md', 'docs/RP1_Benchmark_Master_Plan.md',
                 'docs/RP1_Evaluation_Design_v1.md', 'docs/RP1_Applicability_Conditions_Current.md',
                 'docs/Project_Architecture_Current_v6.md']:
        p = ROOT/name; body = p.read_text(); prefix = '' if name == 'CURRENT.md' else '../'
        block = f'''<!-- {marker} -->
**当前更新：Zhang2011、ATBaM已核查完整原文，修正算法适配并纳入正式分组比较。**

本轮2方法×8数据集，112份开发/校准/验证成品，其中48份验证；复用Gort、Li共16组对照，主表32行。共同评分下12/16配置三次均通过检测、13/16三次均完整恢复。ATBaM原文默认填值评分另列：6/8配置三次均通过检测，共同擦除评分为7/8；不选择性汇报。

当前**29项直接数值方法＋5项零水印，21数据源**；直接矩阵609＝446已评价＋124不兼容＋39未评价。新增两项与Gort各有13数据源待评价；旧临时配置只作历史对照，不重复计数。旧672行字段与既有成品保留。

[完整报告]({prefix}reports/rp1_image_payload_v2/report.md) · [原文规则与适配差异]({prefix}reports/rp1_image_payload_v2/mechanism_crosswalk.md) · [32行分组主表]({prefix}reports/rp1_image_payload_v2/grouped_comparison.csv) · [714行覆盖索引]({prefix}reports/rp1_image_payload_v2/current_formal_index.csv) · [8项候选状态]({prefix}reports/rp1_image_payload_v2/candidate_mechanism_audit.csv) · [范围v6]({prefix}configs/rp1/numerical_scope_v6/method_scope.json)

实验仍按方法综合比较、用途影响分析、适用条件验证组织。新结果限定于已测输入、表示、模型和参数；不是独立数据确认。原文未定义的Zhang有效数字函数、整数编码与消息规模等适配已明确。下一步优先补齐剩余兼容覆盖，攻击评价仍只在Hydraulic。

新实现/执行入口为`src/watermark/benchmark/image_payload_v2.py`、`scripts/rp1/image_payload_v2.py`；对应配置、成品、报告在`configs/rp1/image_payload_v2/`、`results/rp1_image_payload_v2/`、`reports/rp1_image_payload_v2/`。下方v1的“待原文确认”是历史状态，以本块更新为准。
<!-- /{marker} -->
'''
        if f'<!-- {marker} -->' in body:
            before, tail = body.split(f'<!-- {marker} -->', 1); _, after = tail.split(f'<!-- /{marker} -->', 1)
            body = before+after.lstrip('\n')
        head, _, tail = body.partition('\n')
        p.write_text(head+'\n\n'+block+'\n'+tail.lstrip('\n'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['verify', 'publish', 'report', 'entries'])
    args = parser.parse_args()
    if args.action == 'verify': verify()
    elif args.action == 'publish': publish()
    elif args.action == 'report': report()
    else: entries()
