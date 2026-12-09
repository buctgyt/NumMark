#!/usr/bin/env python3
"""Aggregate all prespecified attempts and verify saved evidence; no new trials."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
import run_presence_validation_v4 as v


def check_stages(out, cfg):
    for rel, h in cfg['source_sha256'].items():
        v.core.require_equal(v.sha(v.ROOT/rel), h, 'frozen source '+rel)
    v.core.require_equal(v.sha(v.CONFIG), v.sha(out/'protocol.json'), 'protocol')
    count = 0
    for stage in ('data', 'reference', 'repetitions', 'nulls'):
        receipt = v.read(out/'execution'/f'{stage}.json')
        v.core.require_equal(receipt['status'], 'COMPLETE', stage)
        for rel, h in receipt['output_sha256'].items():
            v.core.require_equal(v.sha(out/rel), h, rel); count += 1
    return count


def cases(out, metrics):
    """First chronological failure per purpose/config; retrospective illustrations."""
    v.init_worker(out); s = v.STATE; folder = out/'report/cases'; folder.mkdir()
    index = []
    for p in s['cfg']['configurations']:
        rr = [r for r in metrics if r['point'] == p['id']]
        # A positive comparison means exactly the named DHW requirement, not all purposes.
        positive = next((r for r in rr if r['DHW_JOINT'] == 'met'), None)
        if positive:
            index.append(dict(point=p['id'], repeat=positive['repeat'], case='DHW_JOINT_met',
                         evidence=f'../repetitions/{p["id"]}/r{positive["repeat"]:03d}/metrics.json'))
        missed = next((r for r in rr if not r['detected']), None)
        if missed:
            index.append(dict(point=p['id'], repeat=missed['repeat'], case='correct_key_detection_failure',
                         evidence=f'../repetitions/{p["id"]}/r{missed["repeat"]:03d}/detection.json'))
        for kind, field in [('MHW','MHW_changes'), ('DHW4','DHW_ge4_changes'), ('DHW8','DHW_ge8_changes')]:
            r = next((r for r in rr if r[field] > 0), None)
            if r is None:
                continue
            sub = out/'repetitions'/p['id']/f'r{r["repeat"]:03d}'
            change = np.load(sub/'changed_decisions.npz')
            t, c = int(change[kind+'_time'][0]), int(change[kind+'_cell'][0])
            marked, q = v.core.read_host(sub/'host.nc')
            original = s['x'][:, c].copy(); candidate = original.copy(); candidate[s['ev']] = marked[:,c]*q
            changed = np.flatnonzero(candidate != original)
            mu = s['climatology']['seasonal'][:,c:c+1]; th = s['climatology']['threshold'][:,c:c+1]
            def calc(a):
                m, _, _ = v.science.mhw_events(s['dates'], a[:,None], mu, th)
                hs, dhw, level, _ = v.science.dhw_metrics(a[:,None], s['mmm'][c:c+1])
                return m[:,0], hs[:,0], dhw[:,0], level[:,0]
            om, oh, od, ol = calc(original); cm, ch, cd, cl = calc(candidate)
            if kind == 'MHW':
                decision = lambda m,d: bool(m[t])
                relevant = changed
            else:
                threshold = 4 if kind == 'DHW4' else 8
                decision = lambda m,d: bool(d[t] >= threshold)
                relevant = changed[(changed >= t-83) & (changed <= t)]
            a, b = decision(om,od), decision(cm,cd); assert a != b
            restores = []
            for tt in relevant:
                z = candidate.copy(); z[tt] = original[tt]; zm, _, zd, _ = calc(z)
                restores.append(dict(date=str(s['dates'][tt]), delta_ticks=int(round((candidate[tt]-original[tt])/q)),
                     restored_target=decision(zm,zd), equals_Original=decision(zm,zd)==a,
                     target_DHW_C_weeks=float(zd[t])))
            _,_,doy = v.science.calendar(s['dates'])
            name = f'{p["id"]}_r{r["repeat"]:03d}_{kind}'
            rec = dict(point=p['id'], repeat=r['repeat'], kind=kind,
                 selection='first failing repeat, then earliest changed decision; retrospective illustration',
                 date=str(s['dates'][t]), cell=c, lat=float(s['coords']['lat'][c]), lon=float(s['coords']['lon'][c]),
                 region_id=int(s['coords']['region_id'][c]), original_decision=a, candidate_decision=b,
                 target_input_changed=bool(candidate[t]!=original[t]), target_original_C=float(original[t]),
                 target_candidate_C=float(candidate[t]), q90_C=float(th[doy[t],0]), MMM_C=float(s['mmm'][c]),
                 original_DHW_C_weeks=float(od[t]), candidate_DHW_C_weeks=float(cd[t]),
                 changed_input_dates=[str(s['dates'][tt]) for tt in changed], single_date_restorations=restores,
                 counterfactual_identity='diagnostic undo of one cell-day perturbation, not a new watermark candidate')
            v.dump(folder/(name+'.json'), rec)
            np.savez_compressed(folder/(name+'.npz'), dates=s['dates'], original_C=original, candidate_C=candidate,
                 q90_C=th[doy,0], original_MHW=om, candidate_MHW=cm, original_DHW=od, candidate_DHW=cd,
                 original_HotSpot=oh, candidate_HotSpot=ch, original_level=ol, candidate_level=cl)
            index.append(dict(point=p['id'], repeat=r['repeat'], case=kind+'_changed', evidence='cases/'+name+'.json'))
    v.write_csv(out/'report/case_index.csv', index)
    return index


def summarize(out):
    cfg = v.read(out/'protocol.json'); check_stages(out, cfg)
    folder = out/'report'; folder.mkdir(exist_ok=False)
    metrics, verdicts, detection = [], [], []
    for p in cfg['configurations']:
        for i in range(cfg['repeats']):
            d = out/'repetitions'/p['id']/f'r{i:03d}'
            r = v.read(d/'metrics.json')
            assert r['point'] == p['id'] and r['repeat'] == i
            metrics.append(r); verdicts += v.read(d/'verdicts.json'); detection += v.read(d/'detection.json')
    assert len(metrics) == 354 and len(verdicts) == 2832 and len(detection) == 1416
    nulls = v.core.rows(out/'nulls/fixed_host_nulls.csv'); summary, purpose_rows = [], []
    for p in cfg['configurations']:
        pid = p['id']; rr = [r for r in metrics if r['point'] == pid]
        dd = [r for r in detection if r['point'] == pid]
        nn = [r for r in nulls if r['point'] == pid]; n = len(rr)
        paired_false = sum(any(x['accepted'] for x in dd if x['repeat'] == i and x['stage'] == 'paired_wrong_key') for i in range(n))
        fixed_false = sum(any(x['accepted'] == 'True' for x in nn if int(x['family']) == i) for i in range(n))
        x = dict(point=pid, method=p['method'], original_required=p['method'] == 'TabularMark',
                 information_bits=0, coded_bits=0, detection_function='presence',
                 parameters=json.dumps(p, ensure_ascii=False, sort_keys=True), repeats=n,
                 input_met=sum(r['input_constraints_met'] for r in rr), detected=sum(r['detected'] for r in rr),
                 correct_key_Original_accepts=sum(r['original_accepts'] for r in rr),
                 input_detection_gate_met=sum(r['observed_input_detection_gate'] for r in rr),
                 paired_wrong_false_families=paired_false, fixed_wrong_false_families=fixed_false,
                 fixed_wrong_upper95=v.bounds(fixed_false, n)['failure_upper95'],
                 input_RMS_min_C=min(r['input_RMS_C'] for r in rr), input_RMS_max_C=max(r['input_RMS_C'] for r in rr),
                 changed_values_min=min(r['changed_values'] for r in rr), changed_values_max=max(r['changed_values'] for r in rr),
                 max_input_abs_C=max(r['max_abs_C'] for r in rr),
                 actual_use_status='unconfirmed_requirements', confidence_scope='fixed 2022 host; pointwise')
        for req in cfg['requirements']:
            vv = [a for a in verdicts if a['point'] == pid and a['purpose'] == req['id']]
            assert len(vv) == n and all(a['verdict'] != 'insufficient' for a in vv)
            fail = sum(a['verdict'] != 'met' for a in vv)
            sfail = sum(a['science_only'] != 'met' for a in vv)
            purpose_rows.append(dict(point=pid, purpose=req['id'], met=n-fail,
                 science_only_met=n-sfail, **v.bounds(fail, n),
                 science_failure_upper95=v.bounds(sfail, n)['failure_upper95'],
                 meets_prespecified_5pct_precision=fail == 0 and v.bounds(fail, n)['failure_upper95'] <= .05))
            x[req['id']+'_met'] = n-fail
        for field in ('MHW_changes', 'MHW_context_changes', 'DHW_changes', 'DHW7_changes', 'DHW_ge4_changes', 'DHW_ge8_changes'):
            x[field+'_min'] = min(r[field] for r in rr); x[field+'_max'] = max(r[field] for r in rr)
        summary.append(x)
    for name, data in [('metrics', metrics), ('verdicts', verdicts), ('detection', detection),
                       ('configuration_summary', summary), ('purpose_summary', purpose_rows)]:
        v.write_csv(folder/(name+'.csv'), data)
    joint = sum(any(r['DHW_JOINT'] != 'met' for r in metrics if r['repeat'] == i) for i in range(cfg['repeats']))
    v.dump(folder/'joint_science.json', dict(**v.bounds(joint, cfg['repeats']),
         scope='Any gated DHW_JOINT failure across the six configurations in one paired embedding-key group; 59 groups'))
    counts = Counter(r['verdict'] for r in verdicts)
    v.dump(folder/'counts.json', dict(embeddings=len(metrics), verdicts=len(verdicts), detection_checks=len(detection),
         fixed_wrong_checks=len(nulls), verdict_counts=dict(counts)))
    case_index = cases(out, metrics)
    # Statistical interpretation contract: every category assessed, no p-value/equivalence claim.
    fallacies = {
        'Simpson': 'Configuration and access groups separate; no global method ranking.',
        'ecological': 'Fixed research boxes and threshold decisions; no reef/ecological usability claim.',
        'Berkson_selection': 'Six candidates were selected on historical preservation; scope restricted to these candidates.',
        'collider': 'No regression adjustment or conditioning on 2022 success; all trials retained.',
        'base_rate': 'No posterior ownership probability; null and correct-key distributions conditional on specified host/key sampling.',
        'regression_to_mean': 'New period cannot be treated as causal improvement over selected historical results.',
        'survivorship': 'All 354 planned trials and 59 null families per configuration included, including failures.',
        'look_elsewhere': 'All eight registered purposes reported; pointwise intervals distinguished from prespecified unions.',
        'forking_paths': 'Protocol/source/key hashes frozen before scoring; no result-driven thresholds or extra trials.',
        'correlation_causation': 'Paired Original/candidate computes algorithm-induced output changes, not ecological consequences.',
        'reverse_causality': 'Frozen climate/reference precedes embedding; no scientific feedback into methods.'}
    v.dump(folder/'statistical_review.json', dict(coverage='11/11', assessments=fallacies,
         assumptions='Independent pseudorandom key draws across repeat indices conditional on root/host; paired configurations are dependent; days/cells not independent trials.',
         precision='Reported lower/upper are separate one-sided 95% bounds; together form a 90% central interval, not 95% two-sided.',
         reuse='2022/2023 had historical weekly RP2 contact; new daily evaluation, not untouched holdout.'))
    report = ['# RP1 2022年日尺度用途验证 v4', '',
      '## Material Passport', '',
      f'- 类型：代码实验及用途评价；生成时间：{v.utc()}。',
      '- 范围：执行v3计划P1；6个已登记presence配置×59新密钥＝354次。P2消息方法与P3周重建尚未执行。',
      '- 基线身份：既有AK和TabularMark实现／适配，不要求逐式复现原论文；结论只属于实际本地实现。',
      '- 验证身份：新日尺度用途评价。旧周RP2使用过2022—2023部分数据，不能称完全独立未接触测试集。',
      '- 本报告的“保持／满足”是登记的科学输出要求和观测输入／检测检查，不是业务可用认证。', '',
      '## 主要结果', '',
      '| 配置 | 需Original | 检出 | 输入约束 | DHW≥4用途通过 | DHW≥8用途通过 | DHW联合通过 | MHW成员用途通过 | 事件结构用途通过 |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        report.append(f'| {r["point"]} | {"是" if r["original_required"] else "否"} | {r["detected"]}/59 | {r["input_met"]}/59 | {r["DHW_GE4_met"]}/59 | {r["DHW_GE8_met"]}/59 | {r["DHW_JOINT_met"]}/59 | {r["MHW_MEMBERS_met"]}/59 | {r["MHW_STRUCTURE_met"]}/59 |')
    report += ['', '以上用途通过数包含输入与正确密钥分离门槛；单独科学保持数见[purpose_summary.csv](purpose_summary.csv)。所有配置均只检测水印存在性，信息量／编码量为0，不表示恢复了任何消息；AK无需Original，TabularMark需要坐标对齐的Original。两者都使用密钥、公开格点／时间和参数，无逐宿主嵌入辅助文件。', '',
      '| 配置 | DHW联合失败次数 | 失败率单侧95%上界 | 原文正确密钥误接受 | 配对错误密钥族误接受 | 固定r000错误密钥族误接受 |',
      '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        b = v.bounds(59-r['DHW_JOINT_met'], 59)
        report.append(f'| {r["point"]} | {b["failures"]}/59 | {b["failure_upper95"]:.2%} | {r["correct_key_Original_accepts"]}/59 | {r["paired_wrong_false_families"]}/59 | {r["fixed_wrong_false_families"]}/59 |')
    jnull = v.read(out/'nulls/joint.json')
    report += ['', f'预先登记的六配置DHW联合失败族：{joint}/59，固定2022宿主单侧95%上界{v.bounds(joint,59)["failure_upper95"]:.2%}。六配置固定r000／Original错误密钥联合误接受族：{jnull["failures"]}/59，上界{jnull["failure_upper95"]:.2%}。',
      '', '零失败的0/59上界约4.95%，不等于零风险；5%是统计精度目标，不是允许5%的科学判断改变。每个重复单位是一个新密钥在固定年度上的嵌入，不是一个独立年份。逐用途／配置区间是逐项区间，不能解释成多项同时保证；上述预定义联合事件另行计数。lower95与upper95为分别计算的单侧界，不能合称双侧95%区间。', '',
      '## 覆盖与比较条件', '',
      '- 仅2022全年嵌入；2021、2023为未修改上下文，气候参考沿用旧Original且未重拟合。日期、932格点、原生int16、scale和1095份源哈希均核对；未缺测／插值／裁剪修复。',
      '- DHW仅评价两热带研究框共422格点；2022大堡礁邻近框有15493个DHW≥4格点日、400个≥8格点日，加勒比海两者均为0。因此加勒比海主要检验不制造阈值阳性，不能证明保留其真实阳性。',
      '- 四框MHW有成员与非成员样本；2021—2023上下文内与2022相交的Original事件没有边界截断。候选截断排除数逐成品记录，不能默认为全事件。',
      '- 误差约束使用整数ticks严格比较 abs(delta)<err；err是产品分析误差标准差，不是领域可接受阈值。',
      '- 与v1全部2013—2021均加水印、v2仅2021加水印的上下文和评分期不同，不直接合并样本或计算“提升”。',
      '- 全部检测从保存并回读的成品运行，阈值固定z≥4；未因2022结果校准、换密钥、删失败或追加重复。', '',
      '## 文件与复算', '',
      '- [逐成品指标](metrics.csv)、[逐用途判定及失败原因](verdicts.csv)、[完整配置汇总](configuration_summary.csv)、[全部用途与不确定性](purpose_summary.csv)、[检测明细](detection.csv)。',
      '- [案例索引](case_index.csv)：每配置保留首个DHW联合通过例；每类科学变化保留首个失败重复和最早变化位置，附单日扰动撤回诊断与原始／水印序列。属于回顾性机制解释，不是额外独立试验；检测失败也单独保留。',
      '- [冻结协议](../protocol.json)、[使用史审计](../prior_use_audit.json)、[原始样本覆盖](../reference/support.csv)、[固定宿主负例](../nulls/fixed_host_nulls.csv)。',
      '- repetitions/<配置>/r000…r058/保存host.nc、metadata、metrics、detection、events与全部变化决策位置。原始完整事件可复算，JSON仅保留变化的一对一属性及失去／新增事件以减少重复。',
      '- 脚本：scripts/rp1/run_presence_validation_v4.py；依次运行initialize、data、reference、repetitions、nulls，必须使用新的results输出目录。汇总：scripts/rp1/summarize_presence_validation_v4.py --output <目录> --stage summarize；核验：同脚本--stage verify。',
      '- [统计解释检查](statistical_review.json)：11项已检查；依赖、不确定性、选择过程和接触史明示。', '',
      '## 当前结论边界', '',
      '这里可以判断某个保存成品是否保持已登记的结果，并估计固定宿主上新密钥引起失败的频率。实际MHW／DHW用途允许多大改变、监测部门要求何种误接受率，仍无已确认的需求来源。不能从严格要求失败直接推出所有科学用途不可用，也不能把阈值集合保持推广为全部热应激等级、连续强度或生态结果保持。', '',
      '后续按本轮失败类型决定验证范围：消息方法失效边界与周固定重建嵌入变异仍按P2／P3计划推进；若要主张跨年稳定，应预先登记连续年度面板并分年报告。']
    (folder/'report.md').write_text('\n'.join(report)+'\n')
    v.dump(out/'summary_manifest.json', dict(created_utc=v.utc(), script_sha256=v.sha(__file__),
         output_sha256={str(p.relative_to(out)):v.sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}))
    print(json.dumps(dict(counts=counts, summaries=summary), ensure_ascii=False, indent=2))


def verify(out):
    cfg = v.read(out/'protocol.json'); nchecked = check_stages(out, cfg)
    for rel, h in v.read(out/'summary_manifest.json')['output_sha256'].items():
        v.core.require_equal(v.sha(out/rel), h, 'report '+rel)
    v.init_worker(out); s = v.STATE; ev = s['ev']; orig = s['packed'][ev]; dates = s['dates'][ev]
    metric_rows = v.core.rows(out/'report/metrics.csv'); verdicts = v.core.rows(out/'report/verdicts.csv')
    assert len(metric_rows) == 354 and len({(r['point'],r['repeat']) for r in metric_rows}) == 354
    key_records = v.read(out/'keys_before_scoring.json')
    assert key_records['root_key_sha256'] == hashlib.sha256(s['root']).hexdigest()
    for k in key_records['keys']:
        assert k['sha256'] == hashlib.sha256(v.key_for(s['root'], k['domain'], k['index'])).hexdigest()
    replayed = []
    for p in cfg['configurations']:
        for i in range(cfg['repeats']):
            folder = out/'repetitions'/p['id']/f'r{i:03d}'
            r = v.read(folder/'metrics.json'); meta = v.read(folder/'metadata.json')
            saved, q = v.core.read_host(folder/'host.nc', dates, s['coords']['indices'])
            assert q == s['scale'] and v.sha(folder/'host.nc') == meta['host_sha256']
            for k, val in v.constraints(orig, saved, s['err'][ev]).items():
                assert r[k] == val
            changed = np.load(folder/'changed_decisions.npz')
            for name, field in [('MHW','MHW_changes'),('DHW4','DHW_ge4_changes'),('DHW8','DHW_ge8_changes')]:
                assert len(changed[name+'_time']) == r[field]
            for req in cfg['requirements']:
                status, fail, missing = v.use.judge(r, req, r['observed_input_detection_gate'])
                rr = [a for a in verdicts if a['point'] == p['id'] and int(a['repeat']) == i and a['purpose'] == req['id']]
                assert len(rr) == 1 and status == r[req['id']] == rr[0]['verdict']
                assert fail == rr[0]['failure'] and missing == rr[0]['missing']
            if i not in (0, 58) and r['detected']:
                continue
            # Fixed first/last repeats: independent fresh call, same frozen key, not additional trials.
            key = v.key_for(s['root'], 'embed', i); mat = np.ascontiguousarray(orig.T)
            if p['method'] == 'AK':
                start = int((dates[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'))
                generated = v.water.AK().embed(mat, None, key, v.water.akcfg(p, s['coords'], start)).T
            else:
                generated = np.rint(v.water.tm.embed(mat.astype(float)*q, p['p'], p['nw'], key, 'daily/2022', p['k']).T/q).astype(np.int16)
            np.testing.assert_array_equal(saved, generated)
            records = v.read(folder/'detection.json')
            for d in records:
                kk = key if d['stage'] == 'correct_key' else v.key_for(s['root'], 'paired_wrong', i)
                a = saved if d['host'] == 'marked' else orig
                z = v.decode(p, a, kk, dates, s['coords'], q, orig if p['method'] == 'TabularMark' else None)
                for k, val in z.items():
                    assert d[k] == val
            calc = v.evaluate_science(s, saved)
            for k, val in calc.items():
                assert val == r[k], (p['id'], i, k, val, r[k])
            replayed.append(dict(point=p['id'], repeat=i, embedding_exact=True, detector_exact=True, science_exact=True))
            print('Verified first/last replay', p['id'], i, flush=True)
    summary = v.core.rows(out/'report/purpose_summary.csv')
    for r in summary:
        vv = [a for a in verdicts if a['point']==r['point'] and a['purpose']==r['purpose']]
        k = sum(a['verdict']!='met' for a in vv)
        assert k == int(r['failures']) and int(r['met']) == 59-k
        assert float(r['failure_upper95']) == v.bounds(k,59)['failure_upper95']
    checks = dict(status='PASS', checked_stage_output_hashes=nchecked, checked_source_hashes=len(cfg['source_sha256']),
         all_354_host_readbacks=True, all_input_constraints_recomputed=True, verdicts_checked=2832,
         exact_replays=replayed, source_script_sha256=v.sha(__file__), checked_utc=v.utc(),
         validation_scope='All artifacts/constraints/joins; predeclared first and last repeat per config plus all observed detection-failure repeats re-embedded and science/detection replayed. Not all 354 scientific outputs independently reimplemented.')
    target = out/'verification.json'
    if target.exists():
        print('Read-only recheck PASS; existing receipt retained', flush=True)
    else:
        v.dump(target, checks)
        v.dump(out/'status.json', dict(status='COMPLETE', completed_utc=v.utc(), report='report/report.md',
             embeddings=354, verified=True, P2_P3='not executed'))
    print(json.dumps(dict(status='PASS', outputs=nchecked, replays=len(replayed))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--output', required=True)
    ap.add_argument('--stage', choices=['summarize','verify'], required=True)
    args = ap.parse_args(); out = Path(args.output).resolve()
    if not out.is_relative_to(v.ROOT/'results'):
        raise ValueError('Output must be under results')
    (summarize if args.stage == 'summarize' else verify)(out)
