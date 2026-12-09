#!/usr/bin/env python3
"""Independent consistency checks and final manifest after execution log closes."""
import csv
import extend_method_science_v4 as t
import numpy as np


def main():
    m,b,OUT=t.m,t.b,t.OUT
    reg=m.read(t.REG);t.verify_sources(reg)
    records=m.read(OUT/'saved_candidates.json');summary=m.read(OUT/'scientific_summary.json')
    assert len(records)==63 and len(summary['rows'])==63 and len(summary['table'])==9
    assert len({(r['point_id'],tuple(r['host'])) for r in records})==63
    assert sum(r['reused_pilot'] for r in records)==9
    for r in records:
        assert b.sha(m.ROOT/r['file'])==r['sha256']
        assert r['roundtrip_exact']
        if r['reused_pilot']:
            old=m.read(t.pilot.OUT/r['point_id']/'result.json')
            assert r['sha256']==old['sha256']
            assert all(r[q]==old[q] for q in ['positive','original','wrong'])
    changes=list(csv.DictReader((OUT/'changed_labels.csv').open()))
    intervals=list(csv.DictReader((OUT/'event_interval_results.csv').open()))
    assert len(intervals)==9*48
    # The legacy regional field is a disagreement RATE, despite its name.
    # Correct only the reporting count; all raw scores, labels, decisions,
    # frozen methods and candidate files remain unchanged.
    corrections=[]
    for row in summary['table']:
        count=sum(a['point_id']==row['point_id'] and a['kind']=='weekly_nino34_state' for a in changes)
        if row['state_changes']!=count:
            corrections.append(dict(point_id=row['point_id'],previous_reported_rate=row['state_changes'],corrected_label_count=count))
        row['state_changes']=count
    if corrections:
        b.dump(OUT/'reporting_count_correction.json',dict(reason='Legacy field warm_neutral_cold_state_disagreement is a rate, not a count; report integer label count directly',
            corrections=corrections,prior_summary_sha256=b.sha(OUT/'scientific_summary.json'),raw_scientific_results_and_decisions_changed=False))
        b.dump(OUT/'scientific_summary.json',summary)
        t.write_csv(OUT/'parameter_results.csv',summary['table'])
    for row in summary['table']:
        pid=row['point_id'];rr=[r for r in summary['rows'] if r['point_id']==pid]
        assert len(rr)==7 and all(r['seasonal']['complete_season_count']==27 for r in rr)
        flips=sum(int(a['original_label']!=a['candidate_label']) for a in changes if a['point_id']==pid and a['kind']=='warm_event_label')
        assert flips==row['event_label_changes']
        assert sum(a['point_id']==pid and a['kind']=='weekly_nino34_state' for a in changes)==row['state_changes']
        assert row['complete_events']==48
        assert sum(a['exact_interval']=='True' for a in intervals if a['point_id']==pid)==row['exact_event_intervals']
        for r in rr:
            ev=r['event'];o=np.array(ev['original_event_labels'],bool);c=np.array(ev['candidate_event_labels'],bool)
            assert int(np.sum(o!=c))==ev['label_disagreement_count']
            assert len(o)==len(c)==364
    # Recompute a non-pilot regional aggregate directly from saved values, not
    # the cached scientific time series. Check both dense and sparse methods.
    ref=m.read(m.OUT/'Original_reference.json');d=m.old.load_data(1565,1617)
    b.START,b.STOP=1565,1617
    for pid in ['rcv03','wgtd01','shehab04']:
        row=next(r for r in records if r['point_id']==pid and r['host'][0]==1565)
        x=b.read_nc(m.ROOT/row['file'],d)
        for region in m.REGIONS:
            sel,w=m.weights(d,region);expected=w@(x[sel]-d['x'][sel])
            rr=next(r for r in summary['rows'] if r['point_id']==pid and r['region']==region['id'])
            actual=np.array(rr['regional']['candidate_anomaly'])[-52:]-np.array(rr['regional']['original_anomaly'])[-52:]
            assert np.max(abs(expected-actual))<1e-12
    result=dict(status='PASS',unique_candidate_blocks=63,pilot_reused_unchanged=9,
        complete_region_event_comparisons=len(intervals),label_change_records=len(changes),
        directly_recomputed_region_blocks=21,saved_candidate_hashes='PASS',frozen_sources='PASS',
        checker_sha256=b.sha(__file__),scope='consistency and direct numerical spot checks; does not add FPR evidence')
    b.dump(OUT/'independent_verification.json',result)
    t.report()
    report=m.ROOT/'docs/RP1_Method_Science_Results_v4.0.md'
    lines=['','## 检测与科学要求合并后的观察结果','',
        '区域均值、完整季节和 DMI 的连续指标均通过本轮容差；不满足的科学项来自阈值附近的状态或事件标签变化。下表“综合观察”同时要求正常检测和已评价科学用途。其“满足”仍不表示完整 RP1 已通过：新增候选尚未评价下游任务，后续时间段也未另做完整误报验证。','',
        '| 参数 | 正常检测 | 科学要求 | 综合观察 | 全部 RP1 要求 |',
        '|---|---|---|---|---|']
    for row in summary['table']:
        observed='满足' if row['observed_detection_checks']==row['science_status']=='满足' else '不满足'
        lines.append(f'| {row["point_id"]} | {row["observed_detection_checks"]} | {row["science_status"]} | {observed} | {row["status"]} |')
    lines += ['', '**rcv03 的科学指标满足，但末块仅恢复 62/64 个 bit，另外 2 个 bit 投票相同而无法确定，因此正常检测不满足，综合观察也不满足。** 不是因为科学指标通过，就把该参数视为成功。','',
        '状态改变计数为 Shehab03 的 1 个周标签、Shehab04 的 2 个周标签，其他点均为 0；这里只对 Niño3.4 评价 ±0.5°C 状态，没有把该状态阈值应用到其余区域。旧区域字段存储的是比例，最终表已按逐周标签修正为整数计数，修正记录见 `reporting_count_correction.json`；科学评分和判断未变。','',
        '### 具体变化示例','',
        '- RCV01：赤道东南印度洋 2020-04-12，四周平均异常从 0.37391949°C 变为 0.37410306°C，超过阈值 0.37396637°C，非事件变为事件。Original 仅比阈值低 0.00004688°C，不能将这一个微小越界直接等同于已证实严重科学损害。',
        '- RCV02：同一区域 2020-08-02，从 0.48134339°C 变为 0.48201336°C，越过 0.48190046°C；这是新增一个非事件周上的阳性标签，原有 48 个完整区间仍保持不变。',
        '- Shehab03：Niño3.4 在 2020-08-09 从 −0.50152066°C 变为 −0.49952188°C，周状态由冷变中性。',
        '- Shehab04：Niño3.4 在 2016-11-20 从 −0.49610378°C 变为 −0.50878064°C，由中性变冷；2020-08-09 则由冷变中性。',
        '- Shehab04：赤道东南印度洋 2020-02-23，四周平均异常由 0.54179199°C 变为 0.55956392°C，越过 0.54543735°C，非事件变为事件。','',
        '完整 28 条变化记录包含 25 个参数—区域—事件周标签改变和 3 个状态周标签改变；它们不是 28 次独立气候事件。较弱 WGTD 参数仍可能碰到边界标签，而较强参数没有改变标签，说明标签结果不必随全场 RMS 单调变化。','',
        '独立检查通过：63 个候选块、9 个旧候选复用不变、432 个完整事件区间比较、标签明细与汇总一致，以及从最后块文件直接重算的 21 个区域变化。']
    report.write_text(report.read_text()+'\n'.join(lines)+'\n')
    # Runtime logs are mutable progress records, excluded from final artifacts.
    b.dump(OUT/'manifest.json',{str(p.relative_to(OUT)):b.sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['manifest.json','run.log']})
    print(result)


if __name__=='__main__':main()
