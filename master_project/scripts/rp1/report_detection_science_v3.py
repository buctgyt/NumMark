#!/usr/bin/env python3
"""Report every original parameter point, including excluded and failed points."""
from pathlib import Path
import csv,json,math
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_detection_science_v3';PILOT=ROOT/'results/rp1_strength_study_v3'

def main():
    detection=json.loads((OUT/'detection_summary.json').read_text());science=json.loads((OUT/'scientific_summary.json').read_text())
    det={r['point_id']:r for r in detection['points']};sci={r['point_id']:r for r in science['points']}
    dates=json.loads((OUT/'scientific_reference.json').read_text())['dates'][1253:1409]
    state=lambda x:'暖' if x>.5 else ('冷' if x<-.5 else '中性')
    changed=[dict(point_id=p['point_id'],date=dates[i],original_anomaly_C=a,candidate_anomaly_C=c,delta_C=c-a,original_state=state(a),candidate_state=state(c))
             for p in science['points'] for i,(a,c) in enumerate(zip(p['T2']['original_anomaly'],p['T2']['candidate_anomaly'])) if state(a)!=state(c)]
    (OUT/'regional_state_changes.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2)+'\n')
    pilot=list(csv.DictReader((PILOT/'pilot_results_combined.csv').open()));rows=[]
    for p in pilot:
        d=det.get(p['point_id']);s=sci.get(p['point_id']);r=dict(point_id=p['point_id'],method=p['method'],parameters=p['parameters'],pilot_exact_claim=p['exact_claim'])
        if d:
            r['negative_validation_eligible']=d['eligible']
            for c in d['controls']:
                r[c['null']+'_false_accepts']=c['accepted'];r[c['null']+'_n']=c['n'];r[c['null']+'_upper95']=c['upper95']
        if s:
            r.update(extension_detectable=s['extension_detectable'],science_eligible=s['scientific_evidence_eligible'],
                regional_status=s['statuses']['regional'],seasonal_status=s['statuses']['complete_seasons'],event_status=s['statuses']['event'],
                regional_mae_C=s['T2']['regional_anomaly_mae'],regional_bias_C=s['T2']['regional_anomaly_bias'],regional_correlation=s['T2']['regional_anomaly_correlation'],
                region_state_changed_weeks=round(s['T2']['warm_neutral_cold_state_disagreement']*156),seasonal_mae_C=s['T4']['seasonal_anomaly_mae'],
                complete_seasons=s['T4']['complete_season_count'],event_changed_weeks=s['T3']['label_disagreement_count'],
                event_intensity_mae_C=s['T3']['episode_intensity_mae_on_original_event_weeks'],
                observed_original_event_weeks=sum(s['T3']['episode_durations_original']),observed_candidate_event_weeks=sum(s['T3']['episode_durations_candidate']))
        if not d:r['joint_status']='当前参数未成功检测，未进入科学评价'
        elif not d['eligible']:r['joint_status']='误报证据不足，未进入科学评价'
        elif not s['scientific_evidence_eligible']:r['joint_status']='补充时间段检测未成功，不能算作可用水印的科学满足证据'
        else:r['joint_status']='当前用途满足' if all(v=='满足' for v in s['statuses'].values()) else '当前用途存在不满足'
        rows.append(r)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'all_parameter_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    v=detection['trial_any_false_accept'];fmt=lambda x:f'{float(x):.6g}'
    lines=['# RP1 检测误报与科学用途评价结果 v3.0','',
      '已完成检测规则校准、分开的负例验证，并对通过验证的参数点补充区域、完整季节和周尺度暖异常事件评价。未推进 RP2；旧实验和参数扫描保持不变。','',
      f'**验证组 {v["n"]} 组中，{v["k"]} 组发生至少一次误接受；单侧 95% 上限为 {v["upper95"]:.4%}。** 一组同时包含 52 个参数点、Original 和错误密钥/参考两类负例。这个总体结果没有将参数点或 bit 当作独立样本扩大数量。', '',
      '该上限只适用于已登记的固定候选及随机密钥、参考点、Original 窗口抽样分布；不代表未来任意数据、消息或嵌入密钥的误报率。', '',
      f'AK 的显著性阈值固定为 **{detection["thresholds"]["AK_alpha"]}**；ST-Mark 新判断要求 **216 bit 完整匹配**。其他有消息的方法要求正确标识及其原生 CRC（如有）。校准为 20 组，验证为另 60 组。阈值在验证开始前保存。', '',
      '## 科学样本与标准','',
      '科学评价使用 2014–2016 年连续 156 周，含 53 个暖事件周、103 个非事件周、11 个完整季节。Original 中这 53 个暖周构成一个完整事件，有事件开始前和结束后的非事件对照。',
      '', '使用既有 Niño3.4 区域周异常、完整季节和周尺度暖异常定义；连续指标沿用 0.05℃ 等已登记用途容差，状态和事件标签要求不改变。不再将旧空间扰动预算用作纳入条件。',
      '', '前次 LSTM-SDEIM 比较仍只覆盖 2014 年的 52 周，本轮没有重训模型，也没有把后两年的科学评价冒充为已完成的 LSTM 比较。',
      '', '## 按方法汇总','',
      '| 方法 | 原参数点 | 进入误报验证 | 验证后入选 | 新窗口仍可检测 | 区域满足 | 季节满足 | 事件满足 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    method_rows={}
    for m in dict.fromkeys(r['method'] for r in rows):
        rr=[r for r in rows if r['method']==m];valid=[r for r in rr if r.get('science_eligible')]
        counts=dict(points=len(rr),validated=sum(r['point_id'] in det for r in rr),selected=sum(bool(r.get('negative_validation_eligible')) for r in rr),science_eligible=len(valid),
                    regional=sum(r['regional_status']=='满足' for r in valid),seasonal=sum(r['seasonal_status']=='满足' for r in valid),event=sum(r['event_status']=='满足' for r in valid))
        method_rows[m]=counts
        label='ST-Mark＋完整标识验证' if m=='ST-Mark' else m
        lines.append('| '+label+' | '+' | '.join(str(counts[k]) for k in ['points','validated','selected','science_eligible','regional','seasonal','event'])+' |')
    lines+=['', '“满足”只针对本轮固定用途、容差和样本。SRP-WM 使用 676 周检测宿主，其他方法为 52 周；科学评价窗口相同，检测性能仍不能直接排名。HGW 64/128/256-bit 使用重复消息、产生相同数据，不是三个独立扰动样本。',
             '', 'SRP-WM 的科学指标来自最后一份 676 周水印数据中的连续 156 周；其他方法连接三份分别通过检测的 52 周文件。没有拼接重叠 SRP 宿主的不同版本。旧 SRP 的 LSTM 结果对应旧版本，本轮没有为新版本重跑 LSTM。首周之前的滑动窗口上下文沿用 Original。','',
             '## 检测与科学用途分别判断','']
    failures=[r for r in rows if r.get('science_eligible') and any(r[k]=='不满足' for k in ['regional_status','seasonal_status','event_status'])]
    if failures:
        lines+=['以下点在检测要求下可用，但至少一个固定科学用途不满足：','']
        for r in failures:lines.append(f'- `{r["point_id"]}` {r["method"]}，参数 `{r["parameters"]}`：区域 {r["regional_status"]}，季节 {r["seasonal_status"]}，事件 {r["event_status"]}；区域状态改变 {r["region_state_changed_weeks"]} 周，事件标签改变 {r["event_changed_weeks"]} 周。')
        for c in changed:
            lines.append(f'\n具体变化：`{c["point_id"]}` 在 {c["date"]} 的区域周异常由 {c["original_anomaly_C"]:.8f}℃ 变为 {c["candidate_anomaly_C"]:.8f}℃，跨过预先固定的 0.5℃ 界限，状态由“{c["original_state"]}”变为“{c["candidate_state"]}”。这不是暖事件标签改变，两者的计算规则不同。')
    else:lines+=['本轮没有发现检测可用的参数点违反这三项已固定的科学用途要求。应保留这一正向结果，不能据此声称“现有水印都不适合科学数据”。']
    good=[r for r in rows if r.get('science_eligible')]
    if good:lines+=['',f'可用候选的最大区域 MAE 为 **{fmt(max(r["regional_mae_C"] for r in good))}℃**，最大季节 MAE 为 **{fmt(max(r["seasonal_mae_C"] for r in good))}℃**；事件标签改变最多 **{max(r["event_changed_weeks"] for r in good)} 周**。']
    lines+=['',f'共有 **{len(good)-len(failures)}/{len(good)}** 个候选满足本轮三类科学要求。当前结果不能支持“没有一种方法同时满足要求”，也不能从一个参数点失败推断该方法在所有参数下都失败。']
    controls=json.loads((OUT/'extension_negative_controls.json').read_text())
    lines+=['',f'新增两年另做了 {controls["judgments"]} 次 Original／错误密钥或参考点检查，误接受 {controls["false_accepts"]} 次。这只是固定负例检查，没有为新增数据重新估计 60 组误报上限。']
    # Descriptive acceptance counts for native ST NC; do not label 480 as iid n.
    draws=[json.loads(p.read_text()) for p in sorted((OUT/'draws/validation').glob('*.json'))]
    native={label:sum(d['points'][p['point_id']][label].get('native_NC_accept') is True for d in draws for p in det.values() if p['method']=='ST-Mark') for label in ['clean','wrong']}
    lines+=['','## ST-Mark 原规则仍需区别标注','',
      f'在验证组的 480 次 ST-Mark Original 判断中，原 `NC≥0.75` 接受了 {native["clean"]} 次；480 次错误参考判断接受了 {native["wrong"]} 次。这些是共享试验组内的描述性计数，不按 480 个独立试验计算区间。原规则与新增完整标识验证分别报告，未改写原实验。',
      '', '## 限制与下一步','',
      '- 本轮只有一个嵌入密钥、一个 Niño3.4 区域和一个完整暖事件；不能推广为所有科学用途都无影响。',
      '- 1991–2020 Original 气候基准是回顾性参照，含评价年份；没有用水印数据拟合阈值。',
      '- 若继续完善 RP1，应扩大区域、事件样本和嵌入密钥，评价同等检测目标下的用途差异；不根据结果临时挑选失败标准。RP2 仍暂停。',
      '', '## 文件','',
      '- [64 个原参数点的去向与结果](../results/rp1_detection_science_v3/all_parameter_results.csv)',
      '- [检测结果](../results/rp1_detection_science_v3/detection_summary.json)',
      '- [科学结果](../results/rp1_detection_science_v3/scientific_summary.json)',
      '- [方案、统计单位与来源](RP1_Detection_and_Scientific_Evaluation_v3.0.md)',
      '- [数据窗口补充说明](../results/rp1_detection_science_v3/science_window_amendment.json)',
      '- [连续水印序列说明](../results/rp1_detection_science_v3/scientific_series_rule.json)',
      '', 'Material Passport: RP1_DETECTION_SCIENCE_V3; type: code experiment; status: completed; independent negative-draw validation, not independent multi-year population confirmation.','']
    (ROOT/'docs/RP1_Detection_and_Scientific_Results_v3.0.md').write_text('\n'.join(lines))
    summary=dict(methods=method_rows,trial_any_false_accept=v,science_eligible=len(good),scientific_failure_points=[r['point_id'] for r in failures],rp2_started=False)
    (OUT/'result_overview.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
