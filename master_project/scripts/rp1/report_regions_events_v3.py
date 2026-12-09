#!/usr/bin/env python3
"""Summarize geographical expansion, retaining every original parameter point."""
import csv,json
from pathlib import Path
import numpy as np
import expand_regions_events_v3 as m
OUT=m.OUT;ROOT=m.ROOT

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    summary=m.read(OUT/'scientific_summary.json');support=m.read(OUT/'Original_support.json');rows=summary['rows'];reg=m.read(m.REGISTRY)
    dates=m.read(OUT/'Original_reference.json')['dates'][m.START:m.STOP]
    flat=[];changed=[];intervals=[]
    for r in rows:
        a,s,e=r['regional'],r['seasonal'],r['event'];ec=r['event_intervals']
        flat.append(dict(point_id=r['point_id'],method=r['method'],parameters=json.dumps(r['parameters'],sort_keys=True),region=r['region'],detectable=r['detectable'],
            regional_status=r['statuses']['regional'],seasonal_status=r['statuses']['seasonal'],event_status=r['statuses']['event'],
            regional_mae_C=a['regional_anomaly_mae'],regional_max_abs_C=a['max_abs_error_C'],regional_bias_C=a['regional_anomaly_bias'],regional_correlation=a['regional_anomaly_correlation'],
            seasonal_mae_C=s['seasonal_anomaly_mae'],seasonal_max_abs_C=s['max_abs_season_error_C'],complete_seasons=s['complete_season_count'],
            event_label_changed_weeks=e['label_disagreement_count'],non_event_false_positive_weeks=ec['non_event_false_positive_weeks'],event_false_negative_weeks=ec['event_false_negative_weeks'],
            complete_original_events=ec['complete_original_events'],exactly_preserved_complete_events=ec['exactly_preserved_complete_events'],
            original_positive_weeks=e['original_positive_support'],original_non_event_weeks=e['non_event_weeks_original']))
        for i,(ol,cl) in enumerate(zip(e['original_event_labels'],e['candidate_event_labels'])):
            if ol!=cl:
                changed.append(dict(point_id=r['point_id'],method=r['method'],region=r['region'],date=dates[i],kind='warm_event_label',
                    original_value_C=e['rolling_anomaly_original'][i],candidate_value_C=e['rolling_anomaly_candidate'][i],threshold_C=e['frozen_threshold'][i],
                    original_margin_C=e['rolling_anomaly_original'][i]-e['frozen_threshold'][i],delta_C=e['rolling_anomaly_candidate'][i]-e['rolling_anomaly_original'][i],original_label=ol,candidate_label=cl))
        if r['region']=='nino34':
            state=lambda x:1 if x>.5 else (-1 if x<-.5 else 0)
            for i,(o,c) in enumerate(zip(a['original_anomaly'],a['candidate_anomaly'])):
                if state(o)!=state(c):changed.append(dict(point_id=r['point_id'],method=r['method'],region=r['region'],date=dates[i],kind='weekly_nino34_state',original_value_C=o,candidate_value_C=c,threshold_C=.5 if max(o,c)>0 else -.5,delta_C=c-o,original_label=state(o),candidate_label=state(c)))
        for j,ev in enumerate(ec['events']):
            overlapping=ev['candidate_overlaps'];original=ev['original']
            merged=any(sum(z['original']['start']<q['stop'] and z['original']['stop']>q['start'] for z in ec['events'])>1 for q in overlapping)
            intervals.append(dict(point_id=r['point_id'],method=r['method'],region=r['region'],event_id=j+1,start_date=original['start_date'],end_date=original['end_date'],duration_weeks=original['duration_weeks'],
                exact_interval=ev['exact_interval'],start_shift_weeks=ev['start_shift_weeks'],end_shift_weeks=ev['end_shift_weeks'],candidate_overlap_count=len(overlapping),
                missed=not overlapping,split=len(overlapping)>1,merged_with_another_Original_event=merged))
    write_csv(OUT/'regional_results.csv',flat);write_csv(OUT/'changed_labels.csv',changed);write_csv(OUT/'event_interval_results.csv',intervals)
    pilot=list(csv.DictReader((m.cal.PILOT/'pilot_results_combined.csv').open()));pointrows=[]
    for p in pilot:
        rr=[r for r in flat if r['point_id']==p['point_id']]
        pr=dict(point_id=p['point_id'],method=p['method'],parameters=p['parameters'],original_pilot_detectable=p['exact_claim'])
        if not rr:pr.update(status='证据不足',reason='当前参数未成功检测，未进入本轮科学评价')
        else:
            detectable=all(r['detectable'] for r in rr);failed=[r for r in rr if '不满足' in [r['regional_status'],r['seasonal_status'],r['event_status']]]
            unknown=any('证据不足' in [r['regional_status'],r['seasonal_status'],r['event_status']] for r in rr)
            pr.update(status='证据不足' if not detectable or unknown else ('不满足' if failed else '满足'),detectable=detectable,
                regional_pass=sum(r['regional_status']=='满足' for r in rr),seasonal_pass=sum(r['seasonal_status']=='满足' for r in rr),event_pass=sum(r['event_status']=='满足' for r in rr),
                failing_regions=','.join(r['region'] for r in failed),event_changed_region_weeks=sum(r['event_label_changed_weeks'] for r in rr),
                region_event_intervals_preserved=sum(r['exactly_preserved_complete_events'] for r in rr),region_event_intervals_total=sum(r['complete_original_events'] for r in rr))
        pointrows.append(pr)
    write_csv(OUT/'all_parameter_results.csv',pointrows)
    byregion=[]
    for s in support:
        rr=[r for r in flat if r['region']==s['region'] and r['detectable']]
        byregion.append(dict(s,evaluated_points=len(rr),regional_pass=sum(r['regional_status']=='满足' for r in rr),seasonal_pass=sum(r['seasonal_status']=='满足' for r in rr),event_pass=sum(r['event_status']=='满足' for r in rr),
             max_regional_mae_C=max(r['regional_mae_C'] for r in rr),max_seasonal_mae_C=max(r['seasonal_mae_C'] for r in rr),max_event_changed_weeks=max(r['event_label_changed_weeks'] for r in rr)))
    bymethod=[]
    for method in dict.fromkeys(p['method'] for p in pointrows):
        rr=[r for r in pointrows if r['method']==method]
        bymethod.append(dict(method=method,parameter_points=len(rr),evaluated=sum('detectable' in r for r in rr),
            pass_all_seven_regions=sum(r['status']=='满足' for r in rr),fail_some_region=sum(r['status']=='不满足' for r in rr),insufficient=sum(r['status']=='证据不足' for r in rr)))
    control=m.read(OUT/'extension_negative_controls.json');overview=dict(status='COMPLETE',regions=byregion,methods=bymethod,
        complete_region_event_count=sum(s['complete_events'] for s in support),complete_region_events_at_least4weeks=sum(s['complete_events_at_least4weeks'] for s in support),
        all_region_pass_points=[r['point_id'] for r in pointrows if r['status']=='满足'],failure_points=[r['point_id'] for r in pointrows if r['status']=='不满足'],
        insufficient_points=[r['point_id'] for r in pointrows if r['status']=='证据不足'],new_detection_control_false_accepts=control['false_accepts'],RP2=False)
    m.b.dump(OUT/'result_overview.json',overview)
    lines=['# RP1 多区域与完整事件评价结果 v3.0','',
      f'已完成 7 个区域、连续 364 周、每区域 27 个完整季节的补充评价。Original 含 48 个完整的区域—暖异常片段，其中 24 个持续至少 4 周。52 个可检测参数点中，**{len(overview["all_region_pass_points"])} 个满足全部七区域主要求，{len(overview["failure_points"])} 个至少一项不满足**。另 12 个原参数点未成功检测，保留为证据不足。旧实验保留，RP2 未推进。','',
      '“满足”只指本轮区域、时间、用途与研究容差。0.05℃不是官方科学水印安全上限；片段可在多个区域同期出现，不能把 48 个区域片段当作 48 次独立气候事件。','',
      '## 扩展了什么','',
      '保留 Niño3.4，增加 Niño1+2、Niño4、印度洋西部与东南部、热带北与南大西洋。每个区域保留全部事件与非事件周，没有按哪个方法易失败选择样本。Niño3.4 仍只有一个暖事件；新增事件主要来自其他区域。','',
      '| 区域 | 暖周／非事件周 | 完整片段（≥4周） | 区域满足 | 季节满足 | 事件满足 | 最多事件标签改变周数 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for r in byregion:lines.append(f'| {r["name"]} | {r["positive_weeks"]}／{r["non_event_weeks"]} | {r["complete_events"]}（{r["complete_events_at_least4weeks"]}） | {r["regional_pass"]}/52 | {r["seasonal_pass"]}/52 | {r["event_pass"]}/52 | {r["max_event_changed_weeks"]} |')
    lines+=['','区域判断使用 MAE、偏差和相关系数；只有原 Niño3.4 周指标继续要求 ±0.5℃ 状态不改变。其他区域的暖事件使用各自 Original 的季节阈值，没有套用 Niño3.4 界限。','',
      '## 各方法参数点的结果','',
      '| 方法 | 原参数点 | 本轮评价 | 全部七区域满足 | 至少一项不满足 | 证据不足 |','|---|---:|---:|---:|---:|---:|']
    for r in bymethod:
        label='ST-Mark＋完整标识验证' if r['method']=='ST-Mark' else r['method']
        lines.append('| '+label+' | '+' | '.join(str(r[k]) for k in ['parameter_points','evaluated','pass_all_seven_regions','fail_some_region','insufficient'])+' |')
    failures=[r for r in pointrows if r['status']=='不满足']
    if failures:
        lines+=['','不满足的参数点：','']
        for r in failures:lines.append(f'- `{r["point_id"]}` {r["method"]}，参数 `{r["parameters"]}`；涉及 `{r["failing_regions"]}`，共改变 {r["event_changed_region_weeks"]} 个区域—周的暖事件标签，完整片段起止保持 {r["region_event_intervals_preserved"]}/{r["region_event_intervals_total"]}。')
    if overview['all_region_pass_points']:lines+=['','本轮仍有现有方法在部分参数下满足全部新增科学要求，因而**不能支持“没有一种方法同时满足要求”**。个别参数点失败不能推广成整个方法失败。']
    else:lines+=['','本轮全部可检测参数点至少一项不满足；结论限于已扫描参数、区域、用途与本研究容差，不能推广到方法所有可能参数。']
    flips=[r for r in changed if r['kind']=='warm_event_label']
    lines+=['','## 改变发生在哪里','']
    if flips:
        margins=[abs(r['original_margin_C']) for r in flips]
        lines += [f'暖事件标签改变共 {len(flips)} 个“参数点—区域—周”记录，部分对应相同日期或重叠事件，不是独立错误样本。Original 距离阈值最小 {min(margins):.8g}℃、最大 {max(margins):.8g}℃；完整逐条变化见 `changed_labels.csv`。',
            '', 'Original 没有恰好等于事件阈值的样本。标签变化表示违反了预先固定的“完全一致”要求；若变化发生在阈值附近，不能仅凭标签翻转就断言产生了较大的气候或预测影响。', '',
            '| 参数点／区域 | 日期 | Original 滑动异常 | 水印后 | 固定阈值 | 标签 |','|---|---|---:|---:|---:|---|']
        for r in flips[:12]:lines.append(f'| {r["point_id"]} / {r["region"]} | {r["date"]} | {r["original_value_C"]:.7f} | {r["candidate_value_C"]:.7f} | {r["threshold_C"]:.7f} | {r["original_label"]}→{r["candidate_label"]} |')
    else:lines+=['没有发现暖事件标签变化。区域周状态变化仍单独保留，不能与暖事件定义混淆。']
    lines+=['','`event_interval_results.csv` 列出全部 52×48 个 Original 完整片段比较，含起止偏移、分裂、合并和漏判。所有非事件周均参与误判统计。首次 3 周滑动窗口沿用之前的 Original 上下文；去掉这 3 周的结果已逐点报告。','',
      '## 检测与补充指数','',
      f'新增 196 份短窗口候选与 3 份 SRP 长窗口候选。使用上轮固定判据，新增负例检查共 {control["judgments"]} 次，误接受 {control["false_accepts"]} 次。这是固定 Original／错误密钥或参考点检查，不是对新年份重新完成 60 组误报率估计。',
      '',f'印度洋“西减东”的异常差另行评价，连续指标满足 {sum(d["continuous_status"]=="满足" for d in summary["DMI"])}/52，最大 MAE {max(d["mae_C"] for d in summary["DMI"]):.8g}℃。它属于补充指标，不把符号改变直接当作官方 IOD 事件改变，也未添加到七区域主结论。','',
      '## 解释范围','',
      '- 只有一个嵌入密钥，参数未改变；没有通过多密钥提高失败机会。',
      '- 沿用回顾性 1991–2020 Original 气候基准，包含评价年份；周异常实现不等于 NOAA 官方指数。',
      '- SRP 检测用 676 周，其余方法为 52 周；SRP 科学结果统一来自最后一份长序列的末尾 364 周。检测长度不同，不能直接排名检测性能。',
      '- HGW 重复消息的容量点可能产生相同候选，不能当作独立扰动样本。',
      '- 本轮没有新增 LSTM 评价；尤其新 SRP 数据版本不能与旧版本的 LSTM 结果拼成全任务结论。',
      '- 本轮新增区域与事件评价使用已知可检测参数，是 RP1 的扩展实验；不是未经查看数据的独立总体确认。','',
      '## 来源和文件','',
      '- [区域定义、用途、样本和标准](RP1_Regions_and_Events_Expansion_v3.0.md)',
      '- [全部参数点去向](../results/rp1_regions_events_v3/all_parameter_results.csv)',
      '- [逐区域结果](../results/rp1_regions_events_v3/regional_results.csv)',
      '- [完整事件起止比较](../results/rp1_regions_events_v3/event_interval_results.csv)',
      '- [标签变化明细](../results/rp1_regions_events_v3/changed_labels.csv)',
      '- [Original 事件目录](../results/rp1_regions_events_v3/Original_event_catalog.json)','',
      '- [Original 七区域事件时间图](../results/rp1_regions_events_v3/Original_regional_events.pdf)',
      '- [参数点×区域结果图](../results/rp1_regions_events_v3/parameter_region_results.pdf)','',
      'Material Passport: RP1_REGIONS_EVENTS_V3; type: code experiment; status: completed; statistical scope: descriptive retrospective comparison, overlapping regions and events.','']
    sustained=[r for r in intervals if r['duration_weeks']>=4]
    long_affected={r['point_id'] for r in sustained if not r['exact_interval']}
    insert=lines.index('## 检测与补充指数')
    lines[insert:insert]=[f'持续至少 4 周的片段另看：共 {len(sustained)} 个“参数点—区域—完整片段”比较，{sum(r["exact_interval"] for r in sustained)} 个起止完全保持，{len(sustained)-sum(r["exact_interval"] for r in sustained)} 个改变，涉及 {len(long_affected)} 个参数点。这是补充描述，不替换包括短片段在内的主判断。','']
    (ROOT/'docs/RP1_Regions_and_Events_Results_v3.0.md').write_text('\n'.join(lines))
    print(json.dumps(overview,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
