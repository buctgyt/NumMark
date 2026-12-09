#!/usr/bin/env python3
"""Present additive baseline results without rewriting older experiments."""
import csv
import json
from pathlib import Path
import run_tabularmark_v3 as t
m=t.m;b=t.b;OUT=t.OUT.parent


def main():
    verify=m.read(t.OUT/'verification.json');assert verify['status']=='PASS'
    data=m.read(t.OUT/'scientific_summary.json');table=data['table'];reg=m.read(t.REG)
    old=m.read(m.ROOT/'configs/rp1/rp1_baseline_parameter_registry_v3.json')
    statuses={
        'AK':'已有参数扫描与七区域结果','ST-Mark':'已有参数扫描与七区域结果；完整标识验证单列',
        'HGW-OISST-adapted':'已有参数扫描与七区域结果；容量重复点不独立',
        'SRP-WM':'3个可检测点已有七区域结果，5点未检测成功',
        'SS':'7个扫描点未检测成功；不判断科学失败',
        'QIM':'已有参数扫描与七区域结果','TemporalDWT-QIM':'已有参数扫描与七区域结果',
        'TabularMark':'新增11点完成保存、检测及七区域评价；未运行LSTM',
        'SCPW':'待取得完整方程或作者实现；不得以packed-bit置换原型代替',
        'RCV':'本轮已取得并核实全文；待明确参考数值列与OISST时间分组',
        'WGTD':'未加水印OISST误接受问题未解决；待检测定义与离散数据适配',
        'Shehab':'正确消息恢复与误报校准未完成',
        'Farfoura-PEE':'负数/零、小数表示、溢出与可逆性适配未完成',
        'GAHSW':'单SST极值分支、直方图单位及同步待适配',
        'PKF':'原式需要至少两个数值维度；当前单SST设定不适用'}
    coverage=[dict(method_id=p['method_id'],identity=p['identity'],status=statuses[p['method_id']],
                   scientific_failure_inferred_from_missing_implementation=False) for p in old['methods']]
    b.dump(m.ROOT/'configs/rp1/rp1_baseline_expansion_execution_v3.json',dict(updated_at_utc=m.stamp(),
        source_plan='docs/RP1_Baselines_and_Parameter_Ranges_v3.0.md',registered_methods=15,implemented_methods=8,
        scanned_parameter_points=75,methods=coverage,tabularmark_registry=str(t.REG.relative_to(m.ROOT)),
        RCV_source_update='docs/RP1_RCV_Source_and_Applicability_v3.1.md',RP2=False))
    combined=[]
    for r in csv.DictReader((m.OUT/'all_parameter_results.csv').open()):
        combined.append(dict(point_id=r['point_id'],method=r['method'],parameters=r['parameters'],
          scientific_status=r['status'],scope='7 regions / 364 weeks / 27 seasons / Original event set',
          event_label_changes=r.get('event_changed_region_weeks',''),LSTM_same_candidate_version='not asserted',
          source='results/rp1_regions_events_v3/all_parameter_results.csv'))
    for r in table:
        combined.append(dict(point_id=r['point_id'],method='TabularMark-OISST-aligned',
          parameters=json.dumps({k:r[k] for k in ['p_C','n_w','k']}),
          scientific_status=r['scientific_status'] if r['detection_status']=='满足' else '证据不足',
          scope='7 regions / 364 weeks / 27 seasons / Original event set',event_label_changes=r['event_label_changes'],
          LSTM_same_candidate_version='not run',source='results/rp1_baseline_expansion_v3/tabularmark/parameter_results.csv'))
    with (OUT/'all_parameter_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(combined[0]));w.writeheader();w.writerows(combined)
    lines=['# RP1 baseline 扩展进展与 TabularMark 结果 v3.1','',
      '按 v3.0 方案新增 TabularMark 的 OISST 适配，保留旧64点与低扰动实验。现在完成扫描的实现由7组增加到8组、参数点由64个增加到75个。15种方法的完整清单仍保留；没有把未实现的方法算成科学评价失败。RP2 未推进。','',
      '## 新增方法与参数','',
      f'依据 [TabularMark 论文](https://haochengxia.com/publication/ccs24-TabularMark.pdf) 的数值嵌入/检测算法和 [作者代码](https://github.com/yihzheng258/TabularMark/tree/{reg["author_commit"]})；版本为 `{reg["author_commit"]}`。作者合成数据脚本在逐单元循环内复制 Original，本实现改为循环前复制，以使修改累计；三项测试包含与修正后的作者逐步采样一致性。随机分区与采样沿用 RandomState。','',
      'p={0.0001,0.0003,0.001,0.003,0.01,0.03,0.1}℃，固定 n_w=300；另在 p=0.01℃ 下比较 n_w={100,200,400,500}。共11个不同参数点，k=500。每个检测对象为52周×44219个海洋格点，共2299388个温度值，修改比例约0.00435%–0.02175%；不是每格点修改100–500次，也不是全364周只修改这么多次。','',
      '**检测需要 Original，输出水印是否存在；没有240-bit消息或BER。** 使用固定时间、纬度、经度对齐，未复现多属性MSB匹配及其攻击鲁棒性。按7个连续52周块生成，所有科学评价与旧实验采用相同的364周、七区域、27个完整季节及48个完整事件片段。','',
      '## 正常保存、检测与误报','',
      f'- 保存为无有损量化的 float64 NetCDF；{verify["positive_count"]}/{verify["candidate_count"]} 份候选读回后可检测，数值与写入前完全一致。',
      f'- 每个参数点的每个时间块恰好修改登记的 n_w 个值；154次固定Original/错误密钥负例检查中误接受{verify["fixed_negative_false_accepts"]}次。',
      f'- 先固定起始阈值z≥4，再用20组负例校准，最终阈值为{m.read(t.OUT/"threshold.json")["z"]:g}。另外60组负例中，任一参数点/任一负例误接受即算该组失败，结果{verify["validation_family_false_accepts"]}/60；条件误报率单侧95%上界{verify["conditional_family_fpr_upper95"]:.6f}。',
      f'- 同样60组若采用论文常用z≥1.96，出现至少一次误接受的组数为{verify["native_validation_family_false_accepts"]}/60；原始结果全部保留。',
      '- 60组结果只适用于固定首个52周候选及抽样负例密钥；后6块是固定负例检查，不等于所有年份、所有嵌入密钥的误报保证。没有鲁棒性实验。','',
      '## 科学评价结果','',
      '| 参数点 | p（℃） | n_w | 场RMS范围（℃） | 最大区域MAE（℃） | 事件标签改变 | 完整事件区间保持 | 七区域科学要求 |',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in table:
        lines.append(f'| {r["point_id"]} | {r["p_C"]:g} | {r["n_w"]} | {r["field_rms_min_C"]:.3g}–{r["field_rms_max_C"]:.3g} | {r["regional_mae_max_C"]:.3g} | {r["event_label_changes"]} | {r["exact_intervals"]}/48 | {r["scientific_status"]} |')
    lines += ['', '场RMS是所有海洋数据值的未加权修改RMS；区域MAE使用面积权重。这两个量的含义不同。候选保存、检测、区域和季节计算均基于读回后的同一文件。', '',
      f'新增11点中，{sum(r["scientific_status"]=="满足" for r in table)}点满足本轮七区域要求；Niño3.4周状态变化合计{sum(r["state_changes"] for r in table):g}。**LSTM-SDEIM 尚未为这些新增文件运行，不能称满足RP1全部任务。**', '',
      f'合并75点：七区域要求满足{sum(r["scientific_status"]=="满足" for r in combined)}点、不满足{sum(r["scientific_status"]=="不满足" for r in combined)}点、证据不足{sum(r["scientific_status"]=="证据不足" for r in combined)}点。这是区域科学评价汇总，不是全部下游任务的最终判断。', '',
      'TabularMark只修改很少量数据，区域平均误差小是需要如实报告的结果；不能为了使它失败而事后扩大修改数量或改变事件阈值。以后若研究容量/密度影响，应另行提前规定扫描范围，并保持检测信息条件可比较。','',
      '## 全部15种方法的当前进度','', '| 方法 | 当前情况 |','|---|---|']
    lines += [f'| {p["method_id"]} | {p["status"]} |' for p in coverage]
    lines += ['',
      'RCV 已取得[出版社全文](https://justc.ustc.edu.cn/article/pdf/preview/JUSTC-2023-0091.pdf)，明确了70-bit/48条记录的原实验设置及参考数值列要求，详见 [RCV适用性说明](RP1_RCV_Source_and_Applicability_v3.1.md)。SCPW 作者页面仍指向无法取得全文的IEEE入口，未核实方程，不能使用本地不同算法冒充。','',
      '下一步优先处理 RCV 的参考列/时间分组适配，并为新增可检测候选补LSTM-SDEIM。SCPW需要可读取的论文正文或作者实现。现阶段仍不能支持“没有一种方法同时满足要求”。','',
      '## 文件与可复现性','',
      '- [指标、七区域与标签细节](RP1_Scientific_Metrics_and_Label_Changes_v3.1.md)',
      '- [合并75点结果表](../results/rp1_baseline_expansion_v3/all_parameter_results.csv)',
      '- [TabularMark逐参数结果](../results/rp1_baseline_expansion_v3/tabularmark/parameter_results.csv)',
      '- [实验配置](../configs/rp1/rp1_tabularmark_registry_v3.json)',
      '- [运行脚本](../scripts/rp1/run_tabularmark_v3.py)',
      '- [实现测试](../scripts/rp1/test_tabularmark_v3.py)',
      '- [检测验证](../results/rp1_baseline_expansion_v3/tabularmark/verification.json)',
      '- [独立读回与作者检测表达式检查](../results/rp1_baseline_expansion_v3/tabularmark/independent_verification.json)',
      '- [旧结果校验值保持](../results/rp1_baseline_expansion_v3/prior_preservation_check.json)',
      '', '实现准备阶段两次未完成启动已单独保留：一次目录未创建，一次负例密钥名称未在旧工具中登记。修正后重新固定配置；没有依据科学结果或负例验证结果修改参数。',
      '', 'Material Passport: RP1_BASELINE_EXPANSION_V3_1; type: code experiment; scope: descriptive retrospective comparison; source reuse: original 7-region references; RP2: paused.']
    (m.ROOT/'docs/RP1_Baseline_Expansion_Results_v3.1.md').write_text('\n'.join(lines)+'\n')
    print('Report and 75-point combined table complete')


if __name__=='__main__':main()
