#!/usr/bin/env python3
"""Combine the recorded native-parameter pilot, retaining support caveats."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_strength_study_v3'

def main():
    short=list(csv.DictReader((OUT/'pilot_v1/results.csv').open()))
    long=list(csv.DictReader((OUT/'srp_long_host_v1/results.csv').open()))
    lookup={r['point_id']:r for r in long}
    rows=[]
    for a in short:
        r=dict(lookup[a['point_id']] if a['method']=='SRP-WM' else a)
        r['embedding_detection_weeks']=676 if r['method']=='SRP-WM' else 52
        r['downstream_weeks']=52
        r['short_host_status']=a['status']
        rows.append(r)
    assert len(rows)==64 and len({r['point_id'] for r in rows})==64
    with (OUT/'pilot_results_combined.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    baseline=json.loads((OUT/'pilot_v1/downstream_original.json').read_text())
    otherbaseline=json.loads((OUT/'srp_long_host_v1/downstream_original.json').read_text())
    assert baseline==otherbaseline,'SRP and other methods must share exactly the same Original downstream result'
    fmt=lambda x:f'{float(x):.6g}'
    span=lambda rs,k:'—' if not [r[k] for r in rs if r.get(k)] else '～'.join(fmt(v) for v in (min(float(r[k]) for r in rs if r.get(k)),max(float(r[k]) for r in rs if r.get(k))))
    lines=['# RP1 参数扫描及下游初评结果 v3.0','',
           '已完成 7 种已有实现的 64 个参数组合，并复用 10 个 Original 模型种子评价同一批 52 周数据。SRP-WM 另外保留 8 个短窗口不适用记录；它的有效嵌入与检测采用 676 周，检测不能与其他方法直接排名。','',
           '这是探索性结果；不构成新时间段独立确认，也不构成最终科学安全判断。旧实验未覆盖或改写。','',
           '## 实验说明','',
           '- 正常 NetCDF 保存再读取，不做额外舍入、攻击或强行缩放。',
           '- 所有成功保存的候选均进入下游，不因检测失败而删除。',
           '- “原检测通过”采用各方法自身规则；“标识完整恢复”要求正确标识和必要的 CRC；AK 没有消息，采用其原生所有权检测。',
           '- 每点仅有一个 Original 和一个错误密钥/参考负例检查，不能据此给出正式误报率。',
           '- RMS 单位均为 ℃；任务误差是无量纲的平均每周相对重构误差，差值不是百分比。','',
           f'Original 平均任务误差：**{fmt(baseline["mean_relative_error"])}**；10 个模型种子的标准差：**{fmt(baseline["seed_sd"])}**。两个实验分支的 Original 结果逐项一致，Original 通过候选评价流程的输出差为零。','',
           '## 结果总表','',
           '| 方法 | 参数点 | 正常保存 | 原检测通过 | 标识完整恢复 | 数据修改 RMS | 任务误差变化 | 输出变化 RMS |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    summaries={}
    for m in dict.fromkeys(r['method'] for r in rows):
        rs=[r for r in rows if r['method']==m]
        sums={k:sum(r.get(k)=='True' for r in rs) for k in ['save_exact','native_detect','exact_claim','original_native_accept','wrong_native_accept','original_exact_claim','wrong_exact_claim']}
        summaries[m]=sums
        lines.append(f'| {m}{"（676 周检测）" if m=="SRP-WM" else ""} | {len(rs)} | {sums["save_exact"]} | {sums["native_detect"]} | {sums["exact_claim"]} | {span(rs,"rms_C")} | {span(rs,"task_delta")} | {span(rs,"output_difference_rms_C")} |')
    lines+=['','## 负例检查','',
            '| 方法 | Original 被原规则接受 | 错误密钥/参考被原规则接受 | Original 完整标识命中 | 错误密钥/参考完整标识命中 |',
            '|---|---:|---:|---:|---:|']
    for m,s in summaries.items():lines.append(f'| {m} | {s["original_native_accept"]} | {s["wrong_native_accept"]} | {s["original_exact_claim"]} | {s["wrong_exact_claim"]} |')
    lines+=['',
            '## 本轮能作出的判断', '',
            f'全部 {len(rows)} 个有效候选均完成正常保存读回和 10 个固定模型种子的下游评价；{sum(r["exact_claim"]=="True" for r in rows)} 个点恢复正确标识（AK 对应其原生所有权检测）。检测失败点同样保留了下游结果。',
            f'按旧的任务误差 ±0.005 标准作描述性对照，{sum(r["historical_margin_005_descriptive_only"]=="True" for r in rows)}/{len(rows)} 个点的种子均值区间仍在范围内。本轮不支持“这些方法都会损害 LSTM-SDEIM”的结论。它也不能证明其他科学用途安全。',
            '下一步应先处理检测误报问题，统一正式比较的数据范围与检测目标，再对可检测的参数点补充既有区域、完整季节和事件指标。SS 当前扫描范围未找到可用检测点，只能报告范围内未恢复，不能推广为该类方法永远不可用。',
            '',
            'ST-Mark 的 `NC` 未定义时，原规则没有给出有效的接受/拒绝判断，不能把它计作一次有效的负例拒绝；逐点文件保存了 `NC_defined`。上表只计明确接受的次数。',
            '', '## ST-Mark 检测规则的具体问题', '',
            '本次原生标识有 216 bit，其中 138 个为 1。按该实现的二进制余弦 NC 定义，即使提取结果全为 1，也会得到 `sqrt(138/216)=0.799305`，超过原规则的 0.75。实测部分 Original 负例正好出现这个结果。因此，原 NC 阈值不能单独作为可靠的所有权证明。此处没有改阈值；原检测、负例结果和完整标识恢复分别保留。',
            '', '这一问题不代表 ST-Mark 不能恢复水印，也不代表它损害了科学用途。应另行校准检测规则，并在新的负例上验证；不能把本轮挑出的新阈值直接称为已确认结果。',
            '', '## 解释边界','',
            '1. 此表展示参数、检测、数据修改与下游变化之间的关系。不同方法的数值参数不是相同修改预算；HGW 改变的是容量，不是扰动幅度。',
            '   HGW 按事先约定重复固定标识再截取所需长度；本轮 64/128/256-bit 三个点产生相同的水印数据。因此它们验证了该消息模式的读写与还原，不能作为新增独立信息容量或三个独立扰动样本的证据。后续容量研究需要不同且不重复的消息。',
            '2. 下游输出发生变化，不等于任务误差一定变差；任务误差几乎不变，也不等于所有科学用途都不受影响。',
            '3. SRP-WM 的长窗口恢复了非零嵌入空间，但用了更多宿主数据。后续正式比较应统一足够长的宿主窗口和检测目标，不能把这里的检测率作为公平排名。',
            '4. 种子区间没有覆盖时间抽样不确定性。本轮也未补做区域指数、完整季节和事件任务，不把单一 LSTM-SDEIM 结果扩大为 RP1 总结论。',
            '5. 旧 ±0.005 标准只在机器可读表中作描述性对照，没有将其当成新的安全阈值。','',
            '## 可复核文件','',
            '- [实验范围与方法说明](RP1_Parameter_Pilot_v3.0.md)',
            '- [64 点联合结果表](../results/rp1_strength_study_v3/pilot_results_combined.csv)',
            '- [参数、检测和下游变化图](../results/rp1_strength_study_v3/pilot_tradeoffs.png)',
            '- [完整性与数值范围验证](../results/rp1_strength_study_v3/verification.json)',
            '- [短窗口完整记录](../results/rp1_strength_study_v3/pilot_v1/summary.json)',
            '- [SRP-WM 长窗口完整记录](../results/rp1_strength_study_v3/srp_long_host_v1/summary.json)',
            '- [旧实验保留验证](../results/rp1_strength_study_v3/pilot_v1/historical_preservation_check.json)','',
            '## 执行信息','',
            'Material Passport: `RP1_PARAMETER_PILOT_V3`; type: code experiment; status: completed; interpretation: exploratory; no independent reproducibility claim.',
            '', '执行顺序：分别对两个扫描程序运行 `prepare`、`scan`、`downstream`、`report`，然后运行 `summarize_parameter_pilot_v3.py`。读写集成测试为 `test_scan_baseline_parameters_v3.py`。','']
    (ROOT/'docs/RP1_Parameter_Pilot_Results_v3.0.md').write_text('\n'.join(lines))
    print(json.dumps({'methods':summaries,'original_task_error':baseline['mean_relative_error'],'original_seed_sd':baseline['seed_sd']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
