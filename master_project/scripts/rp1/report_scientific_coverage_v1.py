"""Publish scientific coverage, conditions and findings from verified saved results."""
from pathlib import Path
from collections import Counter
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp1 import scientific_coverage_v1 as b
u = b.u


def span(values, scale=1):
    low, high = min(values)*scale, max(values)*scale
    return f'{low:.6g}' if low == high else f'{low:.6g}–{high:.6g}'


def run():
    v = u.read(b.OUT/'verification.json'); assert v['status'] == 'pass'
    data = u.read(b.OUT/'ptbxl_diagnostics.json')
    rows = data['rows']
    methods = list(dict.fromkeys(r['method'] for r in rows))
    summary = u.rows(b.REPORT/'dataset_coverage.csv')
    coverage = u.rows(b.REPORT/'scientific_method_coverage.csv')
    groups = {m: [r for r in rows if r['method'] == m] for m in methods}
    all_detect = [m for m, rr in groups.items() if all(r['detection_pass'] for r in rr)]
    newmethods = [m for m, rr in groups.items() if rr[0]['provenance']=='new_diagnostics_saved_candidate']
    unchanged_labels = [m for m, rr in groups.items() if all(r['task_scopes']['full']['paired_changes']['watermark']['label_changes']==0 for r in rr)]
    both = sorted(set(all_detect)&set(unchanged_labels))
    task_same_signal_changed = [m for m in newmethods if m in unchanged_labels and all(r['support_watermark_rmse_mV']>0 for r in groups[m])]
    assert len(task_same_signal_changed) == 15
    lines = [
        '# 现有科学数据评价覆盖补齐', '',
        '已补齐现有登记指标的覆盖：PTB-XL新增15种方法、45份既有成品的信号诊断，复用16种方法48份历史诊断。五个科学数据集共151个兼容方法—数据集组合、453份验证记录完成证据关联。没有重新嵌入、训练模型、运行模型推理或增加攻击。', '',
        '这里的“完成”指当前输入与已登记评价指标的覆盖。它不表示科学领域的所有任务均已评价，也不把检测通过、标签不变或误差较小直接判定为科学可用。其他化学、材料、基因表达等数据已有的机器学习评价仍保留，未在本批新增其专门的领域判据。', '',
        '| 数据集 | 兼容方法及已覆盖指标 | 不兼容方法 | 已登记评价 |',
        '|---|---:|---:|---|',
    ]
    for r in summary:
        lines.append(f"| {r['dataset']} {r['name']} | {r['compatible_evaluated']}/{r['compatible_evaluated']} | {r['incompatible']} | {r['metrics']} |")
    lines += ['',
        '分母为当前兼容的直接数值水印方法；各数据集直接方法总数为34。19个不兼容组合继续明确列出。另有25个零水印组合单列注册/核验状态，因不生成修改数据，不重复计算相同的科学任务；不得把编码退化记为通过。完整覆盖表195行，统一用途表819行，原字段保持。', '',
        '[逐方法科学覆盖与结果](scientific_method_coverage.csv) · [统一适用条件表](applicability_main_table.csv) · [完整用途表](use_impact_main_table.csv) · [逐份证据](../../results/rp1_scientific_coverage_v1/scientific_evidence.json)', '',
        '## PTB-XL新增评价与主要结果', '',
        '原始官方100Hz记录，每条1000个时间点、12导联，单位mV；完整验证集2158条。已有成品的修改范围分为18种方法×256条和13种方法×32条。32条是256条的子集，但两组输入数量、消息量及辅助信息未必一致，因此不做跨组优劣排名。实际修改条数另列，不将输入范围当成修改比例。', '',
        '三个指标分别回答：波形数值改变多少；记录内部相邻时间点变化改变多少；I+III−II的导联关系残差怎样变化。时间差分除以0.01秒，不跨记录连接。前两项以当前数据表示后的输入为参考；导联残差是绝对一致性诊断，同时保留原数据基线。导联RMS的差不是配对残差变化的RMSE。', '',
        '256条范围原始导联残差RMS为0.000511543mV；32条为0.000496330mV。四个匹配控制文件均验证数据表示未改变波形。因此本次PTB-XL的表示误差为0，但该结论不能自动套到ERA5等数据。', '',
        f'31种方法中，{len(all_detect)}种在已有三份验证中均通过检测，{len(unchanged_labels)}种均未改变分类标签，交集为{len(both)}种。这些计数只描述已保存配置，不是总体成功概率或临床适用率。', '',
        '**15种新增诊断方法均未改变固定模型的分类标签，但三类信号指标揭示了分类结果没有反映的变化。** 例如：', '',
        '| 方法（当前适配） | 修改输入范围 | 检测通过 | 波形RMSE，mV | 时间差分变化RMSE，mV/s | 水印后导联残差RMS，mV | 分类标签变化 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for m in ['HGW','Energy-frequency-NN','MomentCorr','ATBaM-adapted','Huang2009-cluster-adapted']:
        rr = groups[m]
        lines.append(f"| {m} | {rr[0]['support_records']} | {sum(r['detection_pass'] for r in rr)}/3 | {span([r['support_watermark_rmse_mV'] for r in rr])} | {span([r['support_derivative_change_rmse_mV_per_second'] for r in rr])} | {span([r['support_einthoven_rmse_mV'] for r in rr])} | 0 |")
    lines += ['',
        'HGW在当前输入上的扰动与导联残差增量较小、三份检测通过；Energy-frequency-NN虽然分类未变，但检测未通过。ATBaM的导联残差高于对应原始基线，即使分类完全相同也不能说信号保持不变。Huang2009三份成品的波形误差接近，但导联残差从原始水平到明显增加不等，说明只看波形RMSE不足以描述导联关系。它们都不是临床损害判定。', '',
        '完整验证集包含未修改记录。全量波形RMSE等于修改输入范围的RMSE乘以sqrt(范围记录数/2158)：32条约乘0.122，256条约乘0.344。因此同时保存两种范围，不用全量均值掩盖局部变化。', '',
        '## PTB-XL完整方法表', '',
        '以下区间是同一输入上三组既有凭据的最小值—最大值，不是置信区间。F1变化为“表示后基线−水印后”，乘100表示百分点；负值是该次改善，不能据此声称稳定提升。检测与任务数据复用原记录；补算信号不重跑检测或模型。消息量、辅助信息、预算、比较组及逐次结果见CSV。', '',
        '| 方法 | 输入条数 | 检测通过 | 波形RMSE，mV | 时间差分变化RMSE，mV/s | 导联残差RMS，mV | 宏F1下降，百分点 | 标签翻转数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for m in methods:
        rr = groups[m]
        lines.append(f"| {m} | {rr[0]['support_records']} | {sum(x['detection_pass'] for x in rr)}/3 | {span([x['support_watermark_rmse_mV'] for x in rr])} | {span([x['support_derivative_change_rmse_mV_per_second'] for x in rr])} | {span([x['support_einthoven_rmse_mV'] for x in rr])} | {span([x['task_scopes']['full']['watermark_primary_degradation'] for x in rr],100)} | {span([x['task_scopes']['full']['paired_changes']['watermark']['label_changes'] for x in rr])} |")
    lines += ['', '[31方法摘要](ptbxl_method_summary.csv) · [93份诊断](ptbxl_diagnostics.csv) · [匹配原始基线与输入ID](../../results/rp1_scientific_coverage_v1/ptbxl_diagnostics.json)', '',
        '## 其他科学数据的证据关联与适用边界', '',
        '| 数据 | 本批处理 | 解释限制 |', '|---|---|---|',
        '| OISST | 核对31方法93份当前记录的事件目录、原生任务指标及统一原始/表示/水印对照 | 原生事件目录按原协议解释；不得混同纯水印增量、事件定义与实际用途容差 |',
        '| PDEBench | 复用30方法90份成品已算派生量，核对当前记录、控制文件和成品指纹 | 64×64网格及62×62内部差分，步长为原网格8个索引单位；速度平方是代理量；不是带密度的能量或完整PDE守恒 |',
        '| ERA5 | 核对29方法87份记录的温度时间增量、相邻网格差值、压力变化与固定预测结果 | 原生场诊断是相对原始场的总变化，含表示影响；不能通过两个RMSE相减获得纯水印误差；相邻网格差值不是带距离尺度的梯度 |',
        '| CAMELS-US | 复用30方法90份成品的窗口统计、逐流域及高/低/零流量评价，核对当前来源 | 非重叠32日窗口；高流量阈值为原训练流域中位数9倍，低流量为均值0.2倍；不是任务容差，更不是完整洪水持续时间 |', '',
        'PDEBench/CAMELS原扩展保留完整参考值、变化量、分母和两种评分范围，见[60行已有科学扩展](../rp1_evaluation_revision_v1/scientific_use_extension.csv)与[指标定义和计算协议](../rp1_evaluation_revision_v1/report.md)。本批不重复计算这些已完整覆盖的方法。', '',
        '## 判定与验证', '',
        '统一表保留检测、完整消息恢复、字段/预算检查、任务条件和原有敏感性分析。新信号指标报告连续变化与对应参考值；目前没有外部用途或临床容差，不添加虚构的通过/失败阈值。若后续给出具体用途要求，可直接在本批结果上重判，只有新增测量要求才补算指标。', '',
        '验证通过：45份新增指标独立计算检查；48份历史指标逐字段保持；1份旧成品复算验证公式一致；3种解析信号检查区分常量偏移、时间变化和导联关系；1013个冻结来源校验；819行主表与819行简表原字段保持；453条来源核对及195行覆盖计数一致。PDEBench/CAMELS大数组未重复读取，只核对已验证评价的来源记录哈希与成品指纹。', '',
        '[冻结协议](../../configs/rp1/scientific_coverage_v1/protocol.json) · [执行记录](../../results/rp1_scientific_coverage_v1/execution_receipt.json) · [验证结果](../../results/rp1_scientific_coverage_v1/verification.json)', '',
        '复算命令（项目根目录）：', '', '```bash', '.venv/bin/python scripts/rp1/scientific_coverage_v1.py run', '.venv/bin/python scripts/rp1/verify_scientific_coverage_v1.py', '.venv/bin/python scripts/rp1/report_scientific_coverage_v1.py', '```', '',
        '本批没有需要用户确认的新增数据、用途容差或协议选择。后续不再把“PTB-XL缺15种诊断”列为待办；按既有优先级转向零水印场景/候选机制核查与原论文数据映射，具体新增实验仍由证据缺口决定。', '',
    ]
    (b.REPORT/'report.md').write_text('\n'.join(lines))
    checks = dict(aggregation='Separate32/256 supports, denominators and comparison groups; no global ranking',
        ecological_inference='Classification invariance is not waveform or clinical invariance',
        selection='Use all compatible saved validation candidates, not best repeats',
        collider_conditioning='Failed detection retained in scientific diagnostic tables',
        base_rate='Report full2158 and affected support counts, no prevalence-generalized claims',
        regression_to_mean='Fixed existing candidates and controls; no selected extreme reruns',
        survivorship='19 incompatible combinations and25 zero registrations retained separately',
        multiple_comparisons='Descriptive ranges, no p-values or simultaneous superiority claims',
        researcher_choices='Frozen definitions before missing diagnostics; no validation tuning',
        causal_scope='Only fixed numerical pipelines; no clinical suitability threshold',
        reverse_direction='Reference directions explicit; no subtracting RMS to derive incremental error')
    u.write(b.OUT/'interpretation_checks.json', dict(coverage='11/11 addressed', checks=checks,
        uncertainty='Three credentials share fixed inputs; ranges are descriptive, not population confidence intervals'))
    u.write(b.OUT/'findings.json', dict(ptb_methods=31, detection_all3=all_detect,
        fixed_labels_unchanged_all3=unchanged_labels, both=both,
        new_diagnostics_methods=newmethods, new_methods_unchanged_labels_but_signal_changed=task_same_signal_changed))
    u.write(b.OUT/'publication_receipt.json', dict(report_sha256=u.sha(b.REPORT/'report.md'),
        implementation_sha256=u.sha(Path(__file__)), verification_sha256=u.sha(b.OUT/'verification.json'),
        tables={u.rel(p):u.sha(p) for p in b.REPORT.glob('*.csv')}))
    print(u.js(dict(report=u.rel(b.REPORT/'report.md'), detection_all3=len(all_detect), labels_unchanged=len(unchanged_labels), both=len(both))))


if __name__ == '__main__':
    run()
