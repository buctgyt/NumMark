"""Explicitly separate new-method panel, selected variants and paired diagnostics."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_coverage_batch2'
def read(p):return json.loads(Path(p).read_text())
def rng(values):return '—' if not values else f'{min(values):.6g} ～ {max(values):.6g}'
def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    cfg=read(ROOT/'configs/rp1/coverage_batch2/protocol.json');rows=read(OUT/'validation/summary.json')
    dev=read(OUT/'development/summary.json');paired=read(OUT/'paired_development/summary.json')
    main_methods=['NSHGW','SDHSW','B2Mark','WGTD']
    flat=[];groups=[]
    for r in rows:
        e=next(e for e in cfg['datasets'] if e['id']==r['dataset']);p=next(p for p in e['methods'] if p['name']==r['method'])
        t=r['task'];d=r['detection']
        flat.append(dict(dataset=r['dataset'],configuration=r['method'],method=p['parameters'].get('base_method',r['method']),
           panel='new_method' if r['method'] in main_methods else 'development_selected_variant',
           information_bits=r['information_bits'],budget_ticks=p.get('budget_ticks',e['budget_ticks']),
           max_abs_budget=p.get('budget_ticks',e['budget_ticks'])*e['coverage_quantum'],repeat=r['repeat'],status=r['status'],
           input_valid=r['input_validity']['valid'],budget_pass=r['budget_pass'],detection_pass=d['detection_checks_pass'],
           positive_accepted=d['positive_accepted'],false_key_families=d['false_families'],false_upper95=d['conditional_rate_upper'],
           message_ber=r['positive'].get('message_ber',''),erased_bits=r['positive'].get('erased_bits',''),
           input_rmse=r['quality']['rmse'],proposal_budget_pass=r['projection']['proposal_budget_pass'],
           projected_values=r['projection']['changed_by_projection'],side_bytes=r['side_bytes'],
           original_array_bytes=r['original_array_bytes'],delta_auc=t['delta'].get('roc_auc',''),
           delta_rmse=t['delta'].get('rmse',''),mhw_changed=t.get('membership_changed',''),
           max_dhw_change=t.get('dhw_change',{}).get('max_abs',''),folder=r['folder']))
    csvwrite(OUT/'all_configurations.csv',flat)
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in flat if r['dataset']==e['id'] and r['configuration']==p['name']]
            g=dict(dataset=e['id'],configuration=p['name'],panel=rs[0]['panel'],information_bits=rs[0]['information_bits'],
               budget_ticks=rs[0]['budget_ticks'],max_abs_budget=rs[0]['max_abs_budget'],
               detection_pass=sum(r['detection_pass'] for r in rs),field_pass=sum(r['input_valid'] for r in rs),
               budget_pass=sum(r['budget_pass'] for r in rs),input_rmse=rng([r['input_rmse'] for r in rs]),
               message_ber=rng([r['message_ber'] for r in rs if r['message_ber']!='']),
               delta_auc=rng([r['delta_auc'] for r in rs if r['delta_auc']!='']),
               delta_rmse=rng([r['delta_rmse'] for r in rs if r['delta_rmse']!='']),
               mhw_changes=rng([r['mhw_changed'] for r in rs if r['mhw_changed']!='']),
               dhw_max_change=rng([r['max_dhw_change'] for r in rs if r['max_dhw_change']!='']))
            groups.append(g)
    csvwrite(OUT/'grouped_comparison.csv',groups);dump(OUT/'grouped_results.json',groups)
    diag=[]
    for paired_flag,rs in [(False,dev),(True,paired)]:
        for r in rs:
            diag.append(dict(dataset=r['dataset'],configuration=r['name'],repeat=r['repeat'],paired=paired_flag,status=r['status'],
              message_bits=r.get('message_bits',''),budget_ticks=r.get('budget_ticks',''),
              exact_message=r.get('positive',{}).get('claim_valid') if r.get('message_bits') else '',
              message_ber=r.get('positive',{}).get('message_ber',''),positive_score=r.get('positive',{}).get('score',''),
              unmarked_score=r.get('unmarked',{}).get('score',''),input_rmse=r.get('quality',{}).get('rmse',''),
              reason=r.get('reason','')))
    csvwrite(OUT/'development_controls.csv',diag)
    assessments=[]
    for e in cfg['datasets']:
        for s in e['selected_controls']:
            rs=[r for r in dev if r['dataset']==e['id'] and r['name']==s['name']]
            supported=any(r['status']=='evaluated' for r in rs)
            assessments.append(dict(dataset=e['id'],configuration=s['name'],development_evaluable=supported,
               disposition='selected_from_development' if supported else 'deterministic_default_after_all_candidates_incompatible; not development-supported'))
    dump(OUT/'selection_assessment.json',assessments)
    lines=['# RP1 第二批方法覆盖与针对性对照','', '## Material Passport','',
      '- 日期：2026-10-22（Asia/Shanghai）；阶段：工程覆盖扩展与开发对照。',
      '- 输入：既有信用卡、Bike Sharing派生滞后表、OISST日尺度子集。',
      '- 数据、参数、实现和阈值绑定：[冻结协议](../../configs/rp1/coverage_batch2/protocol.json)、[执行锁](execution_lock.json)。',
      '- 原文身份继承33项方法登记；本批为明确适配，未声称作者代码完全复现。未登记用户已阅读。','',
      '## 完成范围','',
      '新增NSHGW、SDHSW、B2Mark、WGTD四项包装，统一批次接口累计覆盖12/33项，剩余21项待接入。WGTD是数值后编辑适配；B2Mark只评价存在性，不具备原论文完整买方追踪功能。',
      f"本批24项校准＋72项验证，全部96项形成可评价成品；72份验证成品均完成字段、预算和任务评分。开发记录72项：{dict(Counter(r['status'] for r in dev))}；另补同密钥配对开发记录72项：{dict(Counter(r['status'] for r in paired))}。",
      '检测未通过照常报告任务结果；执行完成不等于方法适用。55项相关测试通过。','',
      '## 新增四项：检测与用途对照','',
      '| 方法 | 功能 | 信用卡 | Bike Sharing | OISST |','|---|---|---|---|---|']
    for name in main_methods:
        gs=[next(g for g in groups if g['dataset']==did and g['configuration']==name) for did in ['D01','D03','D04']]
        lines.append(f"| {name} | {'64位消息' if gs[0]['information_bits'] else '存在性'} | "+' | '.join(f"{g['detection_pass']}/3" for g in gs)+' |')
    lines+=['','表内通过表示正确密钥成品、正确密钥原始对照及199组错误密钥条件上界同时满足登记规则。阈值独立校准、逐方法冻结；不是总体FPR或跨数据集可用性保证。','',
      '| 数据 | 方法 | 输入RMSE | ΔAUC／ΔRMSE／科学事件变化 |','|---|---|---|---|']
    for g in groups:
        if g['panel']!='new_method':continue
        effect='ΔAUC '+g['delta_auc'] if g['dataset']=='D01' else 'ΔRMSE '+g['delta_rmse'] if g['dataset']=='D03' else 'MHW改变 '+g['mhw_changes']+' 个网格点日；最大DHW变化 '+g['dhw_max_change']
        lines.append(f"| {g['dataset']} | {g['configuration']} | {g['input_rmse']} | {effect} |")
    lines+=['','## 开发选择后的代表变体','',
      '开发阶段先按准确消息恢复次数（存在性方案使用成品分数高于原始对照的次数）排序，再比较BER、输入RMSE和配置名；未用后续任务测试分数选参。所有候选均不兼容时使用确定性默认配置并单列。','',
      '| 数据 | 变体 | 消息位 | 最大修改刻度 | 检测通过 | 输入RMSE | 任务变化 |','|---|---|---|---|---|---|---|']
    for g in groups:
        if g['panel']=='new_method':continue
        effect=g['delta_auc'] if g['dataset']=='D01' else g['delta_rmse'] if g['dataset']=='D03' else 'MHW '+g['mhw_changes']+'；DHW '+g['dhw_max_change']
        lines.append(f"| {g['dataset']} | {g['configuration']} | {g['information_bits']} | {g['budget_ticks']} | {g['detection_pass']}/3 | {g['input_rmse']} | {effect} |")
    lines+=['',
      'Sion在OISST上的16位、15刻度（约0.15℃）变体通过3/3检测；这同时放宽了消息量与修改预算，不能将其写成原64位、3刻度配置已修复。应结合同密钥开发对照解释各因素。',
      'Bike Sharing开发集1275行，低于当前Shehab包装的1280行门槛，因此该数据上的全部Shehab开发候选均不兼容；验证采用登记排序的默认n0_s2配置，属于未获开发数据支持的回退配置，不能声称已完成该数据的搜索参数优化。具体见[选择评估](selection_assessment.json)。','',
      '## 配对开发对照说明','',
      '最初开发网格的变体密钥不同，适合选择工程代表配置，不能单独用于归因。追加的72项配对记录按数据集、方法家族和重复共享同一密钥，配置网格与既有选择均保留；追加结果只做开发诊断，不重新选择验证配置。',
      '- WATERMILL：比较随机消息映射与均衡映射；均衡设计保证配对数不少于消息位数时每位有分配，但实际解码还取决于边界回滚、量化和处理操作。本批单车代表变体通过3/3，不能用不同批次密钥直接估计改善幅度。',
      '- Sion：OISST配对开发中，16位／3刻度均未完整解码，16位／15刻度为2/2准确解码；64位／15刻度仍未完整解码。这支持预算与消息量共同影响本配置容量的局部案例。',
      '- Shehab：同密钥的归一化与2/8轮搜索对照均未完整恢复消息；信用卡未归一化配置几乎没有实际修改。不能据此把失败全归因于两轮搜索，也不能声称增大次数必然解决。',
      '- TAB-DRW：OISST原变体在两个配对开发实例中产生非有限提案；稳定变体均形成有限成品。独立校准后的稳定变体仍0/3检测通过，数值异常消除与检测有效性是两项不同结果。','',
      '逐项数据见[开发／配对表](development_controls.csv)、[全部验证主表](all_configurations.csv)。后者保留消息量、预算、Original访问、辅助信息、投影修改和条件误接受率上界。区间是三个密钥的最小值至最大值，不是统计置信区间。','',
      '## 公平比较与可推广范围','',
      '1. 四项新增方法使用各数据集的同一最大修改预算：信用卡和单车每值1刻度，OISST每值3刻度。实际RMSE和载体密度不同，未形成等实际失真的全方法排名。',
      '2. 第二批OISST前4点开发、接着4点校准、后24点验证。首批使用前8点校准；验证位置相同但校准规模和密钥不同。两个批次只可作为带条件的覆盖记录，不应拼接为严格同协议的12方法排名。正式12方法主表仍需统一冻结协议。',
      '3. NSHGW与SDHSW的消息／恢复辅助信息成本均登记；本批任务评价针对加水印态，尚未评价恢复后的用途。NSHGW在信用卡上，投影前3份提案均可完整解码，但分别产生3018、665、2123个违反非负付款约束的值；约束投影改变相同数量的值后出现消息错误。因此本配置的失败可定位为嵌入结果与字段约束冲突，不能把未满足字段约束的原提案算作适用。SDHSW在24点OISST上只覆盖10—12个消息位，产生52—54位擦除，当前64位配置存在直接容量缺口。具体见[机制追踪](mechanism_trace.json)。',
      '4. B2Mark按开发数据逐字段登记值域，使用公开稳定ID的数值哈希特征适配选择；WGTD在32刻度周期内执行区间修改。两者均经过共同字段约束和原生量化投影，本配置失败不代表全部参数或浮点数据上的算法无效。',
      '5. 同一数据的三个密钥实例不等于三个独立数据集；条件误接受率不等于真实来源争议的后验可信度。未进行攻击稳健性或第二科学领域的水印实验。','',
      '## 科学数据候选与用户决策','',
      '[EuroSAT／PDEBench真实预检报告](../rp1_scientific_precheck_v1/report.md)已包含真实样本、数值结构、空间／轨迹元数据及小型任务检查。两类均保留，接入顺序等待用户选择；预检样本未用于水印方法排名。','',
      '## 复核与历史保留','',
      '- [96项校准与验证完整重放](verification.json)，包含所有错误密钥、成品、字段和任务数组。',
      '- [144项开发与配对重放](development_verification.json)，包括原始数值失败和容量不兼容。',
      '- [旧批次保留审计](preservation.json)、[测试日志](tests.log)。',
      '- 子集保存接口错误的初次尝试归档在results/rp1_coverage_batch2_initial_development，源码快照保留；未计入当前算法结论。',
      '- 运行校准／验证使用run_coverage_batch2.py；完整复核使用verify_coverage_batch2.py main或development，显式区分开发记录与任务记录的结构。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'coverage_status.json',dict(registered=33,connected=12,remaining=21,new_methods=main_methods,
         main_configurations=96,validation_task_artifacts=72,development=72,paired_development=72,
         frozen_full_12_method_protocol=False))
    print(json.dumps(dict(groups=len(groups),validation=len(rows),dev=len(dev),paired=len(paired))))
if __name__=='__main__':main()
