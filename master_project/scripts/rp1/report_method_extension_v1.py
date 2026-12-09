"""Compose16-method results without rewriting the previous72 rows."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension as panel
from watermark.benchmark.coverage3_methods import CAPABILITIES
from watermark.benchmark.common import dump
from report_dataset_expansion_v1 import META,span,vals,csvwrite,reason

OUT=ROOT/'results/rp1_method_extension_v1'
CFG=ROOT/'configs/rp1/method_extension_v1/protocol.json'


def summarize(rows,cfg):
    groups=[]
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in rows if r['dataset']==e['id'] and r['method']==p['name']]
            ev=[r for r in rs if r['status']=='evaluated'];tasks=[r for r in rs if r['task_completed']]
            checked=[r for r in rs if 'detection' in r and 'assessment' not in r['detection']]
            g=dict(dataset=e['id'],method=p['name'],literature_id=p['literature_id'],adapter=p['name'],
                implementation=p['implementation'],function=p['function'],information_bits=0 if p['function']=='presence' else 64,
                coded_bits=0 if p['function']=='presence' else 64,original_required=False,budget_ticks=e['budget_ticks'],
                physical_max_abs_budget=json.dumps(dict(zip(e['column_names'],e['physical_quantum']))) if e['parent_kind']=='expanded' else e['coverage_quantum']*e['budget_ticks'],
                planned_instances=3,evaluated_instances=len(ev),task_instances=len(tasks),
                status_counts=json.dumps(dict(Counter(r['status'] for r in rs))),
                field_pass=sum(r.get('input_validity',{}).get('valid',False) for r in rs),
                budget_pass=sum(r.get('budget_pass',False) for r in rs),
                detection_checked_instances=len(checked),positive_accepted=sum(r['detection']['positive_accepted'] for r in checked),
                detection_pass=sum(r.get('detection',{}).get('detection_checks_pass',False) for r in rs),
                false_key_families=json.dumps([r['detection']['false_families'] for r in checked]),
                false_key_upper95=json.dumps([r['detection']['conditional_rate_upper'] for r in checked]),
                input_rmse=span(vals(ev,'quality','rmse')),changed_fraction=span(vals(ev,'quality','changed_fraction')),
                input_max_abs=span(vals(ev,'quality','max_abs')),side_bytes=span(vals(ev,'side_bytes')),
                parameter_json_bytes=span(vals(ev,'parameter_json_bytes')),original_array_bytes=span(vals(ev,'detector_original_array_bytes')),
                message_ber=span(vals(ev,'positive','message_ber')),
                normalized_input_rmse=span(vals(ev,'physical_quality','training_std_normalized_rmse')),
                mhw_membership_changed=span(vals(tasks,'task','membership_changed')),
                mhw_category_changed=span(vals(tasks,'task','category_changed')),
                dhw_max_change=span(vals(tasks,'task','dhw_change','max_abs')),
                dhw_level_changed=span(vals(tasks,'task','level_changed')),
                restoration_exact=sum(r.get('restoration',{}).get('exact',False) for r in rs),
                restoration_tested=sum('restoration' in r for r in rs),
                projection_changed_values=span(vals(ev,'projection','changed_by_projection')),
                embedding_seconds_median=float(np.median(vals(ev,'timings_seconds','embedding'))) if ev else '',
                total_seconds_median=float(np.median([r['total_seconds'] for r in rs])),
                reasons=json.dumps(dict(Counter(reason(r) for r in rs)),ensure_ascii=False))
            for metric,source in [('auc','roc_auc'),('ap','average_precision'),('macro_f1','macro_f1'),
                                  ('brier','brier_score'),('rmse','rmse'),('mae','mae'),('r2','r2')]:
                g['delta_'+metric]=span(vals(tasks,'task','delta',source))
            g['output_change_max_abs']=span(vals(tasks,'task','output_change','max_abs'))
            g['mhw_event_count_delta']=span(vals(tasks,'task','delta','events_overlapping_score'))
            g['daily_mean_max_change']=span(vals(tasks,'task','daily_target_mean_change','max_abs'))
            g['correlation_matrix_max_abs_change']=span(vals(tasks,'task','correlation_matrix_max_abs_change'))
            g['lag1_correlation_change']=span(vals(tasks,'task','lag1_correlation_change'))
            if e['parent_kind']=='expanded':
                fields=[]
                for j,c in enumerate(e['column_names']):
                    fs=[r['physical_quality']['per_field'][j] for r in ev]
                    fields.append(dict(field=c,unit=e['physical_units'][j],grid=e['physical_quantum'][j],
                        rmse=span([f['rmse'] for f in fs]),max_abs=span([f['max_abs'] for f in fs])))
                g['physical_field_quality']=json.dumps(fields,ensure_ascii=False)
            name,group,structure,scenario,task,unit=META[e['id']]
            g.update(dataset_name=name,use_group=group,structure=structure,task_scenario=scenario,task_name=task,
                input_rmse_unit=unit,source_protocol='method-extension-v1',
                source_report='results/rp1_method_extension_v1/report.md',
                source_evidence='results/rp1_method_extension_v1/validation/summary.json')
            groups.append(g)
    return groups


def write_report():
    cfg=panel.locked(CFG,OUT);rows=panel.read(OUT/'validation/summary.json');new=summarize(rows,cfg)
    previous=panel.read(ROOT/'results/rp1_dataset_expansion_v1/main_table_6datasets.json')
    groups=[dict(g,coded_bits=240 if g['method']=='QIM' else g['information_bits']) for g in previous]+new
    assert len(groups)==96 and len({(g['dataset'],g['method']) for g in groups})==96
    for filename,data in [('new24_main_table',new),('main_table_16methods_6datasets',groups)]:
        dump(OUT/(filename+'.json'),data);csvwrite(OUT/(filename+'.csv'),data)
    compatibility=[{k:g.get(k,'') for k in ['dataset','method','adapter','source_protocol','function','information_bits',
        'original_required','evaluated_instances','task_instances','status_counts','detection_pass','reasons']} for g in groups]
    csvwrite(OUT/'compatibility_16methods_6datasets.csv',compatibility)
    details=[]
    for folder,protocol in [('results/rp1_common_panel_v1','common-panel-v1'),
                            ('results/rp1_dataset_expansion_v1','dataset-expansion-v1'),
                            ('results/rp1_method_extension_v1','method-extension-v1')]:
        for r in panel.read(ROOT/folder/'validation/summary.json'):
            d=r.get('detection',{});t=r.get('task',{})
            row=dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],source_protocol=protocol,
                evidence=folder+'/'+r['folder']+'/record.json',status=r['status'],reason=reason(r),
                function=r['function'],information_bits=r['information_bits'],
                task_completed=r['task_completed'],budget_pass=r.get('budget_pass',''),
                field_pass=r.get('input_validity',{}).get('valid',''),detection_pass=d.get('detection_checks_pass',''),
                positive_accepted=d.get('positive_accepted',''),false_families=d.get('false_families',''),
                conditional_upper95=d.get('conditional_rate_upper',''),message_ber=r.get('positive',{}).get('message_ber',''),
                task_metrics=json.dumps(t,ensure_ascii=False),side_bytes=r.get('side_bytes',''),
                restoration_exact=r.get('restoration',{}).get('exact',''))
            details.append(row)
    assert len(details)==288
    csvwrite(OUT/'all_validation_instances.csv',details)
    capabilities=[]
    for name in dict.fromkeys(g['method'] for g in groups):
        gs=[g for g in groups if g['method']==name];g=gs[0]
        capabilities.append(dict(method=name,literature_id=g['literature_id'],function=g['function'],
            information_bits=g['information_bits'],coded_bits=240 if name=='QIM' else g['information_bits'],
            original_required=g['original_required'],datasets=6,
            implementation=CAPABILITIES.get(name,{}).get('identity','see source protocol'),
            exact_paper_reproduction_claim=False,
            side_information='explicitly serialized and counted; see per-instance side.json and source protocol'))
    csvwrite(OUT/'method_capabilities.csv',capabilities);dump(OUT/'method_capabilities.json',capabilities)
    statuses={ph:dict(Counter(r['status'] for r in panel.read(OUT/ph/'summary.json'))) for ph in panel.PHASES}
    stat=dict(methods=16,registered=33,remaining=17,datasets=6,combinations=96,new_combinations=24,
        new_records=sum(sum(c.values()) for c in statuses.values()),new_statuses=statuses,
        compatible_combinations=sum(g['evaluated_instances']==3 for g in groups),
        validation_task_outputs=sum(g['task_instances'] for g in groups),new_validation_task_outputs=sum(r['task_completed'] for r in rows),
        new_detection_pass_instances=sum(g['detection_pass'] for g in new),
        new_detection_all_three_combinations=sum(g['detection_pass']==3 for g in new),
        full_33_method_benchmark_complete=False)
    dump(OUT/'coverage_summary.json',stat)
    lines=['# RP1：16方法 × 6数据集统一条件比较', '',
        '本轮新增Farfoura-PEE、GAHSW、SCPW、PKF，保留原72行证据，主表扩大到96个组合。'
        '这是固定配置的可运行适配比较；不主张按原论文完全复现，也不表示33项登记全部完成。', '',
        f"新增{stat['new_records']}份开发／校准／验证记录，验证任务成品{stat['new_validation_task_outputs']}份。"
        f"累计{stat['compatible_combinations']}个组合完成3次验证任务，累计{stat['validation_task_outputs']}份任务成品。", '',
        '[96组合主表CSV](main_table_16methods_6datasets.csv) · [主表JSON](main_table_16methods_6datasets.json) · '
        '[新增24组合](new24_main_table.csv) · [全部288条验证记录](all_validation_instances.csv) · '
        '[兼容性表](compatibility_16methods_6datasets.csv) · [方法能力登记](method_capabilities.csv)', '',
        '## 比较条件', '',
        '新方法逐数据集复用原实验的输入、划分、嵌入位置、密钥／64位消息、错误密钥抽样、精度、最大扰动预算和任务基线。'
        '原三数据集使用common-panel-v1，新增三数据集使用dataset-expansion-v1；每行注明来源。'
        '旧实验未重跑；耗时属于不同执行批次，不能据此作精确性能排名。', '',
        '新增三项消息方法均为64信息位、无额外纠错编码；PKF为存在性检测，消息量为0。'
        '原QIM保留64信息位／240编码位。Original读取、侧信息和参数开销分列；不能只按算法名称混排。', '',
        '每项固定参数在运行前冻结；1次开发、3次校准、3次验证。校准合计297组错误密钥，阈值仅取负例与正确密钥原件分数的上界。'
        '每份验证成品199组错误密钥，各组在原件与水印成品检测，任一接受即算该组误报。'
        '目标5%、单侧95%条件上界；0/199的上界仍为1.494%，不写成误报率0。'
        '这些是固定成品的条件检查，不是总体FPR或多重比较同时保证。', '',
        '## 本轮适配身份', '',
        '| 方法 | 本轮明确的适配与实现边界 |', '|---|---|',
        '| Farfoura-PEE | 在字段整数刻度上进行小数部分预测误差扩展；只有0和1两个消息位都满足字段与预算的值才入选；记录索引作为显式侧信息。预算筛选是本轮适配。 |',
        '| GAHSW | 同字段真实记录配对，逐字段构造直方图；稀疏计数与旧稠密实现的峰值、并列规则、嵌入与恢复通过一致性测试。GA固定12×8，不是论文完整计算预算。 |',
        '| SCPW | 同字段配对，以相关高斯提案、good-number奇偶和固定GA搜索实现；保留good值与拒绝采样不保证有限样本矩严格不变，共同投影可能改变提案。 |',
        '| PKF | 同字段二元投影及正弦位移；逐字段计算原生PSD，对至少3个投影区间的字段取均值。固定宽度32刻度、振幅为共同最大预算，未调参寻找最优点。 |', '',
        'OISST使用相邻真实日期；普通表格在同字段内按公开记录顺序配对，Wine限制同颜色；Power／Air只配同实体相邻整点，跳过时间缺口。'
        '不把表格行顺序声称为时间邻接。不同物理单位不混成同一GAHSW／PKF字段块。'
        '所有新检测器均不接收原件、任务标签或预期消息；匹配分数在检测器外部计算。'
        'SCPW的总体构造与真实论文完整实现之间仍有差异，以适配身份报告，不声称已证明物理规律保持。', '',
        '## 新增组合结果', '',
        '“检测通过”同时要求成品接受、原件拒绝及错误密钥条件上界不超过5%；与科学用途是否可接受分开。', '',
        '| 数据集 | 方法 | 任务完成 | 检测通过 | 消息BER范围 | 输入RMSE范围 | 恢复精确／检查 |',
        '|---|---|---:|---:|---|---|---:|']
    for g in new:
        lines.append(f"| {g['dataset']} | {g['method']} | {g['task_instances']}/3 | {g['detection_pass']}/3 | {g['message_ber'] or '—'} | {g['input_rmse']} | {g['restoration_exact']}/{g['restoration_tested']} |")
    lines+=['', '输入RMSE单位：D01为原金额单位、D03为计数、D04为℃；D08—D10为逐字段分析刻度，物理单位误差另列，不能跨数据集直接比较。', '',
        '任务结果保留正负变化：信用违约为训练集发布后的分类，Bike／Wine为训练数据发布后的回归；Power／Air为固定模型在修改后原始记录生成的一致窗口上的下一小时预测；OISST为MHW／DHW回顾计算。'
        '具体分类、回归、事件与状态变化均在主表和逐次任务指标中，不因水印检测失败而删去任务评分。', '',
        '| 数据集 | 方法 | ΔAUC／ΔRMSE范围 | MHW事件日改变／DHW最大变化范围 |',
        '|---|---|---|---|']
    for g in new:
        metric=('ΔAUC='+g['delta_auc']) if g['dataset']=='D01' else ('ΔRMSE='+g['delta_rmse']) if g['dataset']!='D04' else '—'
        science=(g['mhw_membership_changed']+'；'+g['dhw_max_change']+' ℃·周') if g['dataset']=='D04' else '—'
        lines.append(f"| {g['dataset']} | {g['method']} | {metric} | {science} |")
    lines+=['', 'Δ为修改后减原件；负ΔRMSE仅表示当前固定任务误差更小，不表示方法普遍有益。表中范围为三次最小—最大值。', '',
        '## 结论范围与验收', '',
        f"本轮{stat['new_detection_pass_instances']}/72份成品通过登记检测检查，{stat['new_detection_all_three_combinations']}/24个组合三次均通过。"
        '未通过的原因按消息不完整、成品未接受、原件被接受、错误密钥上界不满足等简要列入表格。'
        '检测失败仍是可报告结果，不等同于代码错误；字段、预算、执行状态另行检查。', '',
        'GAHSW与SCPW各18/18通过；Farfoura-PEE为17/18，OISST一次缺失1位（作为错误计入BER=1/64）。'
        'PKF当前配置为0/18：其中15份未被检测器接受，Air的3份则是原件接受及错误密钥上界不满足。'
        '这限定于当前宽度、幅度、表示及分块评分，不外推为PKF算法普遍无效。'
        '[实现控制](implementation_controls.json)确认合成已知信号可检测，且全部18份PKF成品的原生PSD与独立SciPy浮动均值谱计算一致；没有据此调参或重写阈值。', '',
        '三次密钥／消息重复不代表跨数据集泛化。当前每数据集每方法仅一个参数点，没有攻击曲线、最优参数或通用科学可用性结论。'
        '共同投影后的成品用于全部评分；Farfoura／GAHSW额外核查保存成品能否恢复，不用“可逆方法”名称代替实测恢复结果。'
        '侧信息完整计入，但本轮不评价侧信息篡改、密钥泄漏或操作系统级隔离。', '',
        '[实验协议](../../docs/RP1_Method_Extension_Protocol_v1.md) · [完整回放](verification.json) · '
        '[验收](delivery_validation.json) · [最终审计](final_audit.json) · [材料清单](manifest.json)', '',
        '## Material Passport', '',
        '- 数据：复用六数据集已冻结输入与预处理；不新增来源，不改变标签或科学阈值。',
        '- 实现／参数：execution_lock.json与protocol.json锁定；检测阈值在验证前冻结。',
        '- 证据：保存成品、侧信息、任务数组、原件对照、错误密钥检测、逐次记录及独立重放。',
        '- 适用范围：当前输入结构、固定精度与预算、任务定义及密钥／消息重复；不外推到33项方法全集。', '']
    (OUT/'report.md').write_text('\n'.join(lines))
    print(json.dumps(stat,ensure_ascii=False),flush=True)


if __name__=='__main__':write_report()
