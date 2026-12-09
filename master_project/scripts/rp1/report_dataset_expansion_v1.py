"""Expanded 72-row result table with explicit per-row protocol provenance."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump
from watermark.benchmark import dataset_expansion as panel

OUT=ROOT/'results/rp1_dataset_expansion_v1'
CFG=ROOT/'configs/rp1/dataset_expansion_v1/protocol.json'
OLD=ROOT/'results/rp1_common_panel_v1'
META={
 'D01':('UCI Credit Default','general','numeric amount table','T','classification','original amount unit'),
 'D03':('UCI Bike Sharing','general','materialized lag-feature table','T','regression','rental count'),
 'D04':('OISST daily subset','scientific','spatiotemporal SST grid','operator','MHW/DHW','degC'),
 'D08':('UCI Wine Quality','general','mixed-unit continuous table','T','quality-score regression','field analysis ticks'),
 'D09':('UCI Household Power','general','raw multivariate hourly sequence','I','one-hour power prediction','field analysis ticks'),
 'D10':('UCI Beijing Air Quality','scientific','raw multistation hourly sequence','I','one-hour PM2.5 prediction','field analysis ticks'),
}


def span(xs):
    return '' if not xs else f'{min(xs):.8g} ～ {max(xs):.8g}'


def vals(rows,*keys):
    out=[]
    for r in rows:
        v=r
        for k in keys:v=v.get(k,{}) if isinstance(v,dict) else {}
        if isinstance(v,(int,float)) and not isinstance(v,bool):out.append(v)
    return out


def csvwrite(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def reason(r):
    if r['status']!='evaluated':return r['status']+': '+r.get('reason','')
    d=r['detection']
    if d.get('assessment'):return d['assessment']
    s=[]
    if not r['positive']['claim_valid']:s.append('message_incomplete_or_invalid')
    if not d['positive_accepted']:s.append('positive_not_accepted')
    if d['unmarked_correct_key_accepted']:s.append('original_correct_key_accepted')
    if not d['conditional_rate_supported']:s.append('conditional_upper_exceeds_5percent')
    if not r['budget_pass']:s.append('budget_failed')
    if not r['input_validity']['valid']:s.append('field_failed')
    return '|'.join(s) or 'registered_checks_pass; actual_use_not_judged'


def summarize_new(rows,cfg):
    groups=[]
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in rows if r['dataset']==e['id'] and r['method']==p['name']]
            ev=[r for r in rs if r['status']=='evaluated']; tasks=[r for r in rs if r['task_completed']]
            checked=[r for r in rs if 'detection' in r and 'assessment' not in r['detection']]
            fields=[]
            for j,c in enumerate(e['column_names']):
                fs=[r['physical_quality']['per_field'][j] for r in ev]
                fields.append(dict(field=c,unit=e['physical_units'][j],grid=e['physical_quantum'][j],
                    rmse=span([f['rmse'] for f in fs]),max_abs=span([f['max_abs'] for f in fs])))
            groups.append(dict(dataset=e['id'],method=p['name'],literature_id=p['literature_id'],adapter=p['adapter'],
                function=p['function'],information_bits=64 if p['function']=='message' else 0,
                original_required=p['name']=='TabularMark',budget_ticks=1,
                physical_max_abs_budget=json.dumps(dict(zip(e['column_names'],e['physical_quantum']))),
                planned_instances=3,evaluated_instances=len(ev),task_instances=len(tasks),
                status_counts=json.dumps(dict(Counter(r['status'] for r in rs))),
                field_pass=sum(r.get('input_validity',{}).get('valid',False) for r in rs),
                budget_pass=sum(r.get('budget_pass',False) for r in rs),
                detection_checked_instances=len(checked),
                positive_accepted=sum(r['detection']['positive_accepted'] for r in checked),
                detection_pass=sum(r.get('detection',{}).get('detection_checks_pass',False) for r in rs),
                false_key_families=json.dumps([r['detection']['false_families'] for r in checked]),
                false_key_upper95=json.dumps([r['detection']['conditional_rate_upper'] for r in checked]),
                input_rmse=span(vals(ev,'quality','rmse')),changed_fraction=span(vals(ev,'quality','changed_fraction')),
                input_max_abs=span(vals(ev,'quality','max_abs')),
                normalized_input_rmse=span(vals(ev,'physical_quality','training_std_normalized_rmse')),
                physical_field_quality=json.dumps(fields,ensure_ascii=False),
                side_bytes=span(vals(ev,'side_bytes')),parameter_json_bytes=span(vals(ev,'parameter_json_bytes')),
                original_array_bytes=span(vals(ev,'detector_original_array_bytes')),
                message_ber=span(vals(ev,'positive','message_ber')),
                delta_rmse=span(vals(tasks,'task','delta','rmse')),delta_mae=span(vals(tasks,'task','delta','mae')),
                delta_r2=span(vals(tasks,'task','delta','r2')),
                daily_mean_max_change=span(vals(tasks,'task','daily_target_mean_change','max_abs')),
                correlation_matrix_max_abs_change=span(vals(tasks,'task','correlation_matrix_max_abs_change')),
                lag1_correlation_change=span(vals(tasks,'task','lag1_correlation_change')),
                embedding_seconds_median=float(np.median(vals(ev,'timings_seconds','embedding'))) if ev else '',
                total_seconds_median=float(np.median([r['total_seconds'] for r in rs])),
                reasons=json.dumps(dict(Counter(reason(r) for r in rs)),ensure_ascii=False)))
    return groups


def write_report():
    cfg=panel.locked(CFG,OUT)
    records={ph:panel.read(OUT/ph/'summary.json') for ph in panel.PHASES}
    validation=records['validation'];new=summarize_new(validation,cfg)
    csvwrite(OUT/'new36_main_table.csv',new);dump(OUT/'new36_main_table.json',new)
    all_groups=[]
    for old,new_protocol in [(panel.read(OLD/'main_table.json'),False),(new,True)]:
        for g0 in old:
            g=dict(g0);name,group,structure,scenario,task,unit=META[g['dataset']]
            g.update(dataset_name=name,use_group=group,structure=structure,task_scenario=scenario,task_name=task,
                input_rmse_unit=unit,
                source_protocol='dataset-expansion-v1' if new_protocol else 'common-panel-v1',
                source_report='results/rp1_dataset_expansion_v1/report.md' if new_protocol else 'results/rp1_common_panel_v1/report.md',
                source_evidence='results/rp1_dataset_expansion_v1/validation/summary.json' if new_protocol else 'results/rp1_common_panel_v1/validation/summary.json')
            all_groups.append(g)
    csvwrite(OUT/'main_table_6datasets.csv',all_groups);dump(OUT/'main_table_6datasets.json',all_groups)
    details=[]
    for r in validation:
        d=r.get('detection',{});task=r.get('task',{})
        details.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],adapter=r['adapter'],
            function=r['function'],information_bits=r['information_bits'],status=r['status'],failed_stage=r.get('failed_stage',''),
            reason=reason(r),task_completed=r['task_completed'],input_valid=r.get('input_validity',{}).get('valid',''),
            budget_pass=r.get('budget_pass',''),precision_pass=r.get('precision_pass',''),
            positive_accepted=d.get('positive_accepted',''),detection_pass=d.get('detection_checks_pass',''),
            false_families=d.get('false_families',''),families=d.get('families',''),conditional_upper95=d.get('conditional_rate_upper',''),
            message_ber=r.get('positive',{}).get('message_ber',''),erased_bits=r.get('positive',{}).get('erased_bits',''),
            normalized_input_rmse=r.get('physical_quality',{}).get('training_std_normalized_rmse',''),
            physical_field_quality=json.dumps(r.get('physical_quality',{}).get('per_field',[]),ensure_ascii=False),
            delta_rmse=task.get('delta',{}).get('rmse',''),delta_mae=task.get('delta',{}).get('mae',''),delta_r2=task.get('delta',{}).get('r2',''),
            daily_mean_max_change=task.get('daily_target_mean_change',{}).get('max_abs',''),
            correlation_change=task.get('correlation_matrix_max_abs_change',''),lag1_change=task.get('lag1_correlation_change',''),
            side_bytes=r.get('side_bytes',''),original_array_bytes=r.get('detector_original_array_bytes',''),
            parameter_json_bytes=r.get('parameter_json_bytes',''),key_sha256=r['key_sha256'],message_hex=r['message_hex'],folder=r['folder']))
    csvwrite(OUT/'all_new_configurations.csv',details)
    inventory=[]
    old_cfg=panel.read(ROOT/'configs/rp1/common_panel_v1/protocol.json')
    for e in old_cfg['datasets']+cfg['datasets']:
        name,group,structure,scenario,task,unit=META[e['id']]
        if e['id'] in ['D08','D09','D10']:
            prep=panel.read(OUT/'preparation'/f"{e['id']}.json")
            baseline=panel.read(OUT/'preflight'/f"{e['id']}_baseline.json")
            source_rows=prep.get('raw_rows',prep.get('raw_minute_rows',prep.get('raw_all_year_rows')))
            selection=prep['selection'];shape=prep['prepared_shape'];targets=baseline['scoring_targets']
        else:
            audit=next(r for r in panel.read(OLD/'preflight/data_audit.json') if r['dataset']==e['id'])
            shape=audit['shape'];targets=audit.get('task_test_rows','32cells,2014 common dates')
            source_rows={'D01':30000,'D03':17379,'D04':'existing daily subset'}[e['id']]
            selection={'D01':'all UCI source rows, grouped split','D03':'valid exact-lag derived rows with embargo',
                'D04':'existing32cells x457days,24validation cells'}[e['id']]
        inventory.append(dict(dataset=e['id'],name=name,use_group=group,structure=structure,task=task,scenario=scenario,
            source_rows=source_rows,prepared_shape=json.dumps(shape),selection=selection,scoring_targets=targets,
            methods_registered_on_dataset=12,status='comparison_complete_including_incompatible_and_failed_records'))
    csvwrite(OUT/'dataset_inventory.csv',inventory)
    counts={ph:dict(Counter(r['status'] for r in rs)) for ph,rs in records.items()}
    replay=panel.read(OUT/'verification.json') if (OUT/'verification.json').exists() else {}
    lines=['# RP1首批数据集扩展：6数据集、12方法统一主表','',
        '## Material Passport','',
        '- 日期：2026-10-22（Asia/Shanghai）；授权：首批数据集扩展实验；academic-research-suite，执行与描述性评价。',
        '- [唯一协议](../../docs/RP1_Dataset_Expansion_Protocol_v1.md)、[冻结配置](../../configs/rp1/dataset_expansion_v1/protocol.json)、[执行锁](execution_lock.json)。',
        '- 新三数据集实际运行；原三数据集沿用已冻结结果，每行登记来源协议。未登记用户已阅读。','',
        '复核状态：'+('252项记录及全部检测／任务结果重放一致。' if replay.get('verified') else '实验已完成，完整重放进行中；尚未完成交付验收。'),'',
        '## 完成范围','',
        f'累计6个真实数据来源、12项方法、72个组合均登记。新增3数据集的36项开发、108项校准和108项验证共252项：{counts}。新增验证中'+str(sum(r['task_completed'] for r in validation))+'份成品完成任务评价。检测失败继续评分，不兼容与数值错误不伪造结果。',
        '主表：[72组合CSV](main_table_6datasets.csv)、[机器可读主表](main_table_6datasets.json)；新增：[36组合CSV](new36_main_table.csv)、[108项逐重复记录](all_new_configurations.csv)。本轮没有增加方法数，接口覆盖仍为12/33，剩余21项待接入。','',
        '## 新数据与任务基线','',
        '| 数据 | 进入实验的记录×字段 | 无水印任务基线RMSE | 共同评分目标数 | 场景 |',
        '|---|---|---|---|---|']
    for e in cfg['datasets']:
        a=panel.read(OUT/'preparation'/f"{e['id']}.json");b=panel.read(OUT/'preflight'/f"{e['id']}_baseline.json")
        unit='质量分' if e['id']=='D08' else 'kW' if e['id']=='D09' else 'ug/m3'
        lines.append(f"| {e['id']} {e['name']} | {a['prepared_shape'][0]}×{a['prepared_shape'][1]} | {b['metrics']['rmse']:.8g} {unit} | {b['scoring_targets']} | {e['task']['scenario']} |")
    lines+=['',
        'D08包含官方红白两个文件，作为一个数据集家族；量化后重复预测输入按组划分。D09读取完整2075259条分钟源记录，仅取全部来源年份的整点原始分钟值，保留34152条完整记录；一个家庭，不是多家庭。D10读取完整420768条源记录，选2015全年12站点105120条候选，排除5224条数值缺失后保留99896条。不能将这些子集写成全量数据实验。',
        '完整范围对照见[6数据集清单](dataset_inventory.csv)。通用／科学按本benchmark的用途分组；Power用于运营预测、Air用于环境预测，不将来源机构的领域标签当作互斥数据分类。',
        '来源：[UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)、[UCI Household Power](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)、[UCI Beijing Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)。官方来源、许可、成员、字节和哈希见各raw目录download.json。','',
        'T表示在水印训练数据上重新拟合相同模型，并用原始测试数据评分；I表示同一固定模型读取水印后的历史观测，目标始终为独立原始参考。新两序列都是下一小时滚动预测，使用1／2／3／24／48／168小时前的全部数值字段及已知日历／实体上下文；不是多步递推预测。',
        '每个输入来自成品中的唯一物理记录，同一时刻在多个窗口中始终一致。目标与全部滞后必须属于同一实体与划分，缺口不压缩、不插值。旧D03仍是派生特征表，不能与新原始序列协议混同。','',
        '## 六数据集检测主表','',
        '数字为3份验证成品通过全部登记检测条件的次数；包括正确密钥正例、正确密钥原始对照和错误密钥组条件上界，消息另需64位完整恢复。存在性方法不宣称64位容量。','',
        '| 方法 | 功能 | 信用卡 | 单车 | OISST | Wine | Power | Air |','|---|---|---|---|---|---|---|---|']
    dids=['D01','D03','D04','D08','D09','D10']
    for name in panel.METHOD_NAMES:
        gs=[next(g for g in all_groups if g['dataset']==did and g['method']==name) for did in dids]
        cells=[]
        for g in gs:
            if not g['evaluated_instances']:cells.append('实现不兼容' if 'incompatible' in g['status_counts'] else g['status_counts'])
            elif not g['detection_checked_instances']:cells.append('校准不可用')
            else:cells.append(f"{g['detection_pass']}/3")
        lines.append('| '+name+' | '+('存在性' if gs[0]['function']=='presence' else '64位消息')+' | '+' | '.join(cells)+' |')
    lines+=['',
        'TabularMark需要对齐的数值Original；其他方法仍可能需要配对、峰位、恢复辅助信息或T_star。完整字节、消息BER、每次错误密钥计数及上界在主表。HGW保留当前SST实现限制，新增三数据集均不强行接入；Shehab的Wine开发容量不足明确保留，不阻止预先固定配置在较大校准／训练集合上评测。','',
        '## 新增数据的用途影响','',
        '| 数据 | 方法 | 字段／预算通过 | 归一化输入RMSE | Δ任务RMSE | Δ任务MAE |',
        '|---|---|---|---|---|---|']
    for g in new:
        valid=f"{g['field_pass']}/{g['evaluated_instances']}；{g['budget_pass']}/{g['evaluated_instances']}" if g['evaluated_instances'] else '无成品'
        lines.append(f"| {g['dataset']} | {g['method']} | {valid} | {g['normalized_input_rmse'] or '—'} | {g['delta_rmse'] or '—'} | {g['delta_mae'] or '—'} |")
    lines+=['',
        '归一化输入误差以未修改训练数据的逐字段标准差为尺度；原单位逐字段RMSE、最大变化和修改密度保留在CSV/JSON，不混合不同单位。Δ任务误差=水印成品−量化无水印基线，负值只表示当前划分下误差下降，不代表统计或实际改善。三次范围是最小—最大，不是置信区间。',
        'Air另报告完整站点日的PM2.5日均变化、逐小时自相关变化和跨变量相关矩阵变化；Power报告24个整点分钟样本的均值与时间结构，不冒充全日分钟功率均值。它们是连续量诊断，不是领域可用性标准或空气质量等级判定。','',
        '## 无水印量化对照','',
        '| 数据 | 量化造成的实际变化 | 原始基线RMSE | 量化无水印RMSE |','|---|---|---|---|']
    for e in cfg['datasets']:
        a=panel.read(OUT/'preparation'/f"{e['id']}.json");b=panel.read(OUT/'preflight'/f"{e['id']}_baseline.json")
        changed='；'.join(f"{p['field']}：{p['changed']}值，最大{p['max_abs']:.7g}" for p in a['preprocessing'] if p['changed']) or '无超出1e-10的数值变化'
        lines.append(f"| {e['id']} | {changed} | {b['raw_before_quantization']['rmse']:.10g} | {b['metrics']['rmse']:.10g} |")
    lines+=['',
        '新数据的字段分析网格与最大修改上限逐项登记，均为工程条件。Wine中酒精循环小数和Air中少数半刻度观测经明确舍入，原始源文件不改写。所有算法在同一量化对照上比较，预处理影响与水印影响分开。','',
        '## 简要状态与比较边界','',
        '| 数据 | 方法 | 状态或未通过原因 |','|---|---|---|']
    for g in new:
        lines.append(f"| {g['dataset']} | {g['method']} | "+'; '.join(f'{k} ×{v}' for k,v in json.loads(g['reasons']).items())+' |')
    lines+=['',
        '本轮以覆盖扩展为目标，失败保持简要可追踪状态，不为调成功替换主配置。参数在全部阶段前固定；消息方法64信息位，5项存在性方法单列。每数据所有方法共享支持、逐字段精度和一刻度最大上限，实际失真与侧信息不同。三次校准各99组错误密钥，阈值整体冻结后验证；每次验证199组。',
        '199组零误接受的一侧95%上界约1.49%，只对固定成品及伪随机错误密钥模型成立，不是跨数据总体FPR或全部方法同时保证；同一密钥族跨方法调用相关。三次正例不等于独立数据集。原三数据集和新三数据集使用不同密钥批次，统一列出来源协议，不声称六个数据集共享同一随机实现。',
        '检测通过、字段和预算合格、任务保持分别展示。没有实际用途容差，不给出笼统科学可用／不可用标签。各模型仅为本地可复算Ridge/逻辑回归或固定科学算子，不代表该任务最优模型；数据来源、子集、场景、单位不同，不能平均成总体排名。','',
        'CSV另含嵌入与完整执行时间中位数；这些计时来自共享服务器并行进程，仅作成本记录，不作严格速度排名。参数JSON还含嵌入约束，辅助JSON不是最小信息编码；本轮未测量单方法独占峰值内存。','',
        '## 交付证据','',
        '- [72组合主表](main_table_6datasets.csv)、[新36组合](new36_main_table.csv)、[新108项逐重复](all_new_configurations.csv)。',
        '- [数据清单与实际范围](dataset_inventory.csv)、[方法兼容性矩阵](compatibility_6datasets.csv)。',
        '- [完整复算](verification.json)、[测试日志](tests.log)、[阈值锁](threshold_lock.json)。',
        '- [输入／源码锁](execution_lock.json)、[旧实验保留核查](preservation.json)、[解释范围审查](interpretation_audit.json)。',
        '- [交付验收](delivery_validation.json)、[最终哈希核查](final_audit.json)。',
        '- [原三数据集报告](../rp1_common_panel_v1/report.md)保持不变。',
        '- EuroSAT与PDEBench继续并列候选，未新增其正式实验；余下21项方法和攻击／参数曲线尚未完成。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'coverage_status.json',dict(registered_methods=33,connected_methods=12,remaining_methods=21,
        datasets_with_comparison=6,combinations=72,new_combinations=36,new_planned_records=252,
        new_validation_task_artifacts=sum(r['task_completed'] for r in validation),
        scientific_additions=['D10'],scientific_candidates_retained=['D06','D07']))
    print(json.dumps(dict(all_groups=len(all_groups),new_groups=len(new),new_task_artifacts=sum(r['task_completed'] for r in validation))),flush=True)


if __name__=='__main__':write_report()
