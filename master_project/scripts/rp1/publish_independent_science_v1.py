"""Summarize verified input-transfer evidence and append it to the current main table."""
from pathlib import Path
from collections import defaultdict
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import independent_science_v1 as r


def interval(values):return [float(min(values)),float(max(values))]


def aggregate(records):
    return dict(repeats=len(records),detection_pass=sum(x['detection']['detection_checks_pass'] for x in records),
        full_message_recovered=sum(bool(x['positive'].get('payload_match')) for x in records),
        field_check_pass=sum(x['field_constraints_pass'] for x in records),budget_check_pass=sum(x['budget_pass'] for x in records),
        watermark_nrmse_range=interval([x['watermark_nrmse'] for x in records]),
        side_bytes_range=interval([x['side_bytes'] for x in records]),information_bits=64,original_required=False,
        full_primary_degradation_range=interval([x['scopes']['full']['changes']['watermark']['primary_degradation'] for x in records]),
        affected_primary_degradation_range=interval([x['scopes']['affected']['changes']['watermark']['primary_degradation'] for x in records]),
        full_output_change_rmse_range=interval([x['scopes']['full']['changes']['watermark']['output_rmse'] for x in records]),
        full_primary_no_degradation=sum(x['scopes']['full']['changes']['watermark']['primary_no_degradation'] for x in records),
        affected_primary_no_degradation=sum(x['scopes']['affected']['changes']['watermark']['primary_no_degradation'] for x in records),
        task_label_changes_range=interval([x['scopes']['full']['changes']['watermark'].get('label_changes',0) for x in records]) if records[0]['dataset']=='D23' else None,
        measured_embed_and_save_seconds=float(sum(x['embed_and_save_seconds'] for x in records)),
        measured_detection_with_nulls_seconds=float(sum(x['detector_with_nulls_seconds'] for x in records)),
        measured_task_seconds=float(sum(x['task_seconds'] for x in records)))


def main():
    check=r.read(r.OUT/'verification.json');assert check['passed']
    r.check_runtime()
    for p,h in check['output_sha256'].items():assert r.sha(ROOT/p)==h,p
    details=r.read(r.OUT/'details.json');assert len(details)==120
    old=r.read(ROOT/'results/rp1_use_impact_v1/details.json')
    grouped,perblock=defaultdict(list),defaultdict(list)
    for rec in details:
        grouped[(rec['dataset'],rec['method'])].append(rec)
        perblock[(rec['dataset'],rec['block'],rec['method'])].append(rec)
    blockrows=[]
    for (did,block,method),rs in sorted(perblock.items()):
        blockrows.append(dict(dataset=did,block=block,method=method,**aggregate(rs),support_samples=rs[0]['support_samples'],
            full_scored_samples=rs[0]['full_scored_samples'],frozen_threshold=rs[0]['detection']['threshold'],
            primary_metric='macro_f1' if did=='D23' else 'rmse',positive_credentials='historical r0/r1/r2 reused',
            records=[r.prep.rel(r.OUT/'execution'/did/block/method/f"r{x['repeat']}"/'record.json') for x in rs]))
    methodrows=[]
    for (did,method),rs in sorted(grouped.items()):
        hist=[x for x in old if (x['dataset'],x['method'])==(did,method)]
        bs=[x for x in blockrows if (x['dataset'],x['method'])==(did,method)]
        hp=sum(x['detection_pass'] for x in hist);np_=sum(x['detection']['detection_checks_pass'] for x in rs)
        pattern=('all_previous_and_new_checks_pass' if hp==3 and np_==len(rs) else
                 'new_input_detection_failures' if hp==3 else
                 'prior_failure_reappears' if np_<len(rs) else 'prior_failure_not_seen_on_new_blocks')
        methodrows.append(dict(dataset=did,dataset_name=r.u.NAMES[did],method=method,new_blocks=len(bs),
            old_detection_pass=hp,old_repeats=3,old_full_primary_degradation_range=interval([x['scopes']['full']['watermark_primary_degradation'] for x in hist]),
            old_affected_primary_degradation_range=interval([x['scopes']['affected']['watermark_primary_degradation'] for x in hist]),
            new_all3_detection_blocks=sum(x['detection_pass']==3 for x in bs),new_block_detection_passes={x['block']:x['detection_pass'] for x in bs},
            detection_transfer_pattern=pattern,**aggregate(rs),primary_metric='macro_f1' if did=='D23' else 'rmse',
            primary_unit={'D07':'source velocity units','D18':'K','D23':'F1 absolute units'}[did],
            block_summary=bs,scope='Observed ranges across disjoint input blocks; keys are paired repeats, not independent data.'))
    baseline=[];trajectories=[]
    for p in r.paths():
        did,block=p.parent.parent.name,p.parent.name
        b=r.read(r.OUT/'controls'/did/block/'record.json');key='macro_f1' if did=='D23' else 'rmse'
        baseline.append(dict(dataset=did,block=block,rows=b['scored_samples'],embedding_support=b['support_samples'],
            raw_primary=b['raw'][key],represented_primary=b['represented'][key],simple_primary=b['simple'][key],
            simple_reference=b['simple_name'],primary_metric=key,
            exceeds_simple_reference=b['raw'][key]>b['simple'][key] if did=='D23' else b['raw'][key]<b['simple'][key],
            raw_class_recall=b['raw'].get('recall'),raw_zero_recall_classes=b['raw'].get('zero_recall_classes'),
            record=r.prep.rel(r.OUT/'controls'/did/block/'record.json')))
    for rec in details:
        if rec['dataset']!='D07':continue
        names=r.block('D07',rec['block'])['row_ids'];ms=rec['scopes']['full']['metrics']
        for i,name in enumerate(names):
            trajectories.append(dict(source_file=rec['block'],trajectory=str(name),method=rec['method'],repeat=rec['repeat'],
                raw_rmse=ms['raw']['per_record_rmse'][i],represented_rmse=ms['represented']['per_record_rmse'][i],
                watermarked_rmse=ms['watermarked']['per_record_rmse'][i],
                watermark_rmse_increase=ms['watermarked']['per_record_rmse'][i]-ms['represented']['per_record_rmse'][i]))
    r.u.csvwrite(r.REPORT/'block_comparison.csv',blockrows)
    r.u.csvwrite(r.REPORT/'method_comparison.csv',methodrows)
    r.u.csvwrite(r.REPORT/'baseline_validation.csv',baseline)
    r.u.csvwrite(r.REPORT/'pde_trajectory_results.csv',trajectories)
    source=ROOT/'reports/rp1_task_model_validation_v1/use_impact_main_table_with_task_models.csv'
    source_rows=r.u.csvread(source);lookup={(x['dataset'],x['method']):x for x in methodrows};merged=[]
    for row in source_rows:
        out=row.copy();item=lookup.get((row['dataset'],row['method']))
        out['independent_input_status']='validated_including_failures' if item else 'not_in_this_batch'
        if item:
            for key in ('new_blocks','repeats','detection_pass','full_message_recovered','new_block_detection_passes',
                        'detection_transfer_pattern','full_primary_degradation_range','affected_primary_degradation_range',
                        'watermark_nrmse_range','side_bytes_range','field_check_pass','budget_check_pass'):
                out['independent_'+key]=item[key]
            out['independent_report']='reports/rp1_independent_science_v1/report.md'
        merged.append(out)
    mainpath=r.REPORT/'use_impact_main_table_with_independent_inputs.csv';r.u.csvwrite(mainpath,merged)
    reread=r.u.csvread(mainpath)
    assert len(reread)==len(source_rows)==651
    assert all(all(row[k]==before[k] for k in before) for row,before in zip(reread,source_rows))
    assert sum(x['independent_input_status']=='validated_including_failures' for x in reread)==12
    summary=dict(completed=r.prep.stamp(),dataset_sources_unchanged=21,existing_method_dataset_pairs_unchanged=422,
        datasets_validated=3,method_dataset_configurations=12,new_data_blocks=10,new_validation_records=120,
        new_unique_inputs=check['unique_new_records'],new_embeddings=120,new_task_training=0,new_detector_calibration=0,
        new_robustness=0,new_zero_watermark_runs=0,negative_families_per_artifact=199,negative_detector_calls=47760,
        serialization_recovery_records=30,additional_negative_detector_calls_for_record_recovery=11940,
        detection_all_new_repeats_pass_pairs=sum(x['detection_pass']==x['repeats'] for x in methodrows),
        detection_transfer_patterns={p:sum(x['detection_transfer_pattern']==p for x in methodrows) for p in sorted({x['detection_transfer_pattern'] for x in methodrows})},
        field_checks_pass=sum(x['field_constraints_pass'] for x in details),budget_checks_pass=sum(x['budget_pass'] for x in details),
        baseline_better_than_simple_blocks=sum(x['exceeds_simple_reference'] for x in baseline),
        source_main_table=r.prep.rel(source),source_main_table_sha256=r.sha(source),current_main_table=r.prep.rel(mainpath))
    findings=[]
    for did in ('D07','D18','D23'):
        subset=[x for x in methodrows if x['dataset']==did]
        stable=[x['method'] for x in subset if x['detection_pass']==x['repeats']]
        failures=[f"{x['method']} {x['detection_pass']}/{x['repeats']}" for x in subset if x['detection_pass']<x['repeats']]
        task=[x for x in baseline if x['dataset']==did]
        finding=dict(dataset=did,all_new_detection_checks_pass=stable,other_detection_results=failures,
            original_task_primary_range=interval([x['raw_primary'] for x in task]),
            maximum_observed_primary_degradation=max(x['full_primary_degradation_range'][1] for x in subset),
            maximum_observed_output_change_rmse=max(x['full_output_change_rmse_range'][1] for x in subset))
        if did=='D23':finding['maximum_label_changes_per_artifact']=max(x['task_label_changes_range'][1] for x in subset)
        findings.append(finding)
    summary['dataset_findings']=findings
    r.write(r.OUT/'summary.json',summary)
    lines=['# 代表配置在新增科学数据上的独立输入验证', '',
        '**已完成：3个既有科学数据源、12个代表配置、10个新增数据批次、120份新水印成品的检测与任务评价。** 原有21数据集、422个已评价组合的覆盖计数不增加。', '',
        '| 数据集 | 新增输入 | 与历史输入的隔离 | 任务 |', '|---|---|---|---|',
        '| PDEBench | 4个新源文件，每文件4条轨迹，共16条 | 原文件0–3；新文件4–7；均取第100–107帧 | 原固定rank-8 POD在共同未观测位置重建 |',
        '| ERA5 | 2019、2020、2021年各162个窗口，共486个 | 原2014–2018；新窗口及目标时间戳均不重叠 | 固定模型预测下一个6小时的16点气温 |',
        '| HIGGS | 原始行100000–144999中44,980条唯一记录 | 排除17条历史重复、2条批内重复、1条跨新批次重复 | 固定模型进行信号/背景分类 |', '',
        'PDEBench验证证据由原4条轨迹补充为合计20条，但新结果与旧结果分列。ERA5沿用原空间区域，支持新时间段结论，不支持新区域结论。HIGGS按连续源行取样，不冒充官方末50万条测试集或随机总体样本。', '',
        '## 本轮直接发现', '']
    for finding in findings:
        unit={'D07':'源速度单位的RMSE增量','D18':'K的RMSE增量','D23':'F1绝对值下降'}[finding['dataset']]
        lines.append(f"- {r.u.NAMES[finding['dataset']]}：{', '.join(finding['all_new_detection_checks_pass']) or '无配置'}在全部新记录上通过检测；其余结果为{'；'.join(finding['other_detection_results']) or '无'}。完整范围最大观察到的主指标退化为{finding['maximum_observed_primary_degradation']:.6g}（{unit}）。")
    lines += ['',
        '检测成功与用途保持必须同时阅读。尤其是原始任务难度会随新增数据改变：PDE新文件4的原始重建RMSE为0.2265，而旧验证数据约为0.1486。这是水印加入前已存在的差异，因此主表使用同一批数据上的配对变化，不能直接把新旧绝对任务分数之差归因于水印。任务误差增量较小也不等于预测输出完全不变，输出变化另列。', '',
        '## 冻结条件与公平比较', '',
        '- 四项方法为QIM、NSHGW、HGW、Sion；均为64位消息、无需原始参考数据，属于各数据集已有同条件比较组。Sion保留历史失败，未按新数据成绩筛方法。',
        '- 任务模型、训练集表示尺度、允许修改范围、10 ticks/原训练标准差1%预算、历史检测阈值和算法参数保持不变；未重新训练、调参或校准。各方法实际改变量和侧信息大小作为结果保留。',
        '- 每个新批次复用该方法原有r0/r1/r2的密钥与消息。错误密钥使用预先固定的新种子，每份成品199组、每组检查未水印/水印两种输入。检测通过与完整消息恢复分别统计。',
        '- 每批允许嵌入的记录数与历史相同：PDE4条轨迹、ERA5 162个窗口、HIGGS 1,927条。HIGGS完整评分每批14,992–14,995条，少于旧15,000条的部分来自评分前去重；局部评分分母仍为1,927。',
        '- 原始、表示后未嵌入、水印三个对照分别评价；保存表示影响、水印影响、总影响，完整与受影响范围分列。PDE固定75%未观测评分位置；HIGGS四个b-tag字段和标签不修改。', '',
        '## 新输入上的原始任务能力', '',
        '| 数据集／批次 | 评分记录 | 原始任务主指标 | 简单参照 | 优于该参照 |', '|---|---:|---:|---:|---|']
    for b in baseline:lines.append(f"| {b['dataset']}/{b['block']} | {b['rows']} | {b['primary_metric']}={b['raw_primary']:.6f} | {b['simple_primary']:.6f} | {'是' if b['exceeds_simple_reference'] else '否'} |")
    lines += ['', 'PDE参照为训练均值场，ERA5为末次观测温度，HIGGS为训练多数类。超过简单参照不等于领域最佳模型，也不自动证明所有用途有效。HIGGS仅沿用原线性分类模型，其表达能力限制仍然存在。', '',
        '## 12个配置的检测与任务联合结果', '',
        '任务变化为“水印相对表示后未嵌入”的主指标退化，正数表示下降，负数表示改善。PDE使用源速度单位的RMSE增量，ERA5使用K，HIGGS使用F1百分点。区间是本批实际最小/最大值，不是置信区间。', '',
        '| 数据集 | 方法 | 旧检测通过/3 | 新检测通过/记录数 | 新完整消息恢复 | 完整范围主指标退化区间 | 受影响范围退化区间 |',
        '|---|---|---:|---:|---:|---|---|']
    for m in methodrows:
        scale=100 if m['dataset']=='D23' else 1
        fmt=lambda v:'['+', '.join(f'{a*scale:.6g}' for a in v)+']'
        lines.append(f"| {m['dataset']} | {m['method']} | {m['old_detection_pass']}/3 | {m['detection_pass']}/{m['repeats']} | {m['full_message_recovered']}/{m['repeats']} | {fmt(m['full_primary_degradation_range'])} | {fmt(m['affected_primary_degradation_range'])} |")
    lines += ['',f"全部120份记录中，字段检查通过{summary['field_checks_pass']}份，预算检查通过{summary['budget_checks_pass']}份。{summary['detection_all_new_repeats_pass_pairs']}/12个配置在其所有新批次、所有记录上通过已登记检测检查；失败记录完整保留。", '',
        '逐批次的检测通过数如下；每个单元分母为3个原有密钥。不能将这些重复当成3个新增数据样本。', '',
        '| 数据集 | 方法 | 各新批次检测通过数 | 观察分类 |','|---|---|---|---|']
    labels={'all_previous_and_new_checks_pass':'旧、新批次均通过','new_input_detection_failures':'新输入出现检测失败',
            'prior_failure_reappears':'历史失败在新输入中仍出现','prior_failure_not_seen_on_new_blocks':'本批未再观察到历史失败'}
    for m in methodrows:lines.append(f"| {m['dataset']} | {m['method']} | {'；'.join(k+': '+str(v)+'/3' for k,v in m['new_block_detection_passes'].items())} | {labels[m['detection_transfer_pattern']]} |")
    lines += ['', '## 可以支持的结论与剩余边界', '',
        '本批直接检验固定配置从旧输入迁移到预先选定新输入后的检测与用途影响。读者可以在同一批次内比较四项方法，并查看某配置的结果是否随源文件、年份或记录批次变化。检测、完整消息、数据约束和任务变化不是同一个判定；任务分数略有改变也不自动代表不可用。', '',
        '- “独立”指未参与此前训练、开发、校准或评价的输入身份/时间范围，不代表所有样本独立同分布。PDE按4个源文件、ERA5按3年、HIGGS按3个源行批次报告；帧、格点和密钥不作为独立样本计数。',
        '- 检测负例得到的是固定成品上的条件错误密钥证据。保留单项95%上界，不把120份记录合并为全数据总体误报率或同时保证。',
        '- 三组正例凭据与历史配对复用，未探索全部密钥、消息或参数空间。四项方法根据既有机制与结果选定，属于代表配置确认，不是全方法无偏排名。',
        '- 模型没有重训。本批覆盖固定推理/重建用途；不推论水印训练数据的学习效果、PDE长期数值推进稳定性、气象业务预报或全部粒子物理任务。',
        '- 未新增实际用途容差；所有任务变化是条件化测量。Gas的任务基线限制不因本批完成而被解除。', '',
        '## 数据预检、复核与复算', '',
        '准备阶段守卫发现原计划默认PDE帧索引与历史帧不一致，以及HIGGS重复输入；在任何新任务评分前冻结补充记录，改为历史第100–107帧并按源顺序去重。未根据检测或任务成绩替换记录。原设计与修订链均保存。', '',
        '源文件均来自既有官方数据源。PDE按HTTP范围读取，保留所用字节的SHA256；未下载完整HDF5，也未核验完整源文件MD5。HIGGS流式读取并核对旧10万行前缀字节哈希；未下载完整1100万行文件。ERA5保留官方Zarr来源、许可、子集及分块哈希。', '',
        '执行中修复QIM能力元数据集合类型无法写入JSON的问题：30份已有成品、预测和侧信息共90个文件逐字节保留，仅重算未保存的检测记录，追加11,940次负例检测；没有重新嵌入。修复后的计时只覆盖恢复阶段，原失败写入阶段耗时没有完整保存，不用于全批次效率排名。另清理139个未被任何正式来源记录引用的下载缓存块，回收139MiB；所有所需源字节保留。', '',
        f"复核通过：{check['counts']['artifacts']}份任务预测重放、{check['counts']['independent_metric_checks']}组独立指标复算、{check['counts']['paired_change_checks']}组配对变化检查；全部正例和未水印检测重放，另重放每成品固定3组错误密钥（共{check['counts']['sampled_wrong_key_detection_replays']}次）。所有199组负例的判定统计均重新计算，但没有声称全部负例检测再次执行。", '',
        '- [12配置主表](method_comparison.csv) · [40条逐批次比较](block_comparison.csv) · [新输入原始任务](baseline_validation.csv)。',
        '- [192条PDE逐轨迹任务结果](pde_trajectory_results.csv) · [651行当前用途主表](use_impact_main_table_with_independent_inputs.csv)。',
        '- [冻结设计](../../configs/rp1/independent_science_v1/design.json) · [评分前准备修订](../../results/rp1_independent_science_v1/preparation_addendum.json) · [运行协议](../../results/rp1_independent_science_v1/runtime_protocol.json)。',
        '- [记录序列化修复与成品保留证据](../../results/rp1_independent_science_v1/serialization_addendum.json) · [本轮未引用缓存清理记录](../../results/rp1_independent_science_v1/cache_cleanup.json)。',
        '- [独立复核记录](../../results/rp1_independent_science_v1/verification.json) · [统计](../../results/rp1_independent_science_v1/summary.json) · [交付检查](../../results/rp1_independent_science_v1/delivery_check.json)。', '',
        '执行入口：准备使用`prepare_independent_science_v1.py freeze|era5`及`prepare_independent_science_v1_addendum.py pde|higgs`，正式执行使用`independent_science_v1.py freeze|run`；QIM已保存文件的记录恢复使用`repair_independent_science_serialization_v1.py`。复核和发布分别使用`review_independent_science_v1.py`、`publish_independent_science_v1.py`。使用项目`.venv/bin/python`与`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。已有结果按哈希恢复，不覆盖历史模型或实验。', '',
        '## Material Passport', '', '模式：run + validate；本地代码执行、官方数值数据与冻结历史配置。未进行模型训练、阈值重校准、鲁棒性扩展或零水印实验。计时按本机实际执行阶段记录，不能据此进行跨硬件效率排名。没有统计显著性、总体可用性或领域认证声明。', '']
    (r.REPORT/'report.md').write_text('\n'.join(lines))
    docs=[ROOT/'CURRENT.md']+[ROOT/'docs'/name for name in ['RP1_Benchmark_Overview_Current.md','RP1_Applicability_Conditions_Current.md','RP1_Evaluation_Design_v1.md','RP1_Benchmark_Master_Plan.md']]
    for doc in docs:
        text=doc.read_text();text=re.sub(r'\n<!-- independent-science-v1 -->.*?<!-- /independent-science-v1 -->\n','\n',text,flags=re.S)
        title,body=text.split('\n',1);prefix='' if doc.name=='CURRENT.md' else '../';base=prefix+'reports/rp1_independent_science_v1/'
        banner=f'''
<!-- independent-science-v1 -->
**当前更新：代表配置在新增科学数据上的验证完成。** PDEBench新增16条轨迹，ERA5新增2019–2021年486个窗口，HIGGS新增44,980条去重记录；四项64位方法共12配置、10个新数据批次、120份验证成品。

沿用原任务模型、表示尺度、预算、算法参数、检测阈值和三组正例凭据；未训练或重新校准。{summary['detection_all_new_repeats_pass_pairs']}/12配置在其全部新批次记录上通过检测检查，任务变化与消息恢复分列。原21数据源、422个已评价组合计数不变；独立于旧输入不等于样本独立同分布。

[完整报告]({base}report.md) · [12配置主表]({base}method_comparison.csv) · [40条逐批次比较]({base}block_comparison.csv) · [651行当前用途主表]({base}use_impact_main_table_with_independent_inputs.csv)

下方保留历史批次；当前总表在旧字段之外增加12行的`independent_`证据，原Shuttle/Gas补充模型结果保留。
<!-- /independent-science-v1 -->
'''
        doc.write_text(title+'\n'+banner+body)
    scopepath=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json';scope=r.read(scopepath)
    scope.update(independent_science_evidence=r.prep.rel(r.REPORT/'report.md'),independent_science_comparison=r.prep.rel(r.REPORT/'method_comparison.csv'),
        independent_science_protocol=r.prep.rel(r.OUT/'runtime_protocol.json'),use_impact_current_table=r.prep.rel(mainpath))
    r.write(scopepath,scope)
    r.write(r.OUT/'delivery_check.json',dict(passed=False,status='checking'))
    links=0
    for doc in docs+[r.REPORT/'report.md']:
        text=doc.read_text()
        if doc in docs:text=text.split('<!-- independent-science-v1 -->')[1].split('<!-- /independent-science-v1 -->')[0]
        for dest in re.findall(r'\]\(([^)]+)\)',text):
            if dest.startswith(('http:','https:','#')):continue
            assert (doc.parent/dest).exists(),(doc,dest);links+=1
    files=docs+[scopepath,Path(__file__),r.OUT/'summary.json']+list(r.REPORT.iterdir())
    r.write(r.OUT/'delivery_check.json',dict(passed=True,checked=r.prep.stamp(),local_links_checked=links,
        main_rows=651,independent_supplement_rows=12,all_historical_main_table_cells_preserved=True,
        verification_sha256=r.sha(r.OUT/'verification.json'),artifact_sha256={r.prep.rel(p):r.sha(p) for p in files if p.is_file()}))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
