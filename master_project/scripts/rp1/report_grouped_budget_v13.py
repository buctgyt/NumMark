#!/usr/bin/env python3
"""Derive every table from saved native candidates and frozen selection."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import grouped_budget_v13 as g


def constraint_status(r):
    if r['invalid_range'] or r['uncertainty_violations']:return 'not_met'
    if r['missing_uncertainty_modified']:return 'insufficient'
    return 'met'


def effective_rows(out,groups):
    supplement=out/'weekly2022_uncertainty';info=g.read(supplement/'summary.json')
    assert g.sha(supplement/'effective_constraints.json')==info['effective_constraints_sha256']
    lookup={(r['point'],r['repeat']):r for r in g.read(supplement/'effective_constraints.json')}
    rows=[]
    for f in sorted((out/'runs').glob('*/*/r*/metrics.json')):
        r=g.read(f);r['artifact_path']=str(f.parent.relative_to(g.ROOT));access=groups[r['method']]
        for k in ('observed_gate','input_constraints_met','missing_uncertainty_modified','uncertainty_violations'):r['initial_'+k]=r[k]
        r['constraint_evidence']='initial frozen evaluation'
        if r['dataset']=='weekly_2022':
            e=lookup[(r['point'],r['repeat'])];assert g.sha(f)==e['original_metrics_sha256']
            for k in ('observed_gate','input_constraints_met','missing_uncertainty_modified','uncertainty_violations'):r[k]=e[k]
            r['constraint_evidence']='post-evaluation official supplement; frozen initial values retained'
        r['constraint_status']=constraint_status(r)
        side=g.read(f.parent/'side.json');meta=g.read(f.parent/'metadata.json')
        model=Path(side['model_path']) if 'model_path' in side else None
        fit=g.a12.OUT/'development/medical_cp'/r['branch']/'fit.json' if r['method']==g.a12.MEDICAL else None
        cells=932*(366 if r['dataset'] in ('daily_2020','daily_2024') else 365) if r['branch']=='daily' else 44219*52
        r.update(shared_model_bytes=model.stat().st_size if model else 0,shared_model_path=str(model.relative_to(g.ROOT)) if model else '',
                 shared_model_sha256=g.sha(model) if model else '',embedding_fit_bytes=fit.stat().st_size if fit else 0,
                 embedding_fit_path=str(fit.relative_to(g.ROOT)) if fit else '',embedding_fit_sha256=g.sha(fit) if fit else '',
                 Original_native_bytes=2*cells if r['method']=='TabularMark' else 0,Original_decoded_bytes=8*cells if r['method']=='TabularMark' else 0,
                 label_access_stage=access['label_access_stage'],negative_control_kind=access['negative_control_kind'],
                 secret_ownership_key=r['method'] not in (g.a12.PHYSICS,'ST-Mark'),independent_message_choices=1 if r['method']==g.a12.PHYSICS else None)
        assert r['shared_model_bytes']==meta['diagnostics'].get('model_bytes',0)
        rows.append(r)
    return rows


def report():
    out=g.OUT;cfg=g.read(g.CFG);selection=g.read(out/'selection.json')
    groups={r['method']:r for r in cfg['groups']};rows=effective_rows(out,groups)
    recon=[g.read(f)['metrics'] for f in sorted((out/'reconstruction').glob('*/*/*.json'))]
    lookup={(r['dataset'],r['point'],r['repeat']):r for r in rows}
    for r in recon:
        r['initial_observed_gate']=r['observed_gate']
        r['observed_gate']=lookup[(r['dataset'],r['point'],r['repeat'])]['observed_gate']
    cost_fields=('shared_model_bytes','shared_model_path','shared_model_sha256','embedding_fit_bytes','embedding_fit_path','embedding_fit_sha256','Original_native_bytes','Original_decoded_bytes','label_access_stage','negative_control_kind','secret_ownership_key','independent_message_choices')
    assert len(rows)==483,(len(rows),'expected264development+219temporaltest')
    assert len(recon)==852,(len(recon),'213weekly artifacts x4 fixed-model conditions')
    assert all(r['status']=='computed' for r in rows)
    g.write_csv(out/'all_trials.csv',rows);g.write_csv(out/'reconstruction_all.csv',recon)
    budget_rows=[];configs=[];failures=[];purposes=[];sensitivity=[]
    for r in rows:
        access=groups[r['method']]
        for b in cfg['budgets']:
            budget_rows.append(dict(dataset=r['dataset'],point=r['point'],method=r['method'],repeat=r['repeat'],comparison_group=access['comparison_group'],information_bits=r['information_bits'],coded_bits=r['coded_bits'],budget=b['id'],budget_met=g.budget_pass(r,b),
                detected=r['detected'],observed_gate=r['observed_gate'],budget_and_gate=g.budget_pass(r,b) and r['observed_gate'],input_RMS_C=r['input_RMS_C'],input_max_C=r['input_max_C'],modified_fraction=r['modified_fraction'],changed_RMS_C=r['changed_RMS_C'],side_bytes=r['side_bytes'],
                Original_required=r['method']=='TabularMark',Original_equivalent_side=access['Original_equivalent_side'],label_informed=access['label_informed'],message_mode=access['message_mode'],artifact_path=r['artifact_path']))
        reasons=[]
        if not r['detected']:reasons.append('detection_failed')
        if r['constraint_status']=='not_met':reasons.append('product_constraint_failed')
        if r['constraint_status']=='insufficient':reasons.append('uncertainty_evidence_insufficient')
        if r['correct_Original_accept']:reasons.append('Original_false_accept')
        if r['null_accepted']:reasons.append('negative_control_accept')
        if r['branch']=='daily':
            for task,key in [('MHW_membership','MHW_changes'),('MHW_category','MHW_category_changes'),('DHW_ge4','DHW_ge4_changes'),('DHW_ge8','DHW_ge8_changes')]:
                changes=r[key]
                purposes.append(dict(dataset=r['dataset'],point=r['point'],method=r['method'],repeat=r['repeat'],task=task,comparison_group=access['comparison_group'],information_bits=r['information_bits'],side_bytes=r['side_bytes'],detected=r['detected'],observed_gate=r['observed_gate'],changes=changes,
                    requirement='registered exact-result-preservation scenario; not operational usability',joint_requirement_met=r['observed_gate'] and changes==0,artifact_path=r['artifact_path']))
                if changes:reasons.append(task+'_changed')
        failures.append(dict(dataset=r['dataset'],point=r['point'],method=r['method'],repeat=r['repeat'],reason_codes=';'.join(reasons),invalid_range=r['invalid_range'],uncertainty_violations=r['uncertainty_violations'],missing_uncertainty_modified=r['missing_uncertainty_modified'],constraint_status=r['constraint_status'],constraint_evidence=r['constraint_evidence'],initial_observed_gate=r['initial_observed_gate'],artifact_path=r['artifact_path']))
    for r in recon:
        access=groups[r['method']]
        source=next(x for x in rows if (x['dataset'],x['point'],x['repeat'])==(r['dataset'],r['point'],r['repeat']))
        purposes.append(dict(dataset=r['dataset'],point=r['point'],method=r['method'],repeat=r['repeat'],task=r['condition'],comparison_group=access['comparison_group'],information_bits=source['information_bits'],side_bytes=source['side_bytes'],detected=r['detected'],observed_gate=r['observed_gate'],output_RMS_C=r['output_RMS_C'],task_RMSE_change_C=r['task_RMSE_change_C'],
            requirement='continuous outputs and hypothetical tolerance sensitivity; no sourced operational threshold',joint_requirement_met=None,artifact_path=source['artifact_path']))
        for tol in [0.,.0001,.001,.01,.05,.1]:
            sensitivity.append(dict(dataset=r['dataset'],point=r['point'],method=r['method'],repeat=r['repeat'],condition=r['condition'],hypothetical_tolerance_C=tol,output_RMS_C=r['output_RMS_C'],task_RMSE_change_C=r['task_RMSE_change_C'],
                output_requirement_met=r['output_RMS_C']<=tol,positive_RMSE_degradation_met=max(r['task_RMSE_change_C'],0)<=tol,joint_requirement_met=r['observed_gate'] and r['output_RMS_C']<=tol,operational=False))
    for dataset in sorted({r['dataset'] for r in rows}):
        for point in sorted({r['point'] for r in rows if r['dataset']==dataset}):
            rr=[r for r in rows if (r['dataset'],r['point'])==(dataset,point)];first=rr[0];access=groups[first['method']]
            row=dict(dataset=dataset,point=point,method=first['method'],comparison_group=access['comparison_group'],information_bits=first['information_bits'],coded_bits=first['coded_bits'],repeats=len(rr),detected=sum(r['detected'] for r in rr),gate=sum(r['observed_gate'] for r in rr),
                correct_Original_accepts=sum(r['correct_Original_accept'] for r in rr),null_accepted=sum(r['null_accepted'] for r in rr),null_families=sum(r['null_families'] for r in rr),
                input_RMS_min_C=min(r['input_RMS_C'] for r in rr),input_RMS_max_C=max(r['input_RMS_C'] for r in rr),input_max_C=max(r['input_max_C'] for r in rr),modified_fraction_min=min(r['modified_fraction'] for r in rr),modified_fraction_max=max(r['modified_fraction'] for r in rr),
                side_bytes_min=min(r['side_bytes'] for r in rr),side_bytes_max=max(r['side_bytes'] for r in rr),Original_required=first['method']=='TabularMark',Original_equivalent_side=access['Original_equivalent_side'],label_informed=access['label_informed'],message_mode=access['message_mode'])
            row.update({k:first[k] for k in cost_fields})
            row.update(initial_gate=sum(r['initial_observed_gate'] for r in rr),constraints_met=sum(r['constraint_status']=='met' for r in rr),constraints_not_met=sum(r['constraint_status']=='not_met' for r in rr),constraints_insufficient=sum(r['constraint_status']=='insufficient' for r in rr))
            for b in cfg['budgets']:row[b['id']+'_met']=sum(g.budget_pass(r,b) for r in rr)
            if first['branch']=='daily':
                for short,keys in [('MHW',['MHW_changes']),('DHW48',['DHW_ge4_changes','DHW_ge8_changes'])]:
                    row[short+'_unchanged']=sum(all(r[k]==0 for k in keys) for r in rr)
                    row[short+'_joint']=sum(r['observed_gate'] and all(r[k]==0 for k in keys) for r in rr)
            else:
                records=[r for r in recon if (r['dataset'],r['point'])==(dataset,point)]
                row['reconstruction_rows']=len(records)
                for cond in ('lstm_seed0','pod_random_20pct_seed11','pod_random_20pct_seed23','pod_block_nino34'):
                    row[cond+'_max_output_RMS_C']=max(r['output_RMS_C'] for r in records if r['condition']==cond)
            configs.append(row)
    for table in (budget_rows,purposes):
        for r in table:
            source=lookup[(r['dataset'],r['point'],r['repeat'])]
            r.update({k:source[k] for k in cost_fields})
            r.update(constraint_status=source['constraint_status'],initial_observed_gate=source['initial_observed_gate'])
    g.write_csv(out/'configuration_comparison.csv',configs);g.write_csv(out/'budget_comparison.csv',budget_rows);g.write_csv(out/'failure_reasons.csv',failures);g.write_csv(out/'purpose_comparison.csv',purposes);g.write_csv(out/'tolerance_sensitivity.csv',sensitivity)
    g.write_csv(out/'information_and_model_costs.csv',[{k:r[k] for k in ('dataset','point','method','information_bits','coded_bits','side_bytes_min','side_bytes_max','Original_equivalent_side','message_mode')+cost_fields} for r in configs])
    decisions=[]
    for choice in selection['ledger']:
        if choice['budget'] not in ('B1','B2','B3'):continue
        point=choice['selected'];branch=choice['branch'];tests=['daily_2024','daily_2025'] if branch=='daily' else ['weekly_2022']
        for dataset in [branch+'_2020']+tests:
            rr=[r for r in rows if r['dataset']==dataset and r['point']==point] if point else []
            b=next(b for b in cfg['budgets'] if b['id']==choice['budget'])
            decisions.append(dict(**choice,dataset=dataset,trials=len(rr),within_budget=sum(g.budget_pass(r,b) for r in rr),detected=sum(r['detected'] for r in rr),budget_and_gate=sum(g.budget_pass(r,b) and r['observed_gate'] for r in rr),
                MHW_joint=sum(g.budget_pass(r,b) and r['observed_gate'] and r['MHW_changes']==0 for r in rr) if branch=='daily' else None,
                DHW48_joint=sum(g.budget_pass(r,b) and r['observed_gate'] and r['DHW_ge4_changes']==r['DHW_ge8_changes']==0 for r in rr) if branch=='daily' else None))
    g.write_csv(out/'method_budget_decisions.csv',decisions)
    grouped=[]
    for dataset in sorted({r['dataset'] for r in rows}):
        for name in sorted({r['comparison_group'] for r in groups.values()}):
            methods={m for m,a in groups.items() if a['comparison_group']==name}
            for b in cfg['budgets']:
                subset=[r for r in decisions if r['dataset']==dataset and r['budget']==b['id'] and r['method'] in methods]
                passed=[r['method'] for r in subset if r['trials']==3 and r['budget_and_gate']==3]
                grouped.append(dict(dataset=dataset,comparison_group=name,budget=b['id'],methods=len(methods),selected_within_development_budget=sum(bool(r['selected']) for r in subset),all_three_budget_and_gate=len(passed),qualifying_methods=';'.join(passed),meaning='input/detection constraints only; not scientific usability'))
    g.write_csv(out/'grouped_budget_summary.csv',grouped)
    literature=g.core.rows(g.ROOT/'results/rp1_expanded_panel_v12/literature_progress.csv')
    remaining={r['id']:r for r in g.core.rows(out/'remaining10/progress.csv')}
    for r in literature:
        r['previous_status']=r.pop('current_status');r['current_status']=remaining[r['id']]['status'] if r['id'] in remaining else 'main23_budget_and_temporal_tests_complete'
        r['execution']=remaining[r['id']]['completed_this_round'] if r['id'] in remaining else 'new native embeddings, detection, grouped budgets and temporal tests; no implied pass'
        r['evidence']='results/rp1_grouped_budget_v13/'+('remaining10/report.md' if r['id'] in remaining else 'report.md')
    assert len(literature)==33
    g.write_csv(out/'literature_progress.csv',literature)
    counts={d:dict(methods=len({r['method'] for r in rows if r['dataset']==d}),configurations=len({r['point'] for r in rows if r['dataset']==d}),artifacts=sum(r['dataset']==d for r in rows),reconstruction_rows=sum(r['dataset']==d for r in recon)) for d in sorted({r['dataset'] for r in rows})}
    verified=(out/'verification.json').exists() and g.read(out/'verification.json')['status']=='VERIFIED'
    summary=dict(status='VERIFIED' if verified else 'COMPUTED_PENDING_INDEPENDENT_REPLAY',methods=23,development_configurations=44,artifacts=len(rows),development_artifacts=264,temporal_test_artifacts=219,reconstruction_rows=len(recon),datasets=counts,budgets=cfg['budgets'],selection_counts={k:len(v) for k,v in selection['selected'].items()},
        rows=dict(budgets=len(budget_rows),purposes=len(purposes),tolerance_sensitivity=len(sensitivity),method_budget_decisions=len(decisions)),training_seeds_added=0,
        additional_branches='TIN and MUSE mechanism pilots separate from main23',uncertainty_supplement='weekly2022_uncertainty/summary.json; initial values preserved',actual_use_status=cfg['actual_use_status'])
    g.dump(out/'summary.json',summary)
    md=['# RP1：23种方法分组预算对照与新增年份测试 v13','',
        '本轮完成23种方法、44个开发配置、264份开发成品；按检测和预算结果冻结配置后，完成219份新增年份测试成品。全部483份均完成原生保存、检测和约束检查；日尺度计算MHW/DHW，周尺度计算固定POD/LSTM，共852条重建结果。',
        '', '## 范围与比较条件','',
        '| 数据 | 配置 | 成品 | 方法 | 重建结果 |','|---|---:|---:|---:|---:|']
    for d,c in counts.items():md.append(f'| {d} | {c["configurations"]} | {c["artifacts"]} | {c["methods"]} | {c["reconstruction_rows"]} |')
    md+=['','2020年是已探索的开发比较数据。检测阈值使用2009年日数据及2012–2013年周数据校准，新增年份不重新校准。2024/2025年日数据与本轮调参、训练分离；已知原始数据导入/质量检查不等于完全未接触。2022年周数据曾用于历史工作，因此只称当前冻结配置的新增年份迁移测试，不称整个项目从未使用的盲测。',
        '', '三档预算分别为：B1整体RMS≤0.001℃且最大改变量≤0.01℃；B2≤0.01℃且≤0.05℃；B3≤0.05℃且≤0.1℃。它们是比较预算，不是领域公认可用阈值。不裁剪结果；同一上限不等于实际改变量完全相等，修改比例和修改点RMS另列。',
        '', 'QIM、RCV、DWT、Sion、HGW、GAHSW、NSHGW、SDHSW、WATERMILL统一为64位；SCPW/Farfoura为48位；ST/Shehab/Ontology/Medical/Energy为16位；Physics为固定100位、仅一个学习消息；存在性组没有用户消息容量。同组仍须检查辅助信息、标签访问和模型成本。',
        '', '冻结协议的groups字段沿用v12的访问分组记录，其中附带的旧消息量和旧次数保留历史身份。本轮配置以points字段及每份metrics.json为准；本报告和成本表均使用本轮实际消息量与次数，不复用旧统计。',
        '', '每个预算内按负例接受数、检测成功数、RMS依次选择配置，不使用科学结果筛选。无任何配置满足预算的方法仍以最小RMS配置作为明确标注的失败对照，全部23种方法都进入新增年份测试。GAHSW、NSHGW各一个64位配置，其余各两个设置；没有宣称全参数最优。',
        '', '## 新增年份的直接结果','', '| 方法 | 日尺度配置 | 2024检测／MHW联合／DHW联合 | 2025检测／MHW联合／DHW联合 |','|---|---|---|---|']
    for method in sorted(groups):
        rs=[r for r in configs if r['method']==method and r['dataset'].startswith('daily_') and r['dataset']!='daily_2020']
        if rs:
            a=next(r for r in rs if r['dataset']=='daily_2024');b=next(r for r in rs if r['dataset']=='daily_2025')
            md.append(f'| {method} | {a["point"]} | {a["detected"]}/3；{a["MHW_joint"]}/3；{a["DHW48_joint"]}/3 | {b["detected"]}/3；{b["MHW_joint"]}/3；{b["DHW48_joint"]}/3 |')
    md+=['','“联合”同时要求检测成功、登记负例未接受、产品约束满足、对应科学状态不变；上述概览未另加B1/B2/B3条件，预算联合结果以[方法预算决策表](method_budget_decisions.csv)为准。MHW表列成员状态；完整事件、类别及DHW连续量见逐配置和成品记录。检测失败仍计算科学结果。',
        '', '## 周尺度误差依据补充','',
        '2022年原误差文件有45,274个缺失值。冻结全部结果后，按既有v9规则核对[官方NCEP周记录](https://ftp.cpc.ncep.noaa.gov/precip/PORT/sst/oisst_v2/)的日期、格点方向、归一化误差和对应SST，补回45,041个，233个仍未知；不同产品SST差异超过0.01001℃的点不补。全部原有效误差保持不变，未改嵌入、阈值、配置选择或重建结果。',
        '', '这是明确登记的事后依据补充。81份周测试成品中，检测与产品约束联合满足由初始7份变为21份。每个方法的初始判断和补充后判断并存；“仍缺误差依据”不写成“科学不可用”。[补充规则与逐次结果](weekly2022_uncertainty/plan.json)、[原始／补充后约束](weekly2022_uncertainty/effective_constraints.csv)。',
        '', '## 可复算入口','',
        '- [完整配置比较](configuration_comparison.csv)：含消息量、辅助信息和变化范围。',
        '- [信息访问与模型成本](information_and_model_costs.csv)：逐成品辅助信息、共享模型、Medical拟合资产、Original内存需求与标签访问阶段分开登记；不是训练耗时测量。',
        '- [逐次预算对照](budget_comparison.csv)、[按预算选定配置的开发／测试结果](method_budget_decisions.csv)、[冻结选择记录](selection.json)。',
        '- [按信息条件分组的预算汇总](grouped_budget_summary.csv)、[关键案例与适用边界](boundary_report.md)。',
        '- [用途对比](purpose_comparison.csv)、[失败原因](failure_reasons.csv)、[重建连续结果](reconstruction_all.csv)、[假设容差敏感性](tolerance_sensitivity.csv)。',
        '- [剩余10项进展](remaining10/report.md)：独立协议、TIN与MUSE机制验证、来源与代码核查。',
        '- [复核记录](verification.json)、[总量](summary.json)、[协议](protocol.json)。',
        '', '## 结论边界','',
        '每个配置、年份仅3次嵌入重复；同一个已训练模型的重复不代表多个训练种子。结果支持已测试年份、区域、预算和信息条件下的比较，不能推成跨领域排名或低误报率认证。实际业务容差仍未提供，业务可用状态保持未评估。',
        '', '周尺度本轮按源NetCDF实际scale_factor回读（约0.009999999776℃），历史v9–v12周尺度采用0.01；本轮各方法与原始对照完全一致，但不把新旧微小差异归因于方法改进。原始模型保持固定；2022 LSTM输入连续保留2014年以来的原始上下文，只替换评分年份。',
        '', '旧v9–v12成品与代码保持原身份，不覆盖历史失败。TIN零水印和MUSE的独立机制验证不能与这23种观测数据方法直接合并排名，也不能视为全部33项完成。','']
    (out/'report.md').write_text('\n'.join(md))
    boundary_report(out,configs,decisions,recon)
    print(summary)


def boundary_report(out,configs,decisions,recon):
    md=['# 分组预算、变化原因与适用边界','',
        '下表是冻结配置在三次重复中全部满足“对应预算＋检测与负例要求＋输入约束”的方法数。各组信息条件不同，合计用于覆盖统计，不是跨组排名；这些数量还没有要求科学状态或重建输出不变。','',
        '| 数据 | B1 | B2 | B3 |','|---|---:|---:|---:|']
    for dataset in ('daily_2020','daily_2024','daily_2025','weekly_2020','weekly_2022'):
        n=[sum(r['dataset']==dataset and r['budget']==b and r['budget_and_gate']==3 for r in decisions) for b in ('B1','B2','B3')]
        md.append(f'| {dataset} | {n[0]}/23 | {n[1]}/23 | {n[2]}/23 |')
    md+=['','各方法的实际信息组见[分组预算表](grouped_budget_summary.csv)；消息量、Original、辅助信息、标签和共享模型见[访问成本表](information_and_model_costs.csv)。预算以完整数组RMS和最大改变量共同限制；稀疏修改会降低整体RMS，因此同时报告修改比例与修改点RMS。',
        '', '## 日尺度：相同低预算并不保证相同科学结果','',
        'AK、NSHGW、SDHSW、TabularMark的日尺度选定配置在两年内均满足B1。AK在两年的6次重复中，检测/负例/输入约束、MHW成员状态与DHW4/8状态均满足登记要求；它只提供存在性检测，没有用户消息容量，不能据此认定其优于64位消息方法。',
        '', '| 方法／功能 | 2024 MHW成员／DHW4和8联合满足 | 2025 MHW成员／DHW4和8联合满足 |','|---|---|---|']
    for method in ('AK','NSHGW-OISST-adapted','SDHSW-OISST-adapted','TabularMark'):
        a=next(r for r in configs if r['dataset']=='daily_2024' and r['method']==method);b=next(r for r in configs if r['dataset']=='daily_2025' and r['method']==method)
        md.append(f'| {method}，{a["information_bits"]}位 | {a["MHW_joint"]}/3；{a["DHW48_joint"]}/3 | {b["MHW_joint"]}/3；{b["DHW48_joint"]}/3 |')
    md+=['','NSHGW、SDHSW以64位消息完成检测，但部分重复的成员/阈值状态变化；TabularMark额外需要Original。它们说明“满足小扰动预算”与“完全保持指定科学结果”是两项要求。状态改变的数量、完整事件边界、类别和DHW连续变化仍应联合解释，不将一处改变自动描述为严重损害。',
        '', 'Ontology保留的是嵌入时登记的逐点关系，不能自动保证MHW持续事件和累积DHW不变；当前日配置还有检测失败。Medical CP的标签知情训练及Original等价辅助信息、Physics的固定消息/公开模型均保持独立组，不能把固定消息检出当成任意密钥所有权认证。',
        '', '## 周尺度：区分已知失败、依据不足和条件满足','',
        '补充官方误差记录后，AK、GAHSW、HGW、NSHGW、SDHSW、TabularMark、WATERMILL各3次满足检测/负例/输入约束；其中HGW需要B2，其余六项符合B1。它们是否满足重建用途，还取决于指定的输出要求。',
        '', 'DWT、QIM、ST-Mark没有已知误差超限，但修改点仍有缺失误差依据，分别保留为证据不足；PKF同时有检测失败与误差依据不足。其余未通过方法按[逐次失败表](failure_reasons.csv)区分检测失败、负例接受或已知误差超限。误差缺失未被替换为零，也未借补充数据修改水印成品。',
        '', '| 周测试配置 | 检测成功 | 约束联合满足 | 固定LSTM输出RMS变化最大值（℃） |','|---|---:|---:|---:|']
    for point in ('ak_0','gahsw_0','hgw_0','nshgw_0','sdhsw_1','tabular_0','watermill_0','sion_0','sion_1','energy_0','energy_1','physics_0','physics_1'):
        r=next(r for r in configs if r['dataset']=='weekly_2022' and r['point']==point)
        md.append(f'| {point} | {r["detected"]}/3 | {r["gate"]}/3 | {r["lstm_seed0_max_output_RMS_C"]:.8g} |')
    md+=['','Sion的0.05→0.1℃配置在2022周数据的检测由2/3变为3/3，但已知输入误差超限仍存在；Energy由0/3变为2/3，Physics半强度到全强度由0/3变为3/3，也未满足全部输入约束。这些对照显示检测增强与科学输入要求之间的限制，不能只按检出数选择方法。',
        '', 'TabularMark的固定LSTM输出变化为零仅说明本批修改未影响该固定模型所用传感器输入；其他缺测条件的POD结果仍需看各自记录。未通过检测的成品同样完成了重建，避免仅展示成功样本。',
        '', '重建报告包含整体与区域误差、输出变化分位数、最大值和相对共同验证目标的RMSE变化。0、0.0001、0.001、0.01、0.05、0.1℃六档只用于[假设容差敏感性](tolerance_sensitivity.csv)，没有被写成业务可用标准。',
        '', '## 下一步依据','',
        '优先复核新增年份中NSHGW/SDHSW等低预算消息方法改变事件或累积状态的具体位置与阈值距离，并为保持结果的配置保留配对案例；针对周尺度缺失误差点，应补独立依据或另选预先登记、误差完整的数据，不能逐次删除失败点。若要提出训练稳定性结论，再安排独立训练种子；当前没有该结论。',
        '', '剩余10项按[独立分支报告](remaining10/report.md)推进：TIN暴露区分失败，MUSE仅完成短窗机制验证；生成数据分支必须先保证完整时间序列和合理无水印生成对照，再评价MHW/DHW。当前结论仅限已测试产品、年份、区域、参数、模型及登记要求。','']
    (out/'boundary_report.md').write_text('\n'.join(md))


if __name__=='__main__':report()
