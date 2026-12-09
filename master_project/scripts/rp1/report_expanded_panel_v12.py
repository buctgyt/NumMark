#!/usr/bin/env python3
"""23-method report; public fixed-message and label-informed groups remain separate."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import run_expanded_panel_v12 as run
import report_expanded_panel_v9 as old_report
from report_expanded_panel_v11 import group as old_group
from repair_panel_runtime_v12 import REPAIRED

ROOT,OUT=run.ROOT,run.OUT
base=run.base
read,dump,write_csv=base.read,base.dump,base.write_csv


def group(method):
    if method==run.adapter.NSHGW:return '消息／成品相关辅助信息＋密钥'
    if method==run.adapter.ONTOLOGY:return '消息／用途知情＋参考相位＋密钥'
    if method==run.adapter.MEDICAL:return '消息／标签知情＋Original等价辅助信息'
    if method==run.adapter.PHYSICS:return '固定消息／公开训练模型＋采样信息'
    return old_group(method)


def batches():
    result=[]
    for label,folder,cfg in [
        ('v9_reused','rp1_expanded_panel_v9','expanded_panel_v9/protocol.json'),
        ('v11_reused','rp1_expanded_panel_v11','expanded_panel_v11/protocol.json'),
        ('v11_energy_refinement_reused','rp1_expanded_panel_v11/energy_refinement','expanded_panel_v11/energy_refinement.json'),
        ('v12_new','rp1_expanded_panel_v12','expanded_panel_v12/protocol.json'),
        ('v12_runtime_repair','rp1_expanded_panel_v12/runtime_repair','expanded_panel_v12/runtime_repair.json')]:
        config=read(ROOT/'configs/rp1'/cfg)
        if label=='v12_new':config=dict(config,points=[p for p in config['points'] if p['id'] not in REPAIRED])
        result.append((label,ROOT/'results'/folder,config))
    return result


def interval(values):
    a=[float(x) for x in values]
    return '' if not a else f'{min(a):.6g}–{max(a):.6g}'


def gate_reasons(r):
    if r['status']!='computed':return ['runtime_failed']
    reasons=[]
    if not r['detected']:reasons.append('message_or_presence_not_recovered')
    if r['correct_Original_accept'] or r['null_accepted']:reasons.append('negative_control_accepted')
    if r['invalid_range']:reasons.append('native_valid_range_violation')
    if r['uncertainty_violations']:reasons.append('modified_value_exceeds_registered_uncertainty_bound')
    if r['missing_uncertainty_modified']:reasons.append('uncertainty_missing_at_modified_values')
    return reasons


def make():
    run.configure();run.check_reuse()
    points=[];daily=[];weekly=[];recon=[];folders={}
    for origin,folder,cfg in batches():
        for p in cfg['points']:
            points.append(dict(p,origin=origin));folders[p['id']]=folder
        point_ids={p['id'] for p in cfg['points']}
        for branch,target in [('daily',daily),('weekly',weekly)]:
            target.extend(dict(read(f),origin=origin,artifact_dir=str(f.parent.relative_to(ROOT))) for f in sorted((folder/branch).glob('*/r*/metrics.json')) if f.parent.parent.name in point_ids)
        reconstruction_folder=OUT if origin=='v12_runtime_repair' else folder
        for f in sorted((reconstruction_folder/'reconstruction').glob('*/*.json')):
            if f.name=='audit.json':continue
            rec=read(f)
            if rec['metrics']['point'] in point_ids:recon.append(dict(rec,origin=origin,artifact=str(f.relative_to(ROOT))))
    assert len({p['method'] for p in points})==23
    assert len({p['id'] for p in points})==len(points)==39
    assert len(daily)==len(weekly)==117
    assert len(recon)==468
    configs=[];purposes=[];failures=[];tolerances=[]
    for p in points:
        dd=[r for r in daily if r['point']==p['id'] and r['status']=='computed']
        ww=[r for r in weekly if r['point']==p['id'] and r['status']=='computed']
        rr=[r for r in recon if r['metrics']['point']==p['id']]
        shared=0
        if p['origin'].startswith('v12_') and p['method'] in (run.adapter.PHYSICS,run.adapter.ENERGY):
            shared=sum(run.adapter.model_path(p,dict(resolution=res)).stat().st_size for res in (.25,1.))
        elif p['method'].startswith('Energy-'):
            root=folders[p['id']]/'training'
            shared=sum((root/b/'checkpoint.pt').stat().st_size for b in ['daily','weekly'])
        row=dict(point=p['id'],method=p['method'],comparison_group=group(p['method']),origin=p['origin'],
            information_bits=p['information_bits'],Original_required=p['method']=='TabularMark',
            shared_model_bytes_both_products=shared,parameters=json.dumps(p,ensure_ascii=False,sort_keys=True),
            daily_trials=len(dd),weekly_trials=len(ww),
            daily_detected=sum(r['detected'] for r in dd),weekly_detected=sum(r['detected'] for r in ww),
            daily_gate=sum(r['observed_gate'] for r in dd),weekly_gate=sum(r['observed_gate'] for r in ww),
            daily_input_met=sum(r['input_constraints_met'] for r in dd),weekly_input_met=sum(r['input_constraints_met'] for r in ww),
            MHW_membership_preserved=sum(r['MHW_changes']==0 for r in dd),
            MHW_full_structure_preserved=sum(old_report.mhw_structure(r) is True for r in dd),
            DHW48_preserved=sum(r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0 for r in dd),
            MHW_membership_joint=sum(r['observed_gate'] and r['MHW_changes']==0 for r in dd),
            DHW48_joint=sum(r['observed_gate'] and r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0 for r in dd),
            daily_RMS_C=interval(r['input_RMS_C'] for r in dd),weekly_RMS_C=interval(r['input_RMS_C'] for r in ww),
            MHW_changed_values=interval(r['MHW_changes'] for r in dd),
            DHW4_changed_values=interval(r['DHW_ge4_changes'] for r in dd),DHW8_changed_values=interval(r['DHW_ge8_changes'] for r in dd),
            daily_side_bytes=interval(r['side_bytes'] for r in dd),weekly_side_bytes=interval(r['side_bytes'] for r in ww),
            reconstruction_rows=len(rr),lstm_output_RMS_C=interval(r['metrics']['output_RMS_C'] for r in rr if r['metrics']['condition']=='lstm_seed0'),
            lstm_error_change_C=interval(r['metrics']['task_RMSE_change_C'] for r in rr if r['metrics']['condition']=='lstm_seed0'),
            uncertainty='3 embeddings per setting/product; one fixed host; negative families conditional; no stability certificate')
        configs.append(row)
        for r in dd+ww:
            reasons=gate_reasons(r)
            failures.append(dict(point=p['id'],method=p['method'],origin=p['origin'],branch=r['branch'],repeat=r['repeat'],
                comparison_group=group(p['method']),gate_reasons=';'.join(reasons),observed_gate=r['observed_gate'],
                BER=r['BER'],correct_Original_accept=r['correct_Original_accept'],null_accepted=r['null_accepted'],null_families=r['null_families'],
                uncertainty_violations=r['uncertainty_violations'],invalid_range=r['invalid_range'],
                input_RMS_C=r['input_RMS_C'],input_max_C=r['input_max_C'],modified_values=r['modified_values'],
                artifact_dir=r['artifact_dir'],interpretation='configuration-specific evidence; not original-paper failure or universal scientific usability'))
        for r in dd:
            for task,good in [('MHW_membership',r['MHW_changes']==0),('MHW_full_structure',old_report.mhw_structure(r)),('DHW_ge4_ge8',r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0)]:
                reasons=gate_reasons(r)
                if good is False:reasons.append('specified_scientific_result_changed')
                if good is None:reasons.append('complete_event_coverage_insufficient')
                outcome='not_met' if any(x!='complete_event_coverage_insufficient' for x in reasons) else ('insufficient' if reasons else 'met')
                purposes.append(dict(point=p['id'],method=p['method'],origin=p['origin'],comparison_group=group(p['method']),branch='daily',repeat=r['repeat'],task=task,
                    information_bits=p['information_bits'],Original_required=r['Original_required'],side_bytes=r['side_bytes'],shared_model_bytes_both_products=shared,
                    science_only='insufficient' if good is None else ('met' if good else 'not_met'),observed_joint=outcome,reason=';'.join(reasons),
                    requirement_source='registered research result-preservation scenario; not universal operational standard',actual_use_status=r['actual_use_status']))
        for record in rr:
            r=record['metrics'];wr=next(v for v in ww if v['repeat']==r['repeat'])
            for task,good in [('RECON_OUTPUT',r['output_RMS_C']==0),('RECON_NO_ERROR_INCREASE',r['task_RMSE_change_C']<=0)]:
                reasons=gate_reasons(wr)
                if not good:reasons.append('specified_reconstruction_result_changed')
                purposes.append(dict(point=p['id'],method=p['method'],origin=p['origin'],comparison_group=group(p['method']),branch='weekly',repeat=r['repeat'],condition=r['condition'],task=task,
                    information_bits=p['information_bits'],Original_required=wr['Original_required'],side_bytes=wr['side_bytes'],shared_model_bytes_both_products=shared,
                    science_only='met' if good else 'not_met',observed_joint='not_met' if reasons else 'met',reason=';'.join(reasons),
                    requirement_source='registered research scenario; zero output difference or non-increasing reference error',actual_use_status=wr['actual_use_status']))
            for tau in [0.,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.1]:
                main=r['output_RMS_C']<=tau;local=all(v['output_RMS_C']<=tau for v in record['regions'].values())
                tolerances.append(dict(point=p['id'],method=p['method'],origin=p['origin'],repeat=r['repeat'],condition=r['condition'],hypothetical_tolerance_C=tau,
                    main_met=main,main_and_regions_met=main and local,gate_and_main_and_regions_met=wr['observed_gate'] and main and local,
                    output_RMS_C=r['output_RMS_C'],output_max_C=r['output_max_C'],output_abs_q99_C=r['output_abs_q99_C'],task_RMSE_change_C=r['task_RMSE_change_C'],
                    status='sensitivity_only_not_operational_threshold'))
    coverage=[];methods=[]
    for method in sorted({p['method'] for p in points},key=lambda m:(group(m),m)):
        dd=[r for r in daily if r['method']==method];ww=[r for r in weekly if r['method']==method]
        cc=[r for r in configs if r['method']==method];rr=[r for r in recon if r['metrics']['method']==method]
        for task,src in [('MHW',dd),('DHW',dd),('fixed_reconstruction',ww)]:
            coverage.append(dict(method=method,comparison_group=group(method),task=task,registered=len(src),computed=sum(r['status']=='computed' for r in src),
                result_rows=len(rr) if task=='fixed_reconstruction' else sum(r['status']=='computed' for r in src),status='completed' if all(r['status']=='computed' for r in src) else 'explicit_failure'))
        methods.append(dict(method=method,comparison_group=group(method),configurations=len(cc),information_bits='/'.join(str(v) for v in sorted({r['information_bits'] for r in cc})),
            daily_trials=len(dd),weekly_trials=len(ww),daily_detected=sum(r['detected'] for r in dd),weekly_detected=sum(r['detected'] for r in ww),
            daily_gate=sum(r['observed_gate'] for r in dd),weekly_gate=sum(r['observed_gate'] for r in ww),
            MHW_membership_joint=sum(r['observed_gate'] and r['MHW_changes']==0 for r in dd),
            DHW48_joint=sum(r['observed_gate'] and r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0 for r in dd),
            reconstruction_rows=len(rr),origins='/'.join(sorted({r['origin'] for r in cc})),
            limitation='counts pool registered settings, not independent hosts or a method-level probability estimate'))
    for name,rr in [('configuration_comparison',configs),('method_grouped_comparison',methods),('purpose_comparison',purposes),('failure_reasons',failures),('method_task_coverage',coverage),('tolerance_sensitivity',tolerances)]:write_csv(OUT/(name+'.csv'),rr)
    cases=mechanism_cases(daily,folders)
    dump(OUT/'mechanism_cases.json',cases)
    progress=[]
    new_ids={'N10','N14','S02','S06'}
    for r in base.core.rows(ROOT/'results/rp1_expanded_panel_v11/literature_progress.csv'):
        progress.append(dict(r,current_status='A' if r['id'] in new_ids else r['current_status'],
            execution='v12 implemented and evaluated' if r['id'] in new_ids else r['execution'],
            evidence='results/rp1_expanded_panel_v12/report.md' if r['id'] in new_ids else r['evidence']))
    write_csv(OUT/'literature_progress.csv',progress)
    for collection in (configs,purposes,failures,methods,coverage):
        for row in collection:
            method=row['method']
            row['Original_equivalent_side']=method==run.adapter.MEDICAL
            row['label_informed']=method in (run.adapter.MEDICAL,run.adapter.ONTOLOGY)
            row['message_mode']='fixed100; one supported learned payload; public model/sampling' if method==run.adapter.PHYSICS else ('presence' if method in run.adapter.PRESENCE else 'variable payload')
            row['negative_control_kind']='Original fixed-claim + wrong fixed-message claims; no secret-key ownership test' if method==run.adapter.PHYSICS else 'Original + wrong-key/reference controls'
            row['label_access_stage']='Original point states at embedding' if method==run.adapter.ONTOLOGY else ('training labels; evaluation labels for audit only' if method==run.adapter.MEDICAL else 'none registered')
            row['shared_embedding_fit_bytes_both_products']=sum((OUT/'development/medical_cp'/b/'fit.json').stat().st_size for b in ['daily','weekly']) if method==run.adapter.MEDICAL else 0
            if 'point' in row and 'branch' in row and 'repeat' in row:
                row['artifact_dir']=str((folders[row['point']]/row['branch']/row['point']/f'r{int(row["repeat"]):03d}').relative_to(ROOT))
    for name,rows in [('configuration_comparison',configs),('method_grouped_comparison',methods),('purpose_comparison',purposes),('failure_reasons',failures),('method_task_coverage',coverage)]:write_csv(OUT/(name+'.csv'),rows)
    summary=dict(methods=23,configurations=len(configs),reused_methods=19,new_methods=4,
        reused_saved_artifacts=168,new_saved_artifacts=66,total_saved_artifacts=len(daily)+len(weekly),daily_records=len(daily),weekly_records=len(weekly),
        reused_reconstruction_records=336,new_reconstruction_records=132,reconstruction_records=len(recon),
        purpose_rows=len(purposes),coverage_rows=len(coverage),tolerance_rows=len(tolerances),
        v12_configurations=11,new_method_configurations=8,development_validation_configurations=3,
        raw_v12_attempts=90,superseded_attempts=24,metadata_failures_preserved=12,ontology_native_scale_corrections=12,
        neural_training_runs=8,training_seeds_per_product=1,
        literature_status_counts=dict(Counter(r['current_status'] for r in progress)),
        actual_use_status='not_evaluated_no_sourced_operational_requirement',generated_utc=base.now(),date_local='2026-10-19',timezone='Asia/Shanghai')
    dump(OUT/'summary.json',summary)
    render_report(methods,configs,cases,summary,failures)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def mechanism_cases(daily,folders):
    run.configure();s=base.load_state('daily');cases=[]
    _,_,doy=base.science.calendar(s['dates'])
    for point in ['nshgw16','ontology_b5','ontology_b10','medical_full','physics_full','sion_dev_selected','energy_bounded_b10']:
        row=next(r for r in daily if r['point']==point and r['repeat']==0)
        folder=folders[point]/'daily'/point/'r000'
        meta=read(folder/'metadata.json');changes=np.load(folder/'scientific_changes.npz')
        z=base.load_candidate(folder,s['q']);y=s['full'].copy();y[s['ev']]=z.T*s['scale']
        examples=[]
        for task in ['MHW','DHW4','DHW8']:
            if not len(changes[task+'_time']):continue
            ti=int(changes[task+'_time'][0]);ci=int(changes[task+'_cell'][0])
            examples.append(dict(task=task,date=str(s['dates'][ti]),latitude=float(s['c']['lat'][ci]),longitude=float(s['c']['lon'][ci]),
                original_C=float(s['full'][ti,ci]),marked_C=float(y[ti,ci]),
                p90_C=float(s['cl']['threshold'][doy[ti],ci]),
                original_state=bool(changes[task+'_original'][0]),candidate_state=bool(changes[task+'_candidate'][0])))
        cases.append(dict(point=point,metrics=row,diagnostics=meta['diagnostics'],examples=examples))
    return cases


def development_report():
    lines=['# Sion、Energy与Physics-aware开发验证', '',
        '本报告记录开发期选择和诊断，不将开发结果当作全新宿主验证。2020评价结果未用于本轮配置或模型选择。旧v11数据与模型保留。', '',
        '## Sion', '',
        '| 产品 | 选定配置 | 选择BER（三次） | 后续时段BER（三次） | 旧v11两档在后续时段的BER |',
        '|---|---|---|---|---|']
    for branch in ['daily','weekly']:
        summary=read(OUT/'development/sion'/branch/'summary.json');p=summary['selected']
        rows=base.core.rows(OUT/'development/sion'/branch/'trials.csv')
        sel=[r['BER'] for r in rows if r['split']=='selection' and r['tag']==p['tag']]
        old=[r['BER'] for r in rows if r['split']=='validation' and r['legacy']=='True']
        lines.append(f'| {branch} | {p["tag"]}，2048子集/16信息位 | {sel} | {summary["validation_BER"]} | {old} |')
    lines += ['', '改动包含秩边界搜索、子集消息掩码、分组长度与冗余数量；该组合改善不能单独归因于某一项。4候选×3次选择、选定后3次后续时段核验；每产品另有4条旧实现对照。未使用成功位置表排除失败子集。', '',
        '## Energy：同开发窗口与消息对照', '',
        '| 产品 | 配置 | 聚合消息BER范围 | 单窗口BER范围 | 修改RMS（°C） | 最大修改（°C） |',
        '|---|---|---|---|---|---|']
    rows=base.core.rows(OUT/'development/energy_same_windows.csv')
    for branch in ['daily','weekly']:
        for name in dict.fromkeys(r['configuration'] for r in rows):
            rr=[r for r in rows if r['branch']==branch and r['configuration']==name]
            lines.append('| '+ ' | '.join([branch,name,interval(r['aggregate_BER'] for r in rr),interval(r['per_window_BER'] for r in rr),interval(r['RMS_C'] for r in rr),interval(r['max_C'] for r in rr)])+' |')
    lines += ['', '这是同一批1024开发窗口、3组消息与掩码的比较。新模型的0.05/0.1°C上限属于明确命名的适配，真实原生保存后计算误差。窗口多数信息聚合可恢复消息，并不代表每个窗口都正确。开发期负例数量不足以认证误报率；该对照未触发重新选择。', '',
        '## Physics-aware：初始与一次补充日程', '',
        '| 产品 | 训练设置 | 选择步数 | 标记位正确率 | Original反消息位正确率 | 完整消息比例/patch | RMS（°C） |',
        '|---|---|---|---|---|---|---|']
    for branch in ['daily','weekly']:
        for tag in ['physics','physics_curriculum']:
            data=read(OUT/'training'/tag/branch/'summary.json');m=data['selected_metrics']
            lines.append(f'| {branch} | {tag} | {data["selected_step"]} | {m["accuracy"]:.6f} | {m["original_accuracy"]:.6f} | {m["full_message_rate"]:.6f} | {m["mse"]**.5:.6f} |')
    lines += ['', '初始恒定小预算训练退化，因此在评价前另登记一次训练日程：早期大预算、逐步收紧至0.1°C，最后阶段加入ACC项；保持架构和固定消息。两条路线每产品使用同一初始化种子，不能计作独立训练重复。标记与Original须分别检查；完整成品核验见用途表。', '',
        '## Medical CP', '',
        'CP由训练时段的固定标签与离散化估计；PSO在固定训练子集最大化允许β，约束CP变化、均值及标准差，后续开发窗口仅核查。标签是日尺度末端p90超越/周尺度末端训练均值超越，不是完整MHW事件或预报标签。PSO满足训练样本的约束不保证新宿主CP、MHW或DHW保持。', '',
        '开发期代码故障记录：首次Medical CP将抽样日期传入要求连续序列的日历函数，执行失败并保留日志；改为完整日期数组索引后完成。没有在故障运行中生成成功结果。']
    (OUT/'development_report.md').write_text('\n'.join(lines)+'\n')


def render_report(methods,configs,cases,summary,failures):
    lines=['# RP1：23种方法分组用途比较 v12', '',
        '## Material Passport', '',
        '- Mode: run + validate；对象为用户授权的第二批4项适配及Sion/Energy开发验证。',
        '- Version: v12；日期：2026-10-19（Asia/Shanghai）。',
        '- Evidence: protocol.json、summary.json、各成品/检测/科学结果；重放状态以verification.json为准。',
        '- Claims: 固定OISST宿主上的条件性比较；无实际业务可用认证、跨领域验证或原论文完全复现声明。', '',
        f'本轮合并{summary["methods"]}种方法、{summary["configurations"]}个配置，日/周各{summary["daily_records"]}份成品，固定模型{summary["reconstruction_records"]}条结果。新生成66份成品和132条重建结果；旧168份成品和336条重建结果仅经哈希核对后引用。', '',
        '每配置/产品3次嵌入或采样；Physics-aware始终是同一个固定消息，不能计作3种消息或独立训练重复。其他方法同样只使用固定已探索宿主。', '',
        '## 方法与用途', '',
        '表中“门槛”仅指已登记数据约束、正确声明检测成功且本轮负例未接受；MHW/DHW联合通过还要求指定科学结果保持。计数按配置汇总，不是方法成功概率。检测失败者仍进入科学任务评价。', '',
        '输入RMS遍历完整宿主，包含未修改值；最大修改和实际修改数量另见失败表。不同修改覆盖、信息量与辅助信息尚未匹配，不能仅按全场RMS或通过数选总体最优方法。', '',
        '| 方法 | 比较组 | 日检测 | 周检测 | 日门槛 | 周门槛 | MHW成员联合保持 | DHW4/8联合保持 |',
        '|---|---|---|---|---|---|---|---|']
    for r in methods:
        lines.append(f'| {r["method"]} | {r["comparison_group"]} | {r["daily_detected"]}/{r["daily_trials"]} | {r["weekly_detected"]}/{r["weekly_trials"]} | {r["daily_gate"]}/{r["daily_trials"]} | {r["weekly_gate"]}/{r["weekly_trials"]} | {r["MHW_membership_joint"]}/{r["daily_trials"]} | {r["DHW48_joint"]}/{r["daily_trials"]} |')
    lines += ['', '## 新增与开发配置', '',
        '| 配置 | 日检测 | 周检测 | 日RMS °C | 周RMS °C | MHW变化数 | DHW4变化数 | LSTM输出RMS °C |',
        '|---|---|---|---|---|---|---|---|']
    for r in configs:
        if not r['origin'].startswith('v12_'):continue
        lines.append(f'| {r["point"]} | {r["daily_detected"]}/{r["daily_trials"]} | {r["weekly_detected"]}/{r["weekly_trials"]} | {r["daily_RMS_C"]} | {r["weekly_RMS_C"]} | {r["MHW_changed_values"]} | {r["DHW4_changed_values"]} | {r["lstm_output_RMS_C"]} |')
    lines += ['', '## 信息条件与解释边界', '',
        '- NSHGW只移动邻接空bin的一个占用bin；记录预测器、峰与方向。可逆性在完整成品上核验，不能等同于攻击后的可靠恢复。',
        '- Ontology嵌入端使用Original派生状态与气候参照。日尺度保护p90超越及HotSpot纳入状态，周尺度保护季节气候均值的超越状态；直接约束的结果保持必须与未约束的强度、累计量和重建分开解释。',
        '- Medical CP使用训练标签；检测侧η/β可重建被选原值，因此标为Original等价辅助信息。辅助信息成本不能忽略，不能称完全盲检测。训练CP保持不自动推出新数据CP或事件保持。',
        '- Physics-aware仅支持固定100位消息，实际可选消息数为1；采样信息与模型公开，不支持秘密密钥所有权主张。其负例是Original的固定声明及错误消息声明。ACC是训练气候均值参照下的异常相关损失，不是一般物理方程或MHW保持保证。',
        '- Sion和Energy开发配置与v11初始失败并列；不把改进后的结果回填旧记录，也不将开发选择称独立检验。',
        '- 本轮另保留24条被技术修复替代的初始尝试：Physics-aware元数据序列化失败12条、Ontology原生比例处理修复12条。最终66份新成品来自42份初次有效结果与24份独立修复结果；90次尝试不能当作90次独立有效重复。',
        '- 科学要求仍区分领域定义、研究结果保持场景及实际业务要求。容差表为假设敏感性分析，未据此宣称普遍“可用/不可用”。',
        '- 每配置每产品3次：若零失败，独立同分布假设下单侧95%上界仍约0.6316；20组负例若零接受，上界约0.1391。此处宿主固定且比较相关，不据此认证总体率。', '',
        '## 文件与复算', '',
        '- [用途对比表](purpose_comparison.csv)：检测、信息量、辅助信息、组别、科学要求及联合结果。',
        '- [配置表](configuration_comparison.csv)、[方法表](method_grouped_comparison.csv)、[任务覆盖](method_task_coverage.csv)。',
        '- [失败原因与边界](boundary_report.md)、[开发验证](development_report.md)、[真实案例](mechanism_cases.json)。',
        '- [重建变化与容差敏感性](tolerance_sensitivity.csv)：保留输出变化、局部区域、误差变化及门槛条件。',
        '- [33项文献进度](literature_progress.csv)：23已运行，5需独立协议，5待机制证据。',
        '- [核验结果](verification.json)：新成品回读、代表嵌入/检测/科学重放、系数重建、训练划分与历史哈希。',
        '- 复算脚本：`scripts/rp1/report_expanded_panel_v12.py`及`verify_expanded_panel_v12.py`；重新训练/嵌入须使用新目录，当前配置与证据冻结。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    boundary=['# 失败原因与适用边界 v12', '',
        '不以单一失败标签代替原因：水印恢复、负例、产品限制、科学结果变化分别登记。下面按方法汇总，试验配置和产品不同，不能直接据计数排名。', '',
        '| 方法 | 恢复失败 | 负例接受 | 数据约束失败 | 总成品 |', '|---|---|---|---|---|']
    for m in methods:
        rr=[r for r in failures if r['method']==m['method']]
        recovery=sum('message_or_presence_not_recovered' in r['gate_reasons'] for r in rr)
        negative=sum('negative_control_accepted' in r['gate_reasons'] for r in rr)
        constraints=sum(any(t in r['gate_reasons'] for t in ['native_valid_range','uncertainty_bound','uncertainty_missing']) for r in rr)
        boundary.append(f'| {m["method"]} | {recovery} | {negative} | {constraints} | {len(rr)} |')
    boundary+=['', '## 新方法的机制观察', '']
    for case in cases:
        r=case['metrics'];d=case['diagnostics']
        boundary.append(f'- **{case["point"]} 日尺度r0**：恢复={r["detected"]}，数据约束={r["input_constraints_met"]}，RMS={r["input_RMS_C"]:.7g}°C，MHW成员变化={r["MHW_changes"]}，DHW4/8变化={r["DHW_ge4_changes"]}/{r["DHW_ge8_changes"]}。')
        if 'relation_state_changes' in d:boundary.append(f'  直接受约束状态变化数={d["relation_state_changes"]}；不据此推断DHW累计、MHW强度/类别或重建保持。')
        if 'scientific_label_audit' in d:boundary.append(f'  固定训练离散化下，评价宿主CP最大变化={d["scientific_label_audit"]["CP_max_difference_pp"]:.6g}个百分点；该审计未用于调参。')
        for example in case['examples']:
            boundary.append(f'  {example["task"]}案例：{example["date"]}，({example["latitude"]}, {example["longitude"]})，{example["original_C"]:.2f}→{example["marked_C"]:.2f}°C，状态{example["original_state"]}→{example["candidate_state"]}。')
    boundary+=['', '保存后的完整恢复仅在原始配对宿主和完整辅助信息条件下检查。当前未新增攻击实验、跨领域数据或新独立宿主。科学任务是日MHW/DHW诊断和周固定模型重建，不是ENSO预测或MHW预报。', '',
        'Sion开发改善包含搜索、分组及冗余等同时变化，不能单独归因；Energy的物理预算消除了上一轮大幅扰动，但检测、逐点产品err限制和科学事件保持仍须分别核验。Physics-aware若仍失败，结论仅限当前训练预算和适配，不推广至论文所有配置。']
    (OUT/'boundary_report.md').write_text('\n'.join(boundary)+'\n')
    development_report()


if __name__=='__main__':make()
