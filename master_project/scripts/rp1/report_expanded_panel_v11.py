#!/usr/bin/env python3
"""Group 19 methods without equating payload, access or training resources."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import run_expanded_panel_v11 as run
import report_expanded_panel_v9 as old_report

ROOT,OUT=run.ROOT,run.OUT
base=run.base
read,dump,write_csv=base.read,base.dump,base.write_csv


def group(method):
    if method=='TabularMark':return '存在性／需Original'
    if method in run.adapter.PRESENCE:return '存在性／无需Original'
    if method=='ST-Mark':return '消息／公开几何参考'
    if method=='Energy-frequency-NN-OISST-adapted':return '消息／训练模型＋密钥'
    if method in ['QIM','RCV-adapted','DatasetDWT-aligned-real-OISST-adapted','Sion-statistical-OISST-adapted']:
        return '消息／公共参数＋密钥'
    return '消息／成品相关辅助信息＋密钥'


def batches():
    return [('v9_reused',run.OLD_OUT,read(run.OLD_CFG)),('v11_new',OUT,read(run.CFG)),
            ('v11_energy_refinement',OUT/'energy_refinement',read(ROOT/'configs/rp1/expanded_panel_v11/energy_refinement.json'))]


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
        for branch,target in [('daily',daily),('weekly',weekly)]:
            target.extend(dict(read(f),origin=origin,artifact_dir=str(f.parent.relative_to(ROOT))) for f in sorted((folder/branch).glob('*/r*/metrics.json')))
        for f in sorted((folder/'reconstruction').glob('*/*.json')):
            if f.name=='audit.json':continue
            rec=read(f);recon.append(dict(rec,origin=origin,artifact=str(f.relative_to(ROOT))))
    assert len({p['method'] for p in points})==19
    assert len({p['id'] for p in points})==len(points)==28
    assert len(daily)==len(weekly)==84
    assert len(recon)==336
    configs=[];purposes=[];failures=[];tolerances=[]
    for p in points:
        dd=[r for r in daily if r['point']==p['id'] and r['status']=='computed']
        ww=[r for r in weekly if r['point']==p['id'] and r['status']=='computed']
        rr=[r for r in recon if r['metrics']['point']==p['id']]
        shared=0
        if p['method'].startswith('Energy-'):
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
    literature=base.core.rows(ROOT/'results/rp1_adaptation_audit_v10/adaptation_matrix.csv')
    # UTF-8 BOM is present in the original literature CSV.
    progress=[]
    new_ids={'N03','N05','S03','S04'}
    for r in literature:
        id=r.get('id',r.get('\ufeffid'))
        progress.append(dict(id=id,name=r['name'],v10_status=r['status'],current_status='A' if id in new_ids else r['status'],
            execution='v11 implemented and evaluated' if id in new_ids else ('v9 implemented and reused' if r['status']=='A' else 'not yet implemented in local benchmark'),
            evidence='results/rp1_expanded_panel_v11/report.md' if id in new_ids else 'results/rp1_adaptation_audit_v10/adaptation_matrix.csv'))
    write_csv(OUT/'literature_progress.csv',progress)
    summary=dict(methods=19,configurations=len(configs),reused_methods=15,new_methods=4,
        reused_saved_artifacts=108,new_saved_artifacts=60,total_saved_artifacts=168,daily_records=len(daily),weekly_records=len(weekly),
        reused_reconstruction_records=216,new_reconstruction_records=120,reconstruction_records=len(recon),
        purpose_rows=len(purposes),coverage_rows=len(coverage),tolerance_rows=len(tolerances),
        new_initial_configurations=8,additional_development_refinement_configurations=2,
        neural_training_runs=4,training_seeds_per_product=1,neural_loss_settings=2,
        literature_status_counts=dict(Counter(r['current_status'] for r in progress)),
        actual_use_status='not_evaluated_no_sourced_operational_requirement',generated_utc=base.now(),date_local='2026-10-19',timezone='Asia/Shanghai')
    dump(OUT/'summary.json',summary)
    render_report(methods,configs,cases,summary,failures)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def mechanism_cases(daily,folders):
    run.configure();s=base.load_state('daily');cases=[]
    _,_,doy=base.science.calendar(s['dates']);threshold=s['cl']['threshold'][doy]
    for point in ['dataset_dwt_low','watermill_lsb','sion_low','sion_high','energy_full','energy_full_refined']:
        r=next(x for x in daily if x['point']==point and x['repeat']==0)
        folder=folders[point]/'daily'/point/'r000';meta=read(folder/'metadata.json')
        y=s['full'].copy();packed=base.load_candidate(folder,s['q']);y[s['ev']]=packed.T*s['scale']
        case=dict(point=point,metrics=r,diagnostics=meta['diagnostics'],examples=[])
        changed=np.load(folder/'scientific_changes.npz');ti=changed['MHW_time'];ci=changed['MHW_cell']
        if len(ti):
            cross=(s['full'][ti,ci]>threshold[ti,ci])!=(y[ti,ci]>threshold[ti,ci])
            unchanged=s['full'][ti,ci]==y[ti,ci]
            picks=[]
            for tag,mask in [('threshold_crossing',cross),('temporal_event_propagation_at_unmodified_value',unchanged)]:
                if mask.any():picks.append((tag,int(np.flatnonzero(mask)[0])))
            for tag,j in picks:
                t,c=int(ti[j]),int(ci[j])
                case['examples'].append(dict(kind=tag,date=str(s['dates'][t]),latitude=float(s['c']['lat'][c]),longitude=float(s['c']['lon'][c]),
                    original_C=float(s['full'][t,c]),candidate_C=float(y[t,c]),delta_C=float(y[t,c]-s['full'][t,c]),MHW_threshold_C=float(threshold[t,c]),
                    original_member=bool(changed['MHW_original'][j]),candidate_member=bool(changed['MHW_candidate'][j])))
        cases.append(case)
    return cases


def render_report(methods,configs,cases,s,failures):
    lines=['# RP1 19种方法分组用途比较 v11','',
        '日期：2026-10-19（Asia/Shanghai）。已实现并运行首批4项适配：Dataset DWT、WATERMILL Pairing、Sion、Energy频域神经方法。与经哈希核对的v9既有15种合并为19种；运行成功不等于水印检测、产品约束或科学结果保持通过。','',
        '## Material Passport','',
        '- 类型：实际代码实验及历史证据合并；AI辅助实现与核查，非独立人工审稿。',
        '- 核查入口：[verification.json](verification.json)、[旧结果复用核查](reuse_verification.json)。来源读取与实现差异见[方法说明](../../docs/RP1_Expanded_Baseline_Panel_v11.0.md)。',
        '- 范围：固定OISST日/周宿主、指定检测与科学用途。未证明跨宿主稳定性、攻击鲁棒性、跨领域适用或业务安全。','',
        '## 1 执行量与比较条件','',
        f'共{s["configurations"]}配置、168份保存成品（复用108、新增60），336条固定重建记录（复用216、新增120）。19方法×3任务共57条覆盖登记；4项新增方法各有两档初始设置，Energy另保留两档补充模型设置。每配置每产品3次嵌入；这些计数不能作为独立宿主或训练重复数量。',
        '', '日尺度为2020年366日×932格点，2019/2021为Original上下文；周尺度52周×44219格点，固定LSTM使用364周输入上下文，另有3个POD缺测条件。相同原生保存、数据/模型/科学参考和评分支持集；复用旧结果并不声称重新运行全部15种。新旧使用同一配对密钥/消息域。',
        '', '功能、信息位、成品侧信息与训练模型成本分别登记。参数搜索和训练预算不同、实际扰动不同，本报告不作全方法总排名或声称等容量/等失真最优。科学阈值用于事件定义，零变化等要求是明确登记的研究场景；实际业务用途仍为未评价。',
        '', 'Energy初始较强失真惩罚在开发集导致解码退化；原配置全部保留。单独的较低惩罚补充训练仅用相同训练/开发划分选模型；2020宿主本已是探索数据，补充结果不称独立确认。两个产品各一随机种子、两种损失设置，共4次真实CUDA训练。','',
        '## 2 19种方法分组表','',
        '“检测”只指正确声明恢复；“门槛”同时要求输入约束和本批观察到的负例检查。MHW/DHW联合通过还要求对应科学结果保持。表内分母为该方法全部登记配置×3，不能把多个配置合计当方法成功概率。0信息位指无任意消息功能，不是没有存在性签名。','',
        '| 比较组 | 方法 | 信息位 | 日检测／试验 | 周检测／试验 | 日门槛 | 周门槛 | MHW成员联合 | DHW4/8联合 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in methods:
        lines.append(f'| {r["comparison_group"]} | {r["method"]} | {r["information_bits"]} | {r["daily_detected"]}/{r["daily_trials"]} | {r["weekly_detected"]}/{r["weekly_trials"]} | {r["daily_gate"]}/{r["daily_trials"]} | {r["weekly_gate"]}/{r["weekly_trials"]} | {r["MHW_membership_joint"]}/{r["daily_trials"]} | {r["DHW48_joint"]}/{r["daily_trials"]} |')
    lines+=['','完整数据：[分组方法表](method_grouped_comparison.csv)、[28配置表](configuration_comparison.csv)、[逐用途判定](purpose_comparison.csv)、[任务覆盖](method_task_coverage.csv)。完整MHW结构、连续变化及重建条件不能被上表两项简写替代。','',
        '## 3 四项新增方法的全部设置','',
        '每格计数分母3；RMS范围单位°C。MHW/DHW列为科学结果单独保持，需结合门槛判断。','',
        '| 配置 | 日检测 | 周检测 | 日门槛 | 周门槛 | MHW成员保持 | DHW4/8保持 | 日输入RMS | LSTM输出RMS |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in configs:
        if r['origin']=='v9_reused':continue
        lines.append(f'| {r["point"]} | {r["daily_detected"]}/3 | {r["weekly_detected"]}/3 | {r["daily_gate"]}/3 | {r["weekly_gate"]}/3 | {r["MHW_membership_preserved"]}/3 | {r["DHW48_preserved"]}/3 | {r["daily_RMS_C"]} | {r["lstm_output_RMS_C"]} |')
    lines+=['','## 4 失败原因、变化与不确定性','',
        '逐次失败分解见[failure_reasons.csv](failure_reasons.csv)；机制解释和实例见[适用边界报告](boundary_report.md)。检测失败、约束超限和科学结果改变分别保留；未提取到水印时的低科学误差，不能作为“有效且低损伤水印”的成功证据。',
        '', '重建同时报告输出变化、对共同参照的任务误差变化及局部区域差异；假设容差曲线见[tolerance_sensitivity.csv](tolerance_sensitivity.csv)，不把任意容差冒充实际业务标准。不同日/周成品不拼成联合通过。',
        '', '每配置只有3次固定宿主嵌入；0/3失败仍对应很宽的不确定区间。r000的20组错误密钥族是条件性负例，其余重复各1组；不等于总体误报率认证。Energy单窗口恢复与多窗口同消息聚合分开，聚合重复不增加独立信息位。',
        '', '## 5 复算入口','',
        '- 新4项执行：[run_expanded_panel_v11.py](../../scripts/rp1/run_expanded_panel_v11.py)，冻结[protocol.json](protocol.json)。',
        '- 补充模型：[refine_energy_v11.py](../../scripts/rp1/refine_energy_v11.py)，独立[补充协议](energy_refinement/protocol.json)。',
        '- 汇总：[report_expanded_panel_v11.py](../../scripts/rp1/report_expanded_panel_v11.py)；核查：[verify_expanded_panel_v11.py](../../scripts/rp1/verify_expanded_panel_v11.py)。',
        '- [33项进度表](literature_progress.csv)：19已有运行、4项可推进实现、5项独立协议、5项待机制证据；历史v10审查表不回写。','']
    (OUT/'report.md').write_text('\n'.join(lines))
    boundaries=['# 19种方法失败原因与适用边界','',
        '本报告定位已测配置的失败层次，不把本地适配等同原论文完整能力。业务“科学可用”不作无来源认证。完整实例与原始字段见[mechanism_cases.json](mechanism_cases.json)。','',
        '## 1 全方法失败分解','',
        '分母为日/周合计、全部登记配置的成品数；失败原因可同时出现，不能相加当独立失败次数。科学结果改变另见逐用途表，不能与检测失败混为一种结论。','',
        '| 方法 | 成品数 | 检测未恢复 | 负例被接受 | 产品范围/误差问题 |',
        '|---|---:|---:|---:|---:|']
    for m in methods:
        ff=[r for r in failures if r['method']==m['method']]
        boundaries.append(f'| {m["method"]} | {len(ff)} | {sum("message_or_presence_not_recovered" in r["gate_reasons"] for r in ff)} | {sum("negative_control_accepted" in r["gate_reasons"] for r in ff)} | {sum(any(s in r["gate_reasons"] for s in ["native_valid_range_violation","modified_value_exceeds_registered_uncertainty_bound","uncertainty_missing_at_modified_values"]) for r in ff)} |')
    boundaries+=['','现有方法的功能边界继续保留：ST-Mark使用公开参考；TabularMark需要对齐Original；B²Mark为数值存在性分支；WGTD为后编辑适配；SCPW与原文机制的完整对应仍未核实。消息、存在性、可逆恢复和完整购买者追踪不能互相替代。其余访问/载荷边界见[方法登记](../../docs/RP1_Expanded_Baseline_Panel_v9.0.md)。','',
        '## 2 新增方法的机制边界','',
        '| 方法 | 机制层面保留什么 | 本轮应如何解释边界 |',
        '|---|---|---|',
        '| Dataset DWT | 几何参考级奇偶编码、Haar近似系数、帧内多数票 | 已知时间帧边界；不支持原复数同步。系数尺度与SST幅值相关，小RMS仍可改变阈值与事件结构。 |',
        '| WATERMILL Pairing | 同约束依赖的成对反向位修改；每区域/日期未加权求和严格保持 | 保存后的求和约束成立不代表逐点阈值、事件持续或区域加权统计保持；配对位置/位索引成本必须计入。 |',
        '| Sion | 均值＋c×标准差的violators比例、双阈值、受约束修改与跳过 | 当前局部时间组、0.05/0.1°C界限下子集可能无法编码。跳过后原值仍参与盲提取，统计偏向可能压过有效载体；仅说明该配置，不推称原方法无解。 |',
        '| Energy | 频率归一化、卷积编码/解码、残差、噪声及联合损失 | 强惩罚可使解码退化；降低惩罚可能恢复载荷同时增大科学修改。训练/选参失效与保存后检测、产品约束失败分别报告；未做多模型种子稳定性。 |','',
        '## 3 保存成品中的具体案例','']
    for case in cases:
        r=case['metrics'];diag=case['diagnostics']
        boundaries += [f'### {case["point"]}，日尺度重复0','',
            f'正确消息恢复：{r["detected"]}；BER={r["BER"]}；输入约束通过：{r["input_constraints_met"]}；输入RMS={r["input_RMS_C"]:.6g}°C，最大修改={r["input_max_C"]:.6g}°C；MHW成员变化{r["MHW_changes"]}个格点日；DHW≥4/≥8变化分别为{r["DHW_ge4_changes"]}/{r["DHW_ge8_changes"]}。','']
        if 'max_sum_error_ticks' in diag:boundaries += [f'逐区域/日期求和最大整数误差为{diag["max_sum_error_ticks"]}；使用{diag["pairs"]}对位置。这是约束保持但事件仍可能变化的直接对照。','']
        if 'skipped_subsets' in diag:boundaries += [f'共{diag["subsets"]}个子集，其中{diag["successful_subsets"]}个满足目标编码，{diag["skipped_subsets"]}个回退。没有把未成功子集从科学评价支持集删去。','']
        for e in case['examples']:
            boundaries.append(f'- {e["date"]}，({e["latitude"]:.3f}, {e["longitude"]:.3f})：Original {e["original_C"]:.4f}°C → 成品{e["candidate_C"]:.4f}°C；参考阈值{e["MHW_threshold_C"]:.4f}°C，成员{e["original_member"]} → {e["candidate_member"]}；类型：{e["kind"]}。')
        boundaries.append('')
    boundaries+=['## 4 结论范围与下一步','',
        '这里既有变化案例，也在用途表中保留满足指定要求的配置。未变化只是该任务/条件的证据，不自动扩展至其他用途。对于检测失败的Sion应首先在开发时段检查子集划分、阈值与载荷密度；Energy应比较模型损失/缩放与检测-科学变化权衡，并做独立训练种子验证。DWT/WATERMILL优先深化小扰动、局部阈值和时间传播的成对案例。',
        '', '下一批baseline仍为NSHGW、Ontology、Medical CP和Physics-aware；新增方法的参数优化与新宿主验证应按待支持结论推进，不能以当前19种或3次重复宣告benchmark完成。','']
    (OUT/'boundary_report.md').write_text('\n'.join(boundaries))


if __name__=='__main__':make()
