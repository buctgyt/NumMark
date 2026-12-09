"""Recount the v9 panel into configuration, purpose and tolerance tables."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta
import run_expanded_panel_v9 as run

ROOT,OUT=run.ROOT,run.OUT
read,dump,write_csv=run.read,run.dump,run.write_csv


def interval(values):
    a=[float(v) for v in values]
    return f'{min(a):.4g}–{max(a):.4g}' if a else '未计算'


def make_report():
    cfg=run.check_sources()
    daily=[read(p) for p in sorted((OUT/'daily').glob('*/r*/metrics.json'))]
    weekly=[read(p) for p in sorted((OUT/'weekly').glob('*/r*/metrics.json'))]
    reconstruction=[read(p) for p in sorted((OUT/'reconstruction').glob('*/*.json')) if p.name!='audit.json']
    recon=[r['metrics'] for r in reconstruction]
    assert len(daily)==len(weekly)==len(cfg['points'])*cfg['repeats']
    assert len({r['method'] for r in daily})==len({r['method'] for r in weekly})==15
    summaries=[];purpose=[];tolerance=[]
    for p in cfg['points']:
        dd=[r for r in daily if r['point']==p['id'] and r['status']=='computed']
        ww=[r for r in weekly if r['point']==p['id'] and r['status']=='computed']
        rr=[r for r in recon if r['point']==p['id']]
        ll=[r for r in rr if r['condition']=='lstm_seed0']
        row=dict(point=p['id'],method=p['method'],information_bits=p['information_bits'],
            Original_required=p['method']=='TabularMark',daily_computed=len(dd),weekly_computed=len(ww),
            daily_detected=sum(r['detected'] for r in dd),weekly_detected=sum(r['detected'] for r in ww),
            daily_input_met=sum(r['input_constraints_met'] for r in dd),weekly_input_met=sum(r['input_constraints_met'] for r in ww),
            daily_observed_gate=sum(r['observed_gate'] for r in dd),weekly_observed_gate=sum(r['observed_gate'] for r in ww),
            daily_MHW_member_preserved=sum(r['MHW_changes']==0 for r in dd),
            daily_MHW_full_structure_preserved=sum(mhw_structure(r) is True for r in dd),
            daily_DHW48_preserved=sum(r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0 for r in dd),
            daily_MHW_member_joint=sum(r['observed_gate'] and r['MHW_changes']==0 for r in dd),
            daily_DHW48_joint=sum(r['observed_gate'] and r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0 for r in dd),
            daily_input_RMS_C=interval(r['input_RMS_C'] for r in dd),weekly_input_RMS_C=interval(r['input_RMS_C'] for r in ww),
            MHW_changed_values=interval(r['MHW_changes'] for r in dd),DHW4_changed_values=interval(r['DHW_ge4_changes'] for r in dd),DHW8_changed_values=interval(r['DHW_ge8_changes'] for r in dd),
            lstm_output_RMS_C=interval(r['output_RMS_C'] for r in ll),lstm_error_change_C=interval(r['task_RMSE_change_C'] for r in ll),
            daily_side_bytes=interval(r['side_bytes'] for r in dd),weekly_side_bytes=interval(r['side_bytes'] for r in ww),
            reconstruction_conditions=len({r['condition'] for r in rr}),reconstruction_rows=len(rr))
        summaries.append(row)
        for r in dd:
            for task,science_ok in [('MHW_membership',r['MHW_changes']==0),('MHW_full_structure',mhw_structure(r)),('DHW_ge4_ge8',r['DHW_ge4_changes']==0 and r['DHW_ge8_changes']==0)]:
                reasons=[]
                if not r['detected']:reasons.append('watermark_detection_failed')
                if not r['input_constraints_met']:reasons.append('product_input_constraint_failed')
                if r['correct_Original_accept'] or r['null_accepted']:reasons.append('negative_control_accepted')
                if science_ok is False:reasons.append('specified_scientific_result_changed')
                if science_ok is None:reasons.append('complete_event_coverage_insufficient')
                purpose.append(dict(point=p['id'],method=p['method'],branch='daily',repeat=r['repeat'],task=task,
                    science_only='insufficient' if science_ok is None else ('met' if science_ok else 'not_met'),
                    observed_joint='met' if science_ok and r['observed_gate'] else ('insufficient' if science_ok is None and r['observed_gate'] else 'not_met'),
                    reason=';'.join(reasons),information_bits=p['information_bits'],Original_required=r['Original_required'],side_bytes=r['side_bytes'],actual_use_status=r['actual_use_status']))
        for r in rr:
            wr=next(w for w in ww if w['repeat']==r['repeat'])
            for task,good in [('RECON_OUTPUT',r['output_RMS_C']==0),('RECON_NO_ERROR_INCREASE',r['task_RMSE_change_C']<=0)]:
                reasons=[]
                if not wr['detected']:reasons.append('watermark_detection_failed')
                if not wr['input_constraints_met']:reasons.append('product_input_constraint_failed')
                if wr['correct_Original_accept'] or wr['null_accepted']:reasons.append('negative_control_accepted')
                if not good:reasons.append('specified_reconstruction_result_changed')
                purpose.append(dict(point=p['id'],method=p['method'],branch='weekly',repeat=r['repeat'],task=task,condition=r['condition'],
                    science_only='met' if good else 'not_met',observed_joint='met' if good and wr['observed_gate'] else 'not_met',reason=';'.join(reasons),
                    information_bits=p['information_bits'],Original_required=wr['Original_required'],side_bytes=wr['side_bytes'],actual_use_status=wr['actual_use_status']))
        for condition in sorted({r['condition'] for r in rr}):
            aa=[r for r in reconstruction if r['metrics']['point']==p['id'] and r['metrics']['condition']==condition]
            for tau in (0.,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.1):
                main=[r['metrics']['output_RMS_C']<=tau for r in aa]
                joint=[v and all(g['output_RMS_C']<=tau for g in r['regions'].values()) for v,r in zip(main,aa)]
                tolerance.append(dict(point=p['id'],method=p['method'],condition=condition,hypothetical_tolerance_C=tau,
                    trials=len(aa),main_pass=sum(main),main_and_regions_pass=sum(joint),
                    watermark_input_and_main_pass=sum(v and r['metrics']['observed_gate'] for v,r in zip(main,aa)),status='sensitivity_only_not_operational_threshold'))
    write_csv(OUT/'configuration_comparison.csv',summaries)
    write_csv(OUT/'purpose_comparison.csv',purpose);write_csv(OUT/'tolerance_sensitivity.csv',tolerance)
    coverage=[]
    for method in sorted({p['method'] for p in cfg['points']}):
        for task,source in [('MHW',daily),('DHW',daily),('fixed_reconstruction',weekly)]:
            aa=[r for r in source if r['method']==method]
            nr=len([r for r in recon if r['method']==method]) if task=='fixed_reconstruction' else sum(r['status']=='computed' for r in aa)
            coverage.append(dict(method=method,task=task,registered=len(aa),computed=sum(r['status']=='computed' for r in aa),result_rows=nr,
                status='completed' if all(r['status']=='computed' for r in aa) and nr>0 else 'explicit_failure',
                failures=';'.join(r.get('reason','') for r in aa if r['status']!='computed')))
    write_csv(OUT/'method_task_coverage.csv',coverage)
    lines=['# RP1 扩展 baseline 首轮统一比较','',
        '本轮为 15 种方法、18 个配置、两个固定宿主、每配置每宿主 3 次新嵌入；现有 13 种全部进入比较。新增 TAB-DRW 数值适配与 SDHSW 海温适配。候选审查有 8 项，只有这 2 项计入本轮已实现方法。',
        '', '## Material Passport', '',
        '- 类型：真实执行的探索性固定宿主比较；AI 辅助实现、运行与核查；非独立人工复审。',
        '- 依据：`protocol.json`、保存成品与侧信息、逐次检测、科学变化、固定模型输出系数及来源哈希。',
        '- 不推断跨宿主稳定性、攻击鲁棒性、跨领域通用性或实际业务安全；旧结果未混入本轮计数。',
        '', '## 1 共同条件与边界', '',
        '日尺度：2020 全年、932 个原生格点；2019/2021 保持 Original，固定旧气候参考。MHW 为事件诊断，DHW 为 OISST 适配热应力诊断，均不是预报。周尺度：2019-12-29 至 2020-12-20 的 52 周、44219 海洋格点；LSTM 使用完整 364 周输入上下文，仅最后 52 周嵌入与评分。日/周是两个产品分支，不冒充相同宿主。',
        '', '全部成品按原生 int16 精度回读；相同坐标、时间和参考保持不变。固定 LSTM seed0 在 CUDA 推理，POD 用两个固定随机缺测掩码及 Niño3.4 区域缺测；均未重新训练。POD 隐藏格点加权评分与 LSTM 全场评分分开解释。',
        '', '配置未按本轮科学结果选择。存在性与消息、16/48/64/216 信息位、Original 访问与辅助信息不同，不能直接声称容量或资源公平排名；本轮是共同任务条件比较，不是匹配失真的最终排名。',
        '', '## 2 全配置结果', '',
        '计数分母均为 3。MHW、DHW 列是科学结果单独保持；检测列不等于同时通过输入与负例检查。误差变化为“水印候选 − Original”，负值只说明本条件下记录误差下降。', '',
        '| 方法／配置 | 信息位 | 日检测 | MHW 成员保持 | DHW≥4/8保持 | 周检测 | LSTM 输出RMS变化 ℃ | LSTM RMSE差 ℃ |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    for r in summaries:
        lines.append(f"| {r['method']} / {r['point']} | {r['information_bits']} | {r['daily_detected']}/3 | {r['daily_MHW_member_preserved']}/3 | {r['daily_DHW48_preserved']}/3 | {r['weekly_detected']}/3 | {r['lstm_output_RMS_C']} | {r['lstm_error_change_C']} |")
    lines+=['','完整的输入约束、负例、辅助字节、变化数量、事件结构与联合判定见 [配置表](configuration_comparison.csv)、[用途表](purpose_comparison.csv) 和各方法逐次记录。检测失败与输入约束失败配置仍保留科学和下游计算。',
       '', '## 3 如何解释适用性', '',
       '“严格保持”是指定科学结果的研究情景，不是要求 baseline 严格复现原论文。MHW 成员、完整事件结构与类别分别检查；涉及上下文截断的事件不冒充完整事件证据。DHW≥4/8保持不等同累计量或全部预警等级保持。恢复后数据不替代嵌入态数据。',
       '', '重建提供输出变化分布、任务误差差及三个区域诊断；[容差敏感性](tolerance_sensitivity.csv) 的 8 档容差仅是假设情景，不是科学可用标准。实际用途要求仍为未评价，不阻止条件性比较。',
       '', '3 次嵌入即使全部通过，失败概率的单侧95%上限仍为 '+f"{beta.ppf(.95,1,3):.2%}"+'；不能据此称稳定。r000 的20组负例若全部拒绝，对该固定候选及负例生成规则的上限为 '+f"{beta.ppf(.95,1,20):.2%}"+'。其余重复各有配对负例；模型/掩码数量不计为新嵌入重复。不同配置共享密钥域和消息前缀，用于配对，不能视为相互独立样本。',
       '', '## 4 实现与复算入口', '',
       '- [方法能力与适配登记](../../docs/RP1_Expanded_Baseline_Panel_v9.0.md)：新方法来源、实现差异、8项候选去向。',
       '- [冻结配置](../../configs/rp1/expanded_panel_v9/protocol.json)：参数、宿主、随机性、检测校准与源码/数据/模型哈希。',
       '- [执行脚本](../../scripts/rp1/run_expanded_panel_v9.py)：initialize、embed-daily、embed-weekly、reconstruct；现有输出不可被初始化覆盖。',
       '- [报告脚本](../../scripts/rp1/report_expanded_panel_v9.py)：从保存的逐次结果重新生成表格。',
       '- [核查](verification.json)：成品回读、计数、检测与新增方法嵌入重放；[模型核查](reconstruction/audit.json) 保留 Original 复算一致性。',
       '', '## 5 下一轮依据', '',
       '先依据本表处理容量不足、负例接受、输入约束或科学判断变化的具体原因，再扩大独立宿主和重复数。新增候选继续按机制核查推进；WATERMILL 的历史代码线索和 Dataset DWT 的复数同步条件已更新，不能沿用“都没有代码/全文”的笼统说法。扩展不能通过把同一方法不同参数重复计数来完成。','']
    (OUT/'report.md').write_text('\n'.join(lines))
    dump(OUT/'summary.json',dict(methods=15,configurations=18,daily_embeddings=len(daily),weekly_embeddings=len(weekly),
       computed_daily=sum(r['status']=='computed' for r in daily),computed_weekly=sum(r['status']=='computed' for r in weekly),reconstruction_records=len(recon),
       coverage_rows=len(coverage),purpose_rows=len(purpose),tolerance_rows=len(tolerance),generated_utc=run.now()))
    print(json.dumps(read(OUT/'summary.json'),ensure_ascii=False))


def mhw_structure(r):
    keys=['MHW_disappeared','MHW_new','MHW_original_split','MHW_candidate_merged','MHW_one_to_one_boundary_changed','MHW_one_to_one_category_changed']
    if any(r[k] for k in keys):return False
    if r['MHW_excluded_original'] or r['MHW_excluded_candidate']:return None
    return True


if __name__=='__main__': make_report()
