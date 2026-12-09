"""Join use requirements, saved embeddings, fixed tasks and uncertainty.

This presentation layer never selects configurations or changes thresholds.
Each of the 57 condition/configuration rows has 30 embedding trials.
"""
from pathlib import Path
import numpy as np
import run_reconstruction_validation_v5 as v

def verdict(embedding,scientific):
    c=embedding['constraints'];reasons=[]
    if not scientific:reasons.append('named_scientific_requirement_failed')
    if not embedding['positive_full_host']:reasons.append('positive_detection_failed')
    if embedding['false_family']:reasons.append('observed_null_acceptance')
    if c['sigma_violations']:reasons.append('input_uncertainty_constraint_failed')
    if c['invalid_range']:reasons.append('input_range_failed')
    if c['unknown_sigma_modified']:reasons.append('modified_input_uncertainty_unknown')
    status='not_met' if any(x!='modified_input_uncertainty_unknown' for x in reasons) else 'insufficient' if reasons else 'met'
    return status,';'.join(reasons)

def main():
    assert v.read(v.OUT/'verification.json')['status']=='PASS';v.verify_sources()
    em=v.records();index={(e['point'],e['repeat']):e for e in em}
    ds=[v.read(p) for p in sorted((v.OUT/'downstream').glob('*/*_r*.json'))]
    assert len(ds)==1710 and len({(d['condition'],d['point'],d['repeat']) for d in ds})==1710
    out=v.OUT/'report';out.mkdir(exist_ok=True);metrics=[];requirements=[];regions=[];cases=[];weekly=[];detect=[];capabilities=[];dates=v.reference()['dates']
    for e in em:
        for c in e['checks']:detect.append(dict(point=e['point'],repeat=e['repeat'],**c))
        capabilities.append(dict(point=e['point'],repeat=e['repeat'],method=e['method'],information_bits=e['information_bits'],coded_bits=e['coded_bits'],message=e['payload_hex'],blocks=7,detection_Original_access=False,positive_blocks=sum(c['accepted'] for c in e['checks'] if c['stage']=='positive'),positive_full_host=e['positive_full_host'],false_family=e['false_family'],side_bytes=sum(b['side_bytes'] for b in e['blocks']),aux_bytes=sum(b['aux_bytes'] for b in e['blocks']),**e['constraints']))
    for d in ds:
        e=index[d['point'],d['repeat']];base=dict(point=d['point'],repeat=d['repeat'],condition=d['condition']);m=d['metrics']
        metrics.append(dict(**base,**m,**d['mechanism'],observed_joint_gate=e['observed_joint_gate'],information_bits=e['information_bits']))
        for name in ['RECON_OUTPUT','RECON_NO_INCREASE']:
            status,reasons=verdict(e,m[name]);requirements.append(dict(**base,requirement=name,scientific_requirement_met=m[name],status=status,reasons=reasons,information_bits=e['information_bits'],detection_Original_access=False,positive_full_host=e['positive_full_host'],false_family=e['false_family'],unknown_sigma_modified=e['constraints']['unknown_sigma_modified'],actual_requirement_source='unconfirmed'))
        regions += [dict(**base,**r) for r in d['regions']]
        cases.append(dict(**base,**d['case'],global_RMSE_change_C=m['task_RMSE_change_C'],RECON_NO_INCREASE=m['RECON_NO_INCREASE']))
        f=v.OUT/'downstream'/d['condition']/f"{d['point']}_r{d['repeat']:03d}.npz"
        with np.load(f) as archive:
            z={k:archive[k] for k in ['weekly_original_RMSE_C','weekly_candidate_RMSE_C','weekly_output_RMS_C','weekly_observed_modified_values']}
        for t,date in enumerate(dates):
            weekly.append(dict(**base,date=str(date),original_RMSE_C=float(z['weekly_original_RMSE_C'][t]),candidate_RMSE_C=float(z['weekly_candidate_RMSE_C'][t]),output_RMS_C=float(z['weekly_output_RMS_C'][t]),observed_modified_values=int(z['weekly_observed_modified_values'][t])))
    # Correct inference unit and complete paired message schedule.
    for i in range(30):assert index['p031',i]['payload_hex']==index['gahsw_b64',i]['payload_hex']
    summary=[]
    for pid in ['p016','p031','gahsw_b64']:
        for condition in sorted({d['condition'] for d in ds}):
            rr=[r for r in metrics if r['point']==pid and r['condition']==condition];assert len(rr)==30
            vv=[r for r in requirements if r['point']==pid and r['condition']==condition]
            ss=dict(point=pid,condition=condition,n_embeddings=30,scientific_output_met=sum(r['RECON_OUTPUT'] for r in rr),scientific_no_increase_met=sum(r['RECON_NO_INCREASE'] for r in rr))
            for name in ['RECON_OUTPUT','RECON_NO_INCREASE']:
                a=[r for r in vv if r['requirement']==name];k=sum(r['status']!='met' for r in a)
                ss[name+'_joint_met']=30-k;ss[name+'_not_met']=sum(r['status']=='not_met' for r in a);ss[name+'_insufficient']=sum(r['status']=='insufficient' for r in a)
                ss[name+'_nonmet_upper95']=v.interval(k,30)['upper95']
            for field in ['task_RMSE_change_C','output_RMS_C','output_max_C','observed_input_RMS_C']:
                values=np.array([r[field] for r in rr]);ss[field+'_min']=float(values.min());ss[field+'_max']=float(values.max());ss[field+'_median']=float(np.median(values));ss[field+'_sd']=float(values.std(ddof=1))
            ss['nonincrease_but_any_region_RMSE_increased']=sum(r['RECON_NO_INCREASE'] and any(g['task_RMSE_change_C']>0 for g in next(d for d in ds if d['point']==pid and d['repeat']==r['repeat'] and d['condition']==condition)['regions']) for r in rr)
            summary.append(ss)
    for name,rr in [('metrics',metrics),('requirements',requirements),('regions',regions),('cases',cases),('weekly',weekly),('detection',detect),('capabilities',capabilities),('condition_summary',summary)]:v.write_csv(out/f'{name}.csv',rr)
    false=sum(any(index[p,i]['false_family'] for p in ['p016','p031','gahsw_b64']) for i in range(30))
    null=dict(**v.interval(false,30),scope='fresh host-conditional embedding/key/message families; any null acceptance across three methods and all seven blocks; not fixed-marked-artifact FPR',family_definition=v.read(v.CFG)['detection']['false_family'])
    v.dump(out/'null_summary.json',null)
    lines=['# RP1 固定模型重建用途验证 v5','',
      '本批已把既有周重建案例推进为新嵌入、检测、固定模型推理和用途判定的完整验证。结论对应本地实现、2014—2020 年同一周宿主和指定观测条件；不外推为所有科学用途的可用性。',
      '', '## 本批完成什么', '',
      '- AK、HGW、GAHSW 各 30 次新嵌入，共 90 份完整 364 周成品；两种消息方法每次共享 64 位信息消息，七块重复不增加独立信息量。',
      '- 10 个冻结 LSTM 模型在 CUDA 推理，9 个 POD 掩膜使用原生线性计算，共 1710 个嵌入×模型条件记录、3420 项研究用途判定。每个条件下独立嵌入次数是 30；不能把模型种子、掩膜或周数算作新增独立重复。',
      '- 原训练划分、参数、检测阈值、气候参考和科学要求保持冻结；先核对 Original 重建，再生成新成品。未训练新模型或复刻原论文整套实验。',
      '', '## 新检测与比较条件', '',
      '| 配置 | 功能/信息位 | 全七块正检通过 | 输入约束通过 | 无观测负例误接受 | 辅助信息总大小范围/次 |','|---|---|---:|---:|---:|---:|']
    for pid,label in [('p016','AK γ=10001 ξ=1'),('p031','HGW profile B'),('gahsw_b64','GAHSW 64')]:
        rr=[r for r in capabilities if r['point']==pid];size=[r['side_bytes']+r['aux_bytes'] for r in rr]
        lines.append(f"| {label} | {'存在性/0' if pid=='p016' else '消息/64'} | {sum(r['positive_full_host'] for r in rr)}/30 | {sum(r['input_constraints_met'] for r in rr)}/30 | {sum(not r['false_family'] for r in rr)}/30 | {min(size):,}–{max(size):,} bytes |")
    lines += ['',f"30 个跨方法配对负例族中误接受 {false} 族，单侧 95% 上界 {null['upper95']:.2%}。该界仅对应协议规定的固定宿主与随机生成方式，不是普遍误报率承诺。完整块级分数、BER、缺位和 Original/错误密钥结果见 [detection.csv](detection.csv)。三种检测器均不读取 Original；HGW/GAHSW 需要各自公开辅助信息。空 NPZ 容器字节也计入大小，AK 没有算法辅助信息需求。",'',
      '## 按用途比较', '',
      '下面每个分母都是 30 次嵌入。“输出保持”与“RMSE未增加”均已叠加输入及观测检测门槛。它们是已登记的研究要求；实际业务可接受误差仍未获得来源。不同重建模型的评分支持集和权重不同，只比较同一模型条件内的水印影响。完整 57 行及条件内区间见 [condition_summary.csv](condition_summary.csv)。', '',
      '| 配置 | 固定条件 | 输出保持联合通过 | RMSE未增加联合通过 | 输出 RMS 范围 (℃) | 任务 RMSE 变化范围 (℃) |', '|---|---|---:|---:|---:|---:|']
    display=['lstm_seed0','pod_random_50pct_seed11','pod_block_nino34']
    for condition in display:
        for pid in ['p016','p031','gahsw_b64']:
            r=next(r for r in summary if r['point']==pid and r['condition']==condition)
            lines.append(f"| {pid} | {condition} | {r['RECON_OUTPUT_joint_met']}/30 | {r['RECON_NO_INCREASE_joint_met']}/30 | {r['output_RMS_C_min']:.5g}–{r['output_RMS_C_max']:.5g} | {r['task_RMSE_change_C_min']:.5g} 至 {r['task_RMSE_change_C_max']:.5g} |")
    largest=max(metrics,key=lambda r:abs(r['task_RMSE_change_C']))
    lines += ['', f"全部 1710 条记录中，任务 RMSE 变化绝对值最大为 {abs(largest['task_RMSE_change_C']):.6g}℃，对应 {largest['point']}/r{largest['repeat']:03d}/{largest['condition']}，占该条件 Original RMSE 的 {100*abs(largest['task_RMSE_change_C'])/largest['original_RMSE_C']:.6g}%。全批最大局部输出差异另为 {max(r['output_max_C'] for r in metrics):.6g}℃；全局误差与局部改变量不是同一个量。", '', '同一配置可以满足一种结果要求而不满足另一种；一个条件中的 RMSE 减少不表示提高了真实海温质量。主评分未增加也可能掩盖区域恶化，逐区域结果单列；严格输出不一致不自动证明实际科学用途不能使用。表中各区间是单独条件的点区间，不是 57 个条件的同时置信保证。', '',
      '## 扰动怎样传播到重建结果', '',
      'r000 的三种配置分别执行 LSTM seed0 及 9 个 POD 掩膜的 observed-only / hidden-only 控制：只保留观测位置的扰动，输出应与完整水印输入一致；只保留隐藏位置的扰动，输出应与 Original 一致。控制结论来自实际推理并要求逐值相同。LSTM 同时核算瞬时观测项和历史网络项，分解残差小于 1e-10℃（数值核验精度，不是用途容差）。']
    lines.append('')
    for pid in ['p016','p031','gahsw_b64']:
        rr=[r for r in metrics if r['point']==pid and r['condition']=='lstm_seed0'];changed=[r for r in rr if r['changed_output_weeks_without_current_observed_changes']>0]
        lines.append(f"- {pid}：LSTM seed0 的 30 次中，{sum(r['observed_modified_values']==0 for r in rr)} 次未改动传感器输入；{len(changed)} 次在当周传感器未变化的周仍出现输出变化。瞬时项 RMS 范围 {min(r['instantaneous_output_RMS_C'] for r in rr):.5g}–{max(r['instantaneous_output_RMS_C'] for r in rr):.5g}℃，历史项 RMS 范围 {min(r['history_output_RMS_C'] for r in rr):.5g}–{max(r['history_output_RMS_C'] for r in rr):.5g}℃。")
    examples=[]
    for pid in ['p016','p031','gahsw_b64']:
        sub=[c for c in cases if c['point']==pid and c['condition']=='lstm_seed0']
        for name,subset in [('output_preserved',[c for c in sub if c['output_abs_change_C']==0]),('RMSE_nonincrease',[c for c in sub if c['RECON_NO_INCREASE'] and c['output_abs_change_C']>0]),('RMSE_increase',[c for c in sub if not c['RECON_NO_INCREASE']])]:
            if subset:examples.append(dict(case_type=name,**sorted(subset,key=lambda c:c['repeat'])[0]))
    v.dump(out/'selected_cases.json',dict(selection='first repeat within outcome type, retrospective illustration, not additional evidence or prevalence sampling',cases=examples))
    local=[r for r in summary if r['nonincrease_but_any_region_RMSE_increased']]
    lines += ['',f"57 个配置×模型条件中，{len(local)} 个条件出现至少一份‘主评分 RMSE 未增加、但已登记区域 RMSE 增加’的成品。此数是条件覆盖计数，不能当作独立样本比例。",'',
      '跨 POD 掩膜的结果比较同时改变观测位置和主评分支持集，因此通过数的反转不能全部归因于观测位置。更直接的评分要求对照是：在同一成品、同一模型和同一输出下，分别检查主评分与预先登记区域的误差。', '',
      '每份成品的主评分支持集最大输出差异及对应真实输入参考、局部误差均见 [cases.csv](cases.csv)；满足/失败的代表例见 [selected_cases.json](selected_cases.json)。误差分解与时间传播量级见 [机制案例](mechanism_cases.md)，全部条件的通过次数见 [图](../figures/README.md)。案例按结果类型回顾选择，仅用于解释。完整周轨迹见 [weekly.csv](weekly.csv)，区域误差见 [regions.csv](regions.csv)。', '',
      '## Original 能力与证据限度', '',
      'Original 的 LSTM 结果重新与历史 CUDA RMSE 核对，并报告同一基底的瞬时项对照；POD 与历史隐藏点输出核对，并报告训练气候态对照。见 [LSTM 核验](../downstream/lstm_audit.json)与 [POD 核验](../downstream/pod_audit.json)。这些对照说明具体重建设置的能力边界，不能给水印添加任意允许误差。', '',
      '领域任务、结果严格保持场景、实际用途、baseline 复现要求分别登记于 [协议与文献核查](../../../docs/RP1_Reconstruction_Validation_Protocol_v5.0.md)。本批增加同宿主的嵌入稳定性证据，没有增加新年份、跨领域、移动传感器或攻击鲁棒性证据。实际用途的使用者、误差容限、区域重点和需求来源仍未确认，不把专家个人偏好或论文原模型误差当作普遍依据。', '',
      '## 核验与复算', '',
      '7 项适配/存储/统计测试通过。全部 90 份成品从稀疏差分回读并重新核算输入约束；首末各方法共 6 份重嵌入与检测完全一致；19 条件×3 配置×首末，共 114 份从保存系数回放指标，核对两种研究要求的符号判定。旧 v1—v4 的 3442 个文件哈希未变。详细见 [verification.json](../verification.json)。', '',
      '入口 [README](../README.md)列出运行命令；[requirements.csv](requirements.csv)提供每份成品、条件、用途、检测功能、失败原因与缺失证据的对应关系。稀疏差分只用于评测存储，需要 Original 物化完整成品；物化后检测器不读取 Original。向无 Original 的核验者交付时需先导出完整数据，不能把差分包直接称为可独立核验的交付文件。']
    interruptions=list((v.OUT/'runtime').glob('lstm_interruption_*.json'))
    if interruptions:
        lines += ['',f"执行记录：CUDA 推理曾有 {len(interruptions)} 次 SIGTERM 中断，工具未报告原因；已完成记录经哈希核对保留，按同一协议在 CUDA 续跑。并发调整、数值/绘图环境分离及中断记录保存在 runtime/，没有更换失败样本或修改评分要求。"]
    contrast=[]
    for pid in ['p016','p031','gahsw_b64']:
        for d in ds:
            if d['point']!=pid or not d['metrics']['RECON_NO_INCREASE']:continue
            reg=next((g for g in d['regions'] if g['task_RMSE_change_C']>0),None)
            if reg:
                contrast.append(dict(point=pid,repeat=d['repeat'],condition=d['condition'],primary_RMSE_change_C=d['metrics']['task_RMSE_change_C'],region=reg['region'],regional_RMSE_change_C=reg['task_RMSE_change_C'],regional_cells=reg['cells'],same_saved_output=True,selection='first matching row per method; retrospective illustration'))
                break
    v.dump(out/'regional_contrast_cases.json',contrast)
    contrast_lines=['## 同一输出的全局／区域对照案例', '', '| 配置/重复 | 模型条件 | 主评分 ΔRMSE (℃) | 区域 | 区域 ΔRMSE (℃) |', '|---|---|---:|---|---:|']
    for c in contrast:contrast_lines.append(f"| {c['point']}/r{c['repeat']:03d} | {c['condition']} | {c['primary_RMSE_change_C']:.6g} | {c['region']} | {c['regional_RMSE_change_C']:.6g} |")
    contrast_lines += ['', '这些是同一输出的评分范围对照；区域误差上升不是已经确认实际用途受损，范围和大小须与该用途的实际要求一起解释。全部取值见 [regional_contrast_cases.json](regional_contrast_cases.json)。', '']
    insert_at=lines.index('## Original 能力与证据限度');lines[insert_at:insert_at]=contrast_lines
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    v.dump(out/'summary.json',dict(embeddings=90,condition_rows=1710,requirements=3420,block_detection_rows=len(detect),independent_embeddings_per_condition=30,condition_summary=summary,null_summary=null,actual_use=dict(status='unconfirmed',owner=None,tolerance=None,source=None)))
    v.dump(v.OUT/'summary_manifest.json',dict(script_sha256=v.sha(__file__),protocol_sha256=v.sha(v.CFG),verification_sha256=v.sha(v.OUT/'verification.json'),output_sha256={str(p.relative_to(v.ROOT)):v.sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print('summary complete',len(requirements),'verdicts',len(weekly),'week rows',flush=True)

if __name__=='__main__':main()
