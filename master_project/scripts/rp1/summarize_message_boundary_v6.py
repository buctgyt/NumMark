#!/usr/bin/env python3
"""Explain every planned daily result; illustrative cases are retrospective."""
from collections import Counter
from pathlib import Path
import numpy as np
import run_message_boundary_v6 as v


def make_cases(metrics,verdicts):
    v.init_worker();s=v.STATE;out=v.OUT/'report/cases';out.mkdir()
    index=[];doy=v.base.science.calendar(s['dates'])[2]
    for p in s['cfg']['configurations']:
        rr=[r for r in metrics if r['point']==p['id']]
        for req in s['cfg']['requirements']:
            hit=next((r for r in verdicts if r['point']==p['id'] and r['purpose']==req['id'] and r['verdict']=='met'),None)
            if hit:index.append(dict(point=p['id'],repeat=hit['repeat'],case=req['id']+'_preserved',
                 evidence=f"../repetitions/{p['id']}/r{hit['repeat']:03d}/metrics.json"))
        for kind,field in [('MHW','MHW_changes'),('DHW4','DHW_ge4_changes'),('DHW8','DHW_ge8_changes')]:
            row=next((r for r in rr if r[field]>0),None)
            if row is None:continue
            folder=v.OUT/'repetitions'/p['id']/f"r{row['repeat']:03d}"
            with np.load(folder/'changed_decisions.npz') as z:t,c=int(z[kind+'_time'][0]),int(z[kind+'_cell'][0])
            saved,q=v.base.core.read_host(folder/'host.nc')
            original=s['x'][:,c].copy();candidate=original.copy();candidate[s['ev']]=saved[:,c]*q
            mu=s['climatology']['seasonal'][:,c:c+1];th=s['climatology']['threshold'][:,c:c+1]
            def calc(a):
                membership,category,events=v.base.science.mhw_events(s['dates'],a[:,None],mu,th)
                hs,dhw,level,level7=v.base.science.dhw_metrics(a[:,None],s['mmm'][c:c+1])
                return membership[:,0],hs[:,0],dhw[:,0],level[:,0],events
            om,oh,od,ol,oe=calc(original);cm,ch,cd,cl,ce=calc(candidate)
            changed=np.flatnonzero(candidate!=original)
            if kind=='MHW':
                decide=lambda m,d:bool(m[t]);relevant=changed
            else:
                threshold=4 if kind=='DHW4' else 8
                decide=lambda m,d:bool(d[t]>=threshold);relevant=changed[(changed>=t-83)&(changed<=t)]
            a,b=decide(om,od),decide(cm,cd);assert a!=b
            restores=[]
            for tt in relevant:
                z=candidate.copy();z[tt]=original[tt];zm,_,zd,_,_=calc(z)
                restores.append(dict(date=str(s['dates'][tt]),input_delta_C=float(candidate[tt]-original[tt]),
                     restored_target=decide(zm,zd),equals_Original=decide(zm,zd)==a,target_DHW_C_weeks=float(zd[t])))
            start=t-83;oeff=np.where(oh>=1,oh,0);ceff=np.where(ch>=1,ch,0)
            direct_o=float(oeff[start:t+1].sum()/7);direct_c=float(ceff[start:t+1].sum()/7)
            assert np.isclose(direct_o,od[t],rtol=0,atol=1e-10)
            assert np.isclose(direct_c,cd[t],rtol=0,atol=1e-10)
            contributions=[]
            for tt in changed[(changed>=start)&(changed<=t)]:
                contributions.append(dict(date=str(s['dates'][tt]),original_C=float(original[tt]),candidate_C=float(candidate[tt]),
                     original_hotspot_C=float(oh[tt]),candidate_hotspot_C=float(ch[tt]),
                     entry_changed=bool((oh[tt]>=1)!=(ch[tt]>=1)),
                     contribution_change_C_weeks=float((ceff[tt]-oeff[tt])/7)))
            assert abs(sum(x['contribution_change_C_weeks'] for x in contributions)-(cd[t]-od[t]))<1e-10
            name=f"{p['id']}_r{row['repeat']:03d}_{kind}"
            rec=dict(point=p['id'],repeat=row['repeat'],kind=kind,date=str(s['dates'][t]),cell=c,
                 lat=float(s['coords']['lat'][c]),lon=float(s['coords']['lon'][c]),region_id=int(s['coords']['region_id'][c]),
                 selection='first failing repeat, earliest changed decision; retrospective diagnostic case, not independent trial',
                 original_decision=a,candidate_decision=b,target_original_C=float(original[t]),target_candidate_C=float(candidate[t]),
                 target_input_changed=bool(candidate[t]!=original[t]),q90_C=float(th[doy[t],0]),MMM_C=float(s['mmm'][c]),
                 original_DHW_C_weeks=float(od[t]),candidate_DHW_C_weeks=float(cd[t]),
                 dhw_direct_84_day_sum_verified=True,window_contributions=contributions,single_date_restorations=restores,
                 original_cell_events=oe,candidate_cell_events=ce,changed_input_dates=[str(s['dates'][tt]) for tt in changed])
            v.dump(out/(name+'.json'),rec)
            np.savez_compressed(out/(name+'.npz'),dates=s['dates'],original_C=original,candidate_C=candidate,
                 q90_C=th[doy,0],original_MHW=om,candidate_MHW=cm,original_DHW=od,candidate_DHW=cd,
                 original_HotSpot=oh,candidate_HotSpot=ch,original_level=ol,candidate_level=cl)
            index.append(dict(point=p['id'],repeat=row['repeat'],case=kind+'_changed',evidence='cases/'+name+'.json'))
    v.write_csv(v.OUT/'report/case_index.csv',index)
    return index


def main():
    v.check_sources();assert v.read(v.OUT/'verification.json')['status']=='PASS'
    out=v.OUT/'report';out.mkdir(exist_ok=False);cfg=v.read(v.CFG)
    metrics=[];verdicts=[];detection=[]
    for p in cfg['configurations']:
        for i in range(30):
            folder=v.OUT/'repetitions'/p['id']/f'r{i:03d}'
            r=v.read(folder/'metrics.json');assert (r['point'],r['repeat'])==(p['id'],i)
            metrics.append(r);verdicts+=v.read(folder/'verdicts.json');detection+=v.read(folder/'detection.json')
    assert (len(metrics),len(verdicts),len(detection))==(60,480,300)
    for i in range(30):
        mm=[v.read(v.OUT/'repetitions'/p['id']/f'r{i:03d}/metadata.json') for p in cfg['configurations']]
        assert mm[0]['payload_hex']==mm[1]['payload_hex']
    purposes=[];summary=[];dist=[]
    fields=['input_RMS_C','max_abs_C','changed_values','MHW_changes','MHW_context_changes','disappeared','new',
            'original_split','candidate_merged','one_to_one_boundary_changed','start_shift_days_max_abs','end_shift_days_max_abs',
            'duration_shift_days_max_abs','peak_change_C_max_abs','mean_change_C_max_abs','cumulative_change_C_days_max_abs',
            'DHW_changes','DHW7_changes','DHW_ge4_changes','DHW_ge4_additions','DHW_ge4_losses',
            'DHW_ge8_changes','DHW_ge8_additions','DHW_ge8_losses','DHW_max_abs_C_weeks','DHW_MAE_C_weeks']
    for p in cfg['configurations']:
        pid=p['id'];rr=[r for r in metrics if r['point']==pid]
        summary.append(dict(point=pid,information_bits=64,coded_bits=rr[0]['coded_bits'],repeats=30,
             detected=sum(r['detected'] for r in rr),input_met=sum(r['input_constraints_met'] for r in rr),
             null_false_families=sum(r['null_family_accepts'] for r in rr),gate_met=sum(r['observed_input_detection_gate'] for r in rr),
             side_bytes_min=min(r['side_bytes'] for r in rr),side_bytes_max=max(r['side_bytes'] for r in rr),detector_reads_Original=False))
        for req in cfg['requirements']:
            vv=[r for r in verdicts if r['point']==pid and r['purpose']==req['id']]
            fail=sum(r['verdict']!='met' for r in vv)
            purposes.append(dict(point=pid,purpose=req['id'],label=req['label'],joint_met=30-fail,
                 science_only_met=sum(r['science_only']=='met' for r in vv),**v.base.bounds(fail,30)))
        for field in fields:
            xx=np.array([r[field] for r in rr if r[field] is not None],float)
            dist.append(dict(point=pid,metric=field,n_embeddings=30,measured=len(xx),missing=30-len(xx),
                 **dict(zip(['min','q05','q25','median','q75','q95','max'],map(float,np.quantile(xx,[0,.05,.25,.5,.75,.95,1]))))))
    for name,rs in [('metrics',metrics),('verdicts',verdicts),('detection',detection),('purpose_summary',purposes),
                    ('configuration_summary',summary),('distributions',dist)]:v.write_csv(out/(name+'.csv'),rs)
    false=sum(any(r['null_family_accepts'] for r in metrics if r['repeat']==i) for i in range(30))
    null=dict(**v.base.bounds(false,30),scope=cfg['null_family'])
    v.dump(out/'null_summary.json',null)
    case_index=make_cases(metrics,verdicts)
    lines=['# RP1 日尺度消息水印用途边界验证 v6','', '## Material Passport','',
      '- 范围：HGW128 profile A 与 QIM0.006 的本地实现；2022 日宿主，只修改2022，2021及2023作为未修改前后文。',
      '- 证据：各30次新密钥／配对64位信息消息，共60次；参数和阈值固定，全部失败保留。',
      '- 身份：该宿主已用于 v4 且有旧周数据使用史，不称完全未接触测试集。不与既有重复合并。',
      '- 结论：指定科学结果保持要求的满足情况；实际业务未评价，不因业务容差缺失阻塞核心实验。','',
      '## 检测、输入及方法能力','',
      '| 配置 | 信息／编码位 | 正检通过 | 输入约束通过 | 观测负例误接受族 | 每成品算法辅助信息 |',
      '|---|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['point']} | 64／{r['coded_bits']} | {r['detected']}/30 | {r['input_met']}/30 | {r['null_false_families']}/30 | {r['side_bytes_min']}–{r['side_bytes_max']} bytes |")
    lines += ['',f"跨两方法的30个配对负例族中，误接受{false}族，单侧95%上界{null['failure_upper95']:.2%}。这是固定宿主和规定密钥／消息生成方式的条件结果，不能称普遍低误报认证。解码器不读取 Original 或期望消息；声称匹配由外部评分完成。两方法均需公共网格、日期和参数；HGW另需逐成品公开直方图参数，其30份逆变换均精确恢复。",'',
      '## 按要求给出的结果','', '| 研究用途要求 | HGW128 满足次数 | QIM0.006 满足次数 |','|---|---:|---:|']
    for req in cfg['requirements']:
        counts=[next(r['joint_met'] for r in purposes if r['point']==p['id'] and r['purpose']==req['id']) for p in cfg['configurations']]
        lines.append(f"| {req['label']} | {counts[0]}/30 | {counts[1]}/30 |")
    lines += ['', '表中已叠加输入和观测检测门槛；本批所有门槛满足，因此科学单项与联合计数相同。0/30 表示该项要求在30次中均未满足，不表示所有用途不可用；也不将微小连续误差自动解释为生态损害。',
      '', '## 改变有多大、在哪里失败','',
      '| 配置 | 输入 RMS (℃) | MHW 成员变化格点日 | 单次最大事件起始偏移范围 | DHW≥4 变化格点日 | DHW≥8 变化格点日 | 最大 DHW 差异 (℃·周) |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for p in cfg['configurations']:
        rr=[r for r in metrics if r['point']==p['id']]
        def rangeof(k):return f"{min(r[k] for r in rr):.6g}–{max(r[k] for r in rr):.6g}"
        lines.append(f"| {p['id']} | {rangeof('input_RMS_C')} | {rangeof('MHW_changes')} | {rangeof('start_shift_days_max_abs')} 天 | {rangeof('DHW_ge4_changes')} | {rangeof('DHW_ge8_changes')} | {rangeof('DHW_max_abs_C_weeks')} |")
    lines += ['', 'MHW 分母每次为365×932=340180格点日，DHW分母365×422=154030格点日；这些格点日不是独立重复。事件起始偏移只针对完整的一对一对应事件，新增、消失、分裂、合并另列，不能通过只分析成功匹配事件隐藏结构失败。',
      'MHW 的五日连续和短间隔合并规则，使单日阈值附近变化可能改变多个日期的事件归属。DHW 的有效 HotSpot≥1℃ 入累计规则，使输入小改变量可能改变累计资格；是否发生须查看具体成品的逐日贡献，不能由输入 RMS 推断。',
      '', '## 代表案例','', '| 配置 | 重复 | 案例 | 证据 |','|---|---:|---|---|']
    for r in case_index:lines.append(f"| {r['point']} | {r['repeat']} | {r['case']} | [记录]({r['evidence']}) |")
    lines += ['', '变化案例按首个失败重复及最早变化格点日选择，仅作回顾性解释。案例保存原始／水印时间序列、阈值、完整格点事件、84日直接求和、各改变输入的贡献及单日期撤销结果；诊断撤销不计作新水印样本。满足案例只表示表中指定要求。',
      '', '## 完整证据和复核','',
      '- [逐次指标](metrics.csv)、[用途判定与失败原因](verdicts.csv)、[检测记录](detection.csv)。',
      '- [完整变化分布](distributions.csv)、[用途计数及条件区间](purpose_summary.csv)、[图](../figures/README.md)。',
      '- [复算核验](../verification.json)：60份成品回读、全部输入约束及480项用途连接；首末各方法共4份重嵌入、检测、科学计算完全一致；旧7737个文件保持不变。',
      '', '每项用途的下／上界分别为单侧95%界，两者合在一起不是双侧95%区间；没有同时覆盖全部用途的保证。不把不同条件、日、格点或历史重复拼成更大的独立样本数。',
      '本批使用 OISST 研究适配的 MHW/DHW，无珊瑚礁掩膜或生态损害真值；阈值判断改变不等于已证实生态损害。业务标准缺失限制业务结论，不阻塞任务层面的影响和保持研究。',
      '', '协议见 [v6 研究协议](../../../docs/RP1_Message_Boundary_and_Sensitivity_Protocol_v6.0.md)，运行命令见 [入口](../README.md)。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    v.dump(out/'summary.json',dict(embeddings=60,verdicts=480,checks=300,configuration_summary=summary,purposes=purposes,
         verdict_counts=dict(Counter(r['verdict'] for r in verdicts)),null_summary=null,case_count=len(case_index)))
    review=dict(Simpson='Separate configurations/conditions; no pooled success rate or unique winner.',
         ecological='No reef or ecological-harm inference from threshold changes.',
         Berkson_selection='Historically selected configurations; same 2022 host previously examined.',
         collider='All planned outcomes retained, without filtering on detection or science success.',
         base_rate='Conditional null family, no ownership posterior or operational prevalence claim.',
         regression_to_mean='No improvement claim relative to selected old cases.',
         survivorship='All 60 trials included; no replacement or sampling until success.',
         look_elsewhere='All eight requirements and full distributions; intervals explicitly pointwise.',
         forking_paths='Daily protocol and keys frozen before scoring; reconstruction sensitivity explicitly retrospective.',
         correlation_causation='Diagnostic perturbation undo addresses fixed pipeline only, not ecological consequences.',
         reverse_causality='Climate/reference fixed before new watermark inputs, no feedback tuning.')
    v.dump(out/'statistical_review.json',dict(coverage='11/11',assessments=review))
    v.dump(v.OUT/'summary_manifest.json',dict(source_sha256=v.sha(__file__),outputs={str(p.relative_to(v.ROOT)):v.sha(p) for p in out.rglob('*') if p.is_file()}))
    print('Daily report complete',len(case_index),'cases, 480 verdicts, 300 checks',flush=True)


if __name__=='__main__':main()
