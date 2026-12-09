#!/usr/bin/env python3
"""Build source-bound manuscript tables. No experiment or source result is changed."""
import csv, hashlib, json, re
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_manuscript'
V18=ROOT/'reports/rp1_paper_evidence_v18'
V19=ROOT/'results/rp1_temporal_pod_diagnostics_v19'
SOURCES={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    p=Path(p); SOURCES[str(p.relative_to(ROOT))]=sha(p)
    return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def writecsv(name, rr):
    fields=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def md(h,rr):
    return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+
        ['| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in r)+' |' for r in rr])
def fmt(v):
    return format(float(v),'.4g') if v not in ('',None) else '未评价'
def interval(r, field, low, high):
    return f"{fmt(r[field])} [{fmt(r[low])}, {fmt(r[high])}]"
def yes(r,k):return str(r[k]).lower()=='true'
def put(name,text):(OUT/name).write_text(text,encoding='utf-8')
def main():
    OUT.mkdir(exist_ok=True)
    scopes=rows(V18/'tables/T1_method_scope.csv')
    obs=rows(V18/'tables/T2_all23_observed.csv')
    repeats=rows(V18/'tables/T2b_repeats.csv')
    rec=rows(V18/'tables/T3_reconstruction.csv')
    gen=rows(V18/'tables/T4_generation.csv')
    lit=rows(V18/'tables/S5_literature33.csv')
    bib=rows(ROOT/'results/rp1_baseline_literature_v8/literature_matrix.csv')
    adapt=rows(ROOT/'results/rp1_adaptation_audit_v10/adaptation_matrix.csv')
    trials=rows(ROOT/'results/rp1_boundary_validation_v14/all_trials.csv')
    diag=rows(V19/'generation/diagnostic_summary.csv')
    ps=rows(V19/'pod/scores.csv')
    sensitivity=rows(V19/'pod/support_sensitivity.csv')
    assert len(scopes)==len(obs)==23 and len(lit)==len(bib)==len(adapt)==33
    assert len(ps)==1815 and len(diag)==756
    selected=[r for r in trials if (r['batch']=='v13' and r['dataset'] in ('daily_2024','daily_2025','weekly_2022')) or (r['batch']=='v14' and r['dataset']=='weekly_2019')]
    index={(r['dataset'],r['point'],r['repeat']):r for r in selected}
    assert len(index)==len(selected)==259
    reconciled=[]; changes=[]
    for r in ps:
        t=index[(r['dataset'],r['point'],r['repeat'])]
        assert r['method']==t['method'] and r['detected']==t['detected']
        z=dict(r,legacy_source_observed_gate=r['observed_gate'],
               observed_gate=t['observed_gate'],constraint_status=t['constraint_status'],
               gate_source='results/rp1_boundary_validation_v14/all_trials.csv',
               gate_join='dataset+point+repeat;full method verified')
        reconciled.append(z)
        if r['observed_gate']!=t['observed_gate']:
            changes.append({k:z[k] for k in ['dataset','point','method','repeat','model','support','legacy_source_observed_gate','observed_gate','constraint_status','gate_source']})
    writecsv('POD_scores_with_current_status.csv',reconciled)
    writecsv('status_reconciliation.csv',changes)
    scope_index={r['implementation']:r for r in scopes}
    # Complete method/function/conditions and aggregate scores, never selecting best output.
    merged=[]
    for r in obs:
        s=scope_index[r['implementation']]
        z=dict(s,**{k:v for k,v in r.items() if k not in s})
        for product in ['daily','weekly']:
            tt=[t for t in selected if t['batch']=='v13' and t['method']==r['implementation'] and t['dataset'].startswith(product)]
            for metric in ['input_RMS_C','input_max_C','modified_fraction','changed_RMS_C']:
                values=[float(t[metric]) for t in tt if t[metric]!='']
                z[product+'_'+metric+'_min']=min(values)
                z[product+'_'+metric+'_max']=max(values)
        pp=[x for x in reconciled if x['method']==r['implementation'] and x['dataset']=='weekly_2022' and x['support']=='full_ocean']
        assert len(pp)==3*int(r['n_weekly2022'])
        z['POD_full_ocean_model_rows']=len(pp)
        for metric in ['output_RMS_C','task_RMSE_change_C']:
            z['POD_full_ocean_'+metric+'_min']=min(float(x[metric]) for x in pp)
            z['POD_full_ocean_'+metric+'_max']=max(float(x[metric]) for x in pp)
        ll=[x for x in rec if x['method']==r['implementation'] and x['dataset']=='weekly_2022' and x['condition']=='lstm_seed0']
        assert sum(int(x['n']) for x in ll)==int(r['n_weekly2022'])
        for metric in ['output_RMS_C','task_RMSE_change_C']:
            z['LSTM_'+metric+'_min']=min(float(x[metric+'_min']) for x in ll)
            z['LSTM_'+metric+'_max']=max(float(x[metric+'_max']) for x in ll)
        z['reconstruction_requirement']='not_assigned'
        z['aggregation']='ranges over all registered 2022 settings,repeats,and POD masks;not matched realized distortion or a rank'
        merged.append(z)
    writecsv('main_observed23.csv',merged)
    # All 36 generation groups: one-to-one keys; retain both old composite and v19 component estimands.
    keys=['method','site','setting','variant']
    gindex={tuple(r[k] for k in keys):r for r in gen if r['task']=='MHW_distribution_days'}
    dindex={(tuple(r[k] for k in keys),r['metric']):r for r in diag}
    assert len(gindex)==36 and len(dindex)==756
    gm=[]
    for key,g in gindex.items():
        z=dict(g)
        for metric in ['daily_change_RMS_C','residual_lag1_corr','MHW_days','complete_event_duration_days']:
            d=dindex[(key,metric)]
            assert d['n_tables']==g['n_tables'] and d['observed_detection_gate']==g['observed_gate']
            for col in ['U_mean','M_mean','C_mean','U_valid_tables','M_valid_tables','C_valid_tables','UM_W1_mean','UC_W1_mean','MC_W1_mean','signed_M_minus_U_mean','signed_M_minus_U_low','signed_M_minus_U_high','extra_W1_MC_minus_UC_mean','extra_W1_MC_minus_UC_low','extra_W1_MC_minus_UC_high','historical_min','historical_max','real2025']:
                z[metric+'__'+col]=d[col]
        z['science_source']='T4_generation.csv composite MHW + diagnostic_summary.csv components'
        gm.append(z)
    writecsv('main_generation36.csv',gm)
    writecsv('generation_tasks72.csv',gen)
    writecsv('generation_diagnostics756.csv',diag)
    writecsv('observed_repeat8.csv',repeats)
    writecsv('reconstruction_groups124.csv',rec)
    bi={r['id']:r for r in bib};ai={r['id']:r for r in adapt}
    literature=[]
    for r in lit:
        b=bi[r['id']];a=ai[r['id']]
        literature.append(dict(r,title=b['title'],year=b['year'],primary_source=b['primary_source'],
            source_read_scope=b['read_scope'],original_mechanism=b['mechanism'],
            original_function=b['function'],historical_adaptation_mapping=a['oisst_mapping_and_allowed_changes'],
            historical_unproven_claims=a['lost_or_unproven_claims'],
            adaptation_note='v10 feasibility disclosure is historical; current status and actual conditions override plans'))
    writecsv('literature33_with_sources.csv',literature)
    other=[r for r in literature if r['current_status'] in ('mechanism_evidence_pending','discrimination_boundary_validated')]
    writecsv('main_other6.csv',other)
    for source,target in [
        (V18/'tables/S1_daily_by_year.csv','daily_by_year46.csv'),
        (V18/'tables/S2_reconstruction_tolerance.csv','reconstruction_tolerance96.csv'),
        (V18/'tables/S3_all_conditions.csv','comparison_conditions173.csv'),
        (V18/'tables/S4_generational_sample_size.csv','generation_size180.csv'),
        (V19/'pod/configuration_summary.csv','POD_configuration465.csv'),
        (V19/'pod/support_sensitivity.csv','POD_support_comparison18.csv'),
        (V19/'generation/event_completeness.csv','generation_event_completeness.csv'),
        (V19/'generation/real_annual_context.csv','real_context40.csv')]:
        rr=rows(source)
        # Legacy POD summary gates are retained as legacy only. Current row-level status is separate.
        if target=='POD_configuration465.csv':
            for r in rr:
                r['legacy_observed_gate_count']=r.pop('observed_gate')
                rr2=[p for p in reconciled if all(p[k]==r[k] for k in ['dataset','method','point','model','support'])]
                assert len(rr2)==int(r['n_products'])
                r['observed_gate_count']=sum(yes(x,'observed_gate') for x in rr2)
        writecsv(target,rr)
    groupmap={
        '存在性／无需Original':'P','存在性／需要Original':'PO',
        '消息／公开参数＋密钥':'K','消息／成品专属辅助资料':'S'}
    def access(r):
        if r['method']=='TabularMark':return 'P+O'
        if r['information_bits']=='0':return 'P'
        if r['method']=='Medical':return 'M+E+L'
        if r['method']=='Ontology':return 'M+L+S'
        if r['method']=='Physics':return 'F+N'
        if r['method']=='Energy':return 'M+N'
        if r['method']=='ST-Mark':return 'M+R'
        if r['method'] in ['DatasetDWT','QIM','RCV','Sion']:return 'M+K'
        return 'M+S'
    A=md(['方法（本地适配）','功能/位数/访问','日检出/6','日G/6','MHW联合/6','DHW联合/6','周G/n','周依据不足/n','POD全场输出RMS范围（℃）'],
        [[r['method'],access(r)+' / '+r['information_bits'],r['daily_detected'],r['daily_gate'],r['MHW_joint'],r['DHW48_joint'],
          r['weekly2022_gate']+'/'+r['n_weekly2022'],r['weekly2022_input_insufficient']+'/'+r['n_weekly2022'],
          fmt(r['POD_full_ocean_output_RMS_C_min'])+'–'+fmt(r['POD_full_ocean_output_RMS_C_max'])] for r in merged])
    A_note='''P：存在性；M：消息提取；F：单一受支持的固定消息。K：密钥及公共参数；S：成品专属辅助信息；O：需未修改原数据；E：含等价于原数据的信息；L：使用任务标签/用途信息；N：依赖训练模型；R：公开几何参考。P 的 0 位不表示无检测功能，Physics 的 100 位不是 100 位自由载荷。所有简称均指本地登记实现，完整 ID、配置、成本与实际扰动在同名 CSV。G 为检出、登记负例拒绝、输入约束同时满足；MHW/DHW 列还须分别满足指定科学保持要求。周 G 不等于重建用途通过，依据不足与明确失败分开。日6份为两年各3份；周3或6份取决于冻结配置数。POD范围包括2022全部配置/重复/三掩码，在相同44,219海洋格点和面积权重计算，包含观测点，表示全场输出敏感性；不表示隐藏点精度，不取最佳值，不作方法总排名。'''
    costs=md(['方法','日辅助字节范围','周辅助字节范围','模型字节','嵌入拟合字节','Original原生字节','日RMS实际范围（℃）','日修改比例范围'],
        [[r['method'],fmt(r['daily_side_bytes_min'])+'–'+fmt(r['daily_side_bytes_max']),fmt(r['weekly_side_bytes_min'])+'–'+fmt(r['weekly_side_bytes_max']),
          r['shared_model_bytes'],r['embedding_fit_bytes'],r['Original_native_bytes'],
          fmt(r['daily_input_RMS_C_min'])+'–'+fmt(r['daily_input_RMS_C_max']),
          fmt(r['daily_modified_fraction_min'])+'–'+fmt(r['daily_modified_fraction_max'])] for r in merged])
    B=md(['方法/配置/地点/登记','检出/n','负例接受/n','G/n','综合MHW额外距离 [95%区间]（天）','年度MHW天数U/M/C','完整事件时长U/M/C（天）','日变化RMS U/M/C（℃）'],
        [[r['method']+'/'+r['setting']+'/'+r['site']+'/'+r['variant'],r['detected']+'/'+r['n_tables'],r['negative_accepted']+'/'+r['n_tables'],r['observed_gate']+'/'+r['n_tables'],
          interval(r,'excess_mean','excess_CI95_low','excess_CI95_high'),
          '/'.join(fmt(r['MHW_days__'+x+'_mean']) for x in ['U','M','C']),
          '/'.join(fmt(r['complete_event_duration_days__'+x+'_mean']) for x in ['U','M','C']),
          '/'.join(fmt(r['daily_change_RMS_C__'+x+'_mean']) for x in ['U','M','C'])] for r in gm])
    representatives=[r for r in gm if r['site']=='2' and (r['method'],r['setting']) in [('MUSE','m4'),('TableMark','gap1'),('TabWak','clone2'),('TimeWak','h8')]]
    assert len(representatives)==5
    B_short=md(['配置（地点2）','检出；负例接受；G / n','综合MHW额外距离 [95%区间]（天）','年度MHW天数U/M/C','完整事件时长U/M/C（天）'],
        [[r['method']+' '+r['setting']+(' '+r['variant'] if r['method']=='TableMark' else ''),
          f"{r['detected']}；{r['negative_accepted']}；{r['observed_gate']} / {r['n_tables']}",
          interval(r,'excess_mean','excess_CI95_low','excess_CI95_high'),
          '/'.join(fmt(r['MHW_days__'+x+'_mean']) for x in ['U','M','C']),
          '/'.join(fmt(r['complete_event_duration_days__'+x+'_mean']) for x in ['U','M','C'])] for r in representatives])
    dhw_groups=[]
    for r in gm:
        key=tuple(r[k] for k in keys)
        tasks={x['task']:x for x in gen if tuple(x[k] for k in keys)==key}
        if 'DHW_states_days' not in tasks: continue
        a=tasks['DHW_states_days'];b=tasks['DHW_peak_C_weeks']
        dhw_groups.append([r['method']+'/'+r['setting']+'/'+r['site']+'/'+r['variant'],
            r['observed_gate']+'/'+r['n_tables'],
            interval(a,'excess_mean','excess_CI95_low','excess_CI95_high'),
            interval(b,'excess_mean','excess_CI95_low','excess_CI95_high'),
            r['DHW_state_1day_joint_met']+'/'+r['n_tables'],
            r['DHW_peak_0p1Cweek_joint_met']+'/'+r['n_tables']])
    B2=md(['配置/地点/登记','检测G/n','DHW状态额外距离 [95%]（天）','DHW峰值额外距离 [95%]（℃·周）','旧状态1天情景联合/n','旧峰值0.1℃·周情景联合/n'],dhw_groups)
    B+='\n\n### B2 热带地点的DHW用途\n\n'+B2+'\n\n旧情景计数基于U/M配对并结合检测；是明确标记的假设要求，不是业务标准，也不由额外距离替换。\n'
    C=md(['条目','当前身份','可以支持的结论 / 缺口'],
        [[r['name'],'独立零水印分组' if r['current_status']=='discrimination_boundary_validated' else '核心机制待查',
          '原数据不修改；仍有区分能力边界，不计观测嵌入通过' if r['current_status']=='discrimination_boundary_validated' else r['execution']] for r in other])
    R=md(['配置/预算','年份','G/n','MHW联合 [CP95%]','DHW4/8联合 [CP95%]'],
        [[r['display_method']+'/'+('B2' if r['display_method']=='HGW' else 'B1'),r['dataset'].split('_')[-1],r['gate']+'/'+r['n'],
          r['MHW_joint']+'/'+r['n']+' ['+fmt(r['MHW_success_CP95_lower'])+', '+fmt(r['MHW_success_CP95_upper'])+']',
          r['DHW48_joint']+'/'+r['n']+' ['+fmt(r['DHW48_success_CP95_lower'])+', '+fmt(r['DHW48_success_CP95_upper'])+']'] for r in repeats])
    sens=[r for r in sensitivity if r['support'].startswith('pair')]
    assert len(sens)==6
    P=md(['年份','A / B观测掩码','共同隐藏格点','输出RMS方向反转/成品数'],
       [[r['dataset'].split('_')[-1],r['model_A']+' / '+r['model_B'],r['cells'],r['output_RMS_C_sign_reversals_vs_own']+'/'+r['n_products']] for r in sens])
    Trows=rows(V19/'paper/T6_temporal_site2.csv')
    T=md(['配置（地点2）','日变化RMS U/M/C（℃）','残差lag1 U/M/C'],
        [[r['method']+' '+r['setting'],' / '.join(fmt(r[x+'_daily_RMS_C']) for x in ['U','M','C']),' / '.join(fmt(r[x+'_residual_lag1']) for x in ['U','M','C'])] for r in Trows])
    snippets={'TABLE_A':A+'\n\n'+A_note,'TABLE_B':B_short,'TABLE_C':C,'TABLE_REPEATS':R,'TABLE_POD':P,'TABLE_TEMPORAL':T}
    put('table_fragments.json',json.dumps(snippets,ensure_ascii=False,indent=2)+'\n')
    put('unified_main_table.md','# RP1 统一主表\n\n同一入口整合观测、生成与未完成条目，保留分组分母；原始证据冻结至 v19。没有新增独立实验。\n\n## A 23种观测方法：检测、用途保持与固定重建\n\n'+A+'\n\n'+A_note+'\n\n## A2 功能成本与实际扰动\n\n'+costs+'\n\n辅助字节不包含另列的模型、拟合与Original；不同信息访问条件不可视为相同成本。数值范围跨登记配置，不是置信区间。完整精度见[23方法CSV](main_observed23.csv)。\n\n## B 全部36个生成科学分组\n\n'+B+'\n\nU为未标记，M为同次标记，C为独立未标记。综合MHW距离与年度天数W1是不同估计量。TimeWak各地点共用同一联合表检测；TableMark restricted15是original16子集，不能增加独立样本数。完整事件时长以存在完整事件为条件；区间逐项、非等价检验。含位数、登记身份、检测资产、模型成本及分量区间的[36组CSV](main_generation36.csv)，DHW及全部任务见[72用途行](generation_tasks72.csv)，时间/事件全部指标见[756行诊断](generation_diagnostics756.csv)。\n\n## C 零水印与未完成条目\n\n'+C+'\n\n[全部33项原文来源和适配披露](literature33_with_sources.csv)。历史适配建议不覆盖当前实际实现状态。\n\n## D 独立嵌入重复的条件稳定性\n\n'+R+'\n\n每行固定年度输入30次新密钥/消息；不与初始6次合并，不是30个独立年份。AK为存在性，其余为64位消息。\n\n## E POD共同评分位置\n\n'+P+'\n\n计数为异质配置覆盖，非优越性概率。全部[逐成品评分与现行状态](POD_scores_with_current_status.csv)、[465组配置摘要](POD_configuration465.csv)保留。旧POD文件状态字段与后续输入依据审查的差异见[状态衔接](status_reconciliation.csv)；只联结现行状态，未改变评分。\n')
    # Machine-readable claim trace. Each claim points to explicit selectors rather than version prose.
    claims=[
     ('C1','方法/表1','条件化评价：功能、位数、访问、预算与科学要求分别登记','main_observed23.csv','all23','框架，不是六项独立创新'),
     ('C2a','结果1','初始广度与独立重复不能互换','observed_repeat8.csv','all8; annual input fixed,n=30','不外推跨年概率'),
     ('C2b','结果1','全23种覆盖；周输入依据不足12份','main_observed23.csv','all23,sum weekly2022_input_insufficient','不把不足判为实测科学失败'),
     ('C3a','结果2','MHW阈值恢复使239处成员变化降至0','../rp1_paper_evidence_v18/cases/all96_controls.csv','HGW,daily_2024,r000;restore threshold crossings','事后机制案例'),
     ('C3b','结果2','DHW入口与84日累积；局部恢复仍留其他位置变化','../rp1_paper_evidence_v18/cases/key_dates.csv','cell650;2024-01-08,02-05,02-25','不把全部差异归因单日'),
     ('C3c','结果2','成员和DHW保持不等于类别保持','../rp1_paper_evidence_v18/cases/preserved_case.csv','NSHGW daily_2024 r000','不代表全部用途'),
     ('C4a','结果3','共同评分位置改变部分输出响应比较方向','POD_support_comparison18.csv','pair_01/02/12_hidden,2019/2022','覆盖计数非概率'),
     ('C4b','结果3','输出差异与任务误差不同；误差方向分解','POD_scores_with_current_status.csv','all1815','同支持/权重；参照为原网格'),
     ('C5a','结果4','生成背景质量与水印额外变化分别解释','main_generation36.csv','all36; representative site2 fixed','不作跨训练稳定性推断'),
     ('C5b','结果4','TimeWak h8地点2年度天数增加与事件时长变化','generation_diagnostics756.csv','TimeWak,h8,site2,standard,MHW_days/complete_event_duration_days','配对表逐项区间'),
     ('C5c','结果4','TableMark原16身份负例问题不能被小科学距离抵消','main_generation36.csv','TableMark,gap1,site2,original16/restricted15','受限登记子集，不是修复原16身份'),
     ('C6','方法/讨论','23观测+4生成+1零水印+5待查','literature33_with_sources.csv','all33','非33项完美复现或系统综述')]
    writecsv('claim_trace.csv',[dict(claim_id=a,section=b,claim=c,evidence=d,row_selector=e,limitation=f) for a,b,c,d,e,f in claims])
    # Include sources underlying quoted numerical cases and verifications.
    for p in [V18/'cases/key_dates.csv',V18/'cases/all96_controls.csv',V18/'cases/preserved_case.csv',V18/'cases/full_context_timelines.csv',V18/'verification.json',V19/'verification_G1.json',V19/'verification_G2.json',V19/'delivery_check.json',ROOT/'configs/rp1/grouped_budget_v13/protocol.json',ROOT/'configs/rp1/temporal_pod_diagnostics_v19/protocol.json']:
        SOURCES[str(p.relative_to(ROOT))]=sha(p)
    for p in [V18/'source_manifest.json',V19/'source_manifest.json']+list((V18/'figures').glob('*.png'))+list((V19/'figures').glob('*.png')):
        SOURCES[str(p.relative_to(ROOT))]=sha(p)
    put('source_manifest.json',json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
    report={
      'status':'PASS','observed_methods':23,'daily_initial_products':sum(int(r['n_daily']) for r in obs),
      'weekly2022_products':sum(int(r['n_weekly2022']) for r in obs),'weekly_input_insufficient':sum(int(r['weekly2022_input_insufficient']) for r in obs),
      'repeat_groups':len(repeats),'repeat_trials':sum(int(r['n']) for r in repeats),'reconstruction_groups':len(rec),
      'reconstruction_model_rows':sum(int(r['n']) for r in rec),'POD_products':len({(r['dataset'],r['point'],r['repeat']) for r in ps}),
      'POD_scores':len(ps),'POD_status_rows_reconciled':len(changes),'POD_unique_products_status_reconciled':len({(r['dataset'],r['point'],r['repeat']) for r in changes}),
      'generation_groups':len(gm),'generation_task_rows':len(gen),'generation_diagnostics':len(diag),
      'literature_entries':len(lit),'other_entries':len(other),'source_files':len(SOURCES),
      'new_independent_experiments':0,'scope':'table joins,count and source validation;not a new scientific replication'}
    assert report['daily_initial_products']==138 and report['weekly2022_products']==81
    assert report['weekly_input_insufficient']==12 and report['reconstruction_model_rows']==484
    assert report['POD_products']==121
    put('table_validation.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    draft=ROOT/'docs/RP1_Paper_Methods_Results_Discussion_Draft.md'
    if draft.exists():
        s=draft.read_text()
        for key,value in snippets.items():
            start='<!-- '+key+' START -->';end='<!-- '+key+' END -->'
            assert s.count(start)==s.count(end)==1,key
            s=s[:s.index(start)+len(start)]+'\n\n'+value+'\n\n'+s[s.index(end):]
        draft.write_text(s)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
