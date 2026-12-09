"""Synthesize existing RP1 evidence without new observational experiments or pass rules."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import generation_controls_v17 as c
g,s=c.g,c.s
OUT=c.OUT/'benchmark'
B=g.ROOT/'results/rp1_boundary_validation_v14'
V13=g.ROOT/'results/rp1_grouped_budget_v13'
NAMES=dict(ak='AK',b2='B2Mark',dwt='DatasetDWT',energy='Energy',farfoura='Farfoura',
 gahsw='GAHSW',hgw='HGW',medical='Medical',nshgw='NSHGW',ontology='Ontology',physics='Physics',
 pkf='PKF',qim='QIM',rcv='RCV',scpw='SCPW',sdhsw='SDHSW',shehab='Shehab',sion='Sion',
 st='ST-Mark',tabdrw='TAB-DRW',tabular='TabularMark',watermill='WATERMILL',wgtd='WGTD')
SOURCES={}
def read(path):
    SOURCES[str(path.relative_to(g.ROOT))]=g.sha(path)
    return g.core.rows(path)
def stage(r):
    return 'supplementary_validation' if r['batch']=='v14' else ('development' if r['dataset'].endswith('2020') else 'frozen_selection_test')
def grouped(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return sorted(out.items())
def variants(rows,key):
    return json.dumps(sorted({r.get(key,'') for r in rows if r.get(key,'')!=''}),ensure_ascii=False)
def numbers(rows,key):
    vals=[float(r[key]) for r in rows if r.get(key,'')!='']
    return {key+'_min':min(vals) if vals else None,key+'_max':max(vals) if vals else None,key+'_missing':len(rows)-len(vals)}
def main():
    c.check();OUT.mkdir(exist_ok=True)
    trials=read(B/'all_trials.csv');uses=read(B/'purpose_comparison.csv');recon=read(B/'reconstruction_all.csv')
    main23=read(B/'main23_boundaries.csv');repeat=read(B/'repeat_summary.csv');literature=read(B/'literature_progress.csv')
    budget=read(V13/'budget_comparison.csv');configs=read(V13/'configuration_comparison.csv')
    tolerance=read(B/'new_reconstruction_tolerance.csv')
    lookup={r['artifact_path']:r for r in trials}
    assert len(trials)==len(lookup)==763 and len(uses)==3052 and len(recon)==1012
    assert len({NAMES[r['point'].split('_')[0]] for r in trials})==23
    configmap={(r['dataset'],r['point']):r for r in configs}
    repeatmap={(r['dataset'],r['point']):r for r in repeat}
    for r in trials:
        r['stage']=stage(r);r['display_method']=NAMES[r['point'].split('_')[0]]
    index=[]
    for i,r in enumerate(uses):
        t=lookup[r['artifact_path']]
        assert (t['dataset'],t['point'],t['method'],t['repeat'],t['batch'])==tuple(r[k] for k in ['dataset','point','method','repeat','batch'])
        row=dict(r,source_csv='results/rp1_boundary_validation_v14/purpose_comparison.csv',source_data_row=i+1,
          stage=stage(r),display_method=t['display_method'])
        # Retain the original blank joint outcome for all continuous reconstruction rows.
        if r['task'].startswith(('lstm','pod')):
            assert r['joint_requirement_met']==''
            row['interpretation']='continuous_result;no_default_pass_threshold'
        else:
            row['interpretation']='meets_registered_requirement' if r['joint_requirement_met']=='True' else 'fails_registered_requirement'
        index.append(row)
    g.write_csv(OUT/'use_evidence_index.csv',index)
    use_summary=[]
    keys=['batch','stage','dataset','point','method','display_method','task','comparison_group']
    for key,rr in grouped(index,keys):
        row=dict(zip(keys,key));row.update(n=len(rr),detected=sum(x['detected']=='True' for x in rr),
            gate=sum(x['observed_gate']=='True' for x in rr),
            registered_joint_met=sum(x['joint_requirement_met']=='True' for x in rr),
            registered_joint_not_met=sum(x['joint_requirement_met']=='False' for x in rr),
            joint_requirement_not_assigned=sum(x['joint_requirement_met']=='' for x in rr),
            constraint_met=sum(x['constraint_status']=='met' for x in rr),
            constraint_not_met=sum(x['constraint_status']=='not_met' for x in rr),
            constraint_insufficient=sum(x['constraint_status']=='insufficient' for x in rr),
            detection_failures=sum(x['detected']=='False' for x in rr),
            observed_negative_acceptances=sum(int(lookup[x['artifact_path']]['null_accepted'])>0 for x in rr),
            scientific_changes=sum(float(x['changes'])>0 for x in rr if x['changes']!=''),
            requirement=variants(rr,'requirement'),information_bits=variants(rr,'information_bits'),
            operational_status='not_evaluated',source='use_evidence_index.csv')
        for cost in ['side_bytes','shared_model_bytes','embedding_fit_bytes','Original_native_bytes','Original_decoded_bytes']:
            row.update(numbers(rr,cost))
        for info in ['label_access_stage','negative_control_kind','secret_ownership_key','independent_message_choices']:
            row[info]=variants(rr,info);row[info+'_missing']=sum(x.get(info,'')=='' for x in rr)
        use_summary.append(row)
    g.write_csv(OUT/'grouped_use_summary.csv',use_summary)
    conditions=[]
    ck=['batch','stage','dataset','point','method','display_method']
    for key,rr in grouped(trials,ck):
        head=dict(zip(ck,key));origin=(configmap if key[0]=='v13' else repeatmap)[(key[2],key[3])]
        row=dict(head,n=len(rr),comparison_group=origin['comparison_group'],information_bits=origin['information_bits'],
            coded_bits=origin['coded_bits'],message_mode=origin['message_mode'],
            Original_required=origin['Original_required'],Original_equivalent_side=origin['Original_equivalent_side'],
            label_informed=origin['label_informed'],B1_met=origin['B1_met'],B2_met=origin['B2_met'],B3_met=origin['B3_met'],
            source='v13/configuration_comparison.csv' if key[0]=='v13' else 'v14/repeat_summary.csv')
        for cost in ['side_bytes','shared_model_bytes','embedding_fit_bytes','Original_native_bytes','Original_decoded_bytes']:
            row.update(numbers(rr,cost))
        for k in ['label_access_stage','negative_control_kind','secret_ownership_key','independent_message_choices']:
            row[k]=variants(rr,k);row[k+'_missing']=sum(x.get(k,'')=='' for x in rr)
        conditions.append(row)
    g.write_csv(OUT/'comparison_conditions.csv',conditions)
    recsummary=[]
    for r in recon:r['stage']=stage(r);r['display_method']=NAMES[r['point'].split('_')[0]]
    rk=ck+['condition']
    for key,rr in grouped(recon,rk):
        row=dict(zip(rk,key));row.update(n=len(rr),detected=sum(r['detected']=='True' for r in rr),
            gate=sum(r['observed_gate']=='True' for r in rr),scored_cells=variants(rr,'scored_cells'),
            default_joint_scientific_requirement='not_assigned',source='results/rp1_boundary_validation_v14/reconstruction_all.csv')
        for k in ['output_RMS_C','task_RMSE_change_C','output_max_C','output_abs_q50_C','output_abs_q90_C','output_abs_q99_C']:
            row.update(numbers(rr,k))
        recsummary.append(row)
    g.write_csv(OUT/'reconstruction_summary.csv',recsummary)
    tolsummary=[]
    tk=['dataset','point','method','condition','hypothetical_tolerance_C']
    for key,rr in grouped(tolerance,tk):
        tolsummary.append(dict(zip(tk,key),n=len(rr),joint_requirement_met=sum(r['joint_requirement_met']=='True' for r in rr),
            positive_RMSE_degradation_met=sum(r['positive_RMSE_degradation_met']=='True' for r in rr),
            origin='v14 existing hypothetical analysis;not operational',source='results/rp1_boundary_validation_v14/new_reconstruction_tolerance.csv'))
    g.write_csv(OUT/'reconstruction_tolerance_summary.csv',tolsummary)
    for r in main23:
        method=r['method'];extra=[x for x in repeat if NAMES[x['point'].split('_')[0]]==method]
        r['v14_repeats_separate']=json.dumps(extra,ensure_ascii=False)
        r['conditions_table']='comparison_conditions.csv';r['task_results']='grouped_use_summary.csv'
        r['current_claim_scope']='Tested input/configuration/requirement only;old v13 counts and newer v14 counts remain separate'
    g.write_csv(OUT/'main23_summary.csv',main23)
    for r in literature:
        if r['current_status']=='runnable_adaptation_science_complete':
            r['v17_status']='generation_detection_v15_science_v16_independent_controls_v17'
            r['current_evidence']='results/rp1_generation_controls_v17/report.md'
        elif r['current_status']=='main23_conditional_boundary_validated':
            r['v17_status']=r['current_status'];r['current_evidence']='results/rp1_generation_controls_v17/benchmark/main23_summary.csv'
        else:
            r['v17_status']=r['current_status'];r['current_evidence']=r['evidence']
        r['v17_new_method_implementation']='False'
    g.write_csv(OUT/'literature33_status.csv',literature)
    claims=[
      dict(id='C1',claim='适用性必须同时关联检测、科学结果及信息访问/预算条件',evidence='comparison_conditions.csv;grouped_use_summary.csv',limits='不跨功能/辅助信息分组总体排名',remaining='真实业务要求未指定；只支持登记研究场景'),
      dict(id='C2',claim='已测AK/NSHGW/SDHSW有保持案例，也有重复反例；HGW所测日配置未保持',evidence='main23_summary.csv;v14/repeat_summary.csv',limits='每年30次固定输入配置；AK存在性0位，HGW预算B2，其余三项B1',remaining='不推广到所有参数/真实年份/训练种子'),
      dict(id='C3',claim='小扰动可经阈值入口和时间窗口改变事件或状态',evidence='results/rp1_boundary_validation_v14/mechanism_point_cases.csv;results/rp1_boundary_validation_v14/controls_comparison.csv',limits='局部机制对照不等于新水印算法或生态损害证明',remaining='更广数据范围仍未验证'),
      dict(id='C4',claim='固定重建响应因配置与评分支持集而异；小输出差异不补偿检测失败',evidence='reconstruction_summary.csv;reconstruction_tolerance_summary.csv',limits='保持输出与相对共同参照RMSE变化分开；假设容差非业务标准',remaining='2022误差依据不足保留；单次固定模型评价不等于预测任务验证'),
      dict(id='C5',claim='生成科学距离包含有限表样本波动，部分配置相对独立参照仍增加差异',evidence='../control_summary.csv;../sample_size_summary.csv',limits='配对差值非因果分解/等价性检验；生成质量独立判断',remaining='单训练种子、4地点、固定日历；无跨领域结论'),
      dict(id='C6',claim='33项为23观测+4生成+1TIN+5机制待查，不能统称33种完成的baseline',evidence='literature33_status.csv',limits='TIN有碰撞边界；五项未实现，不以占位实现计数',remaining='缺口按核心公式/版本证据逐项查证')
    ]
    g.write_csv(OUT/'claims.csv',claims)
    stages=Counter(r['stage'] for r in trials)
    g.dump(OUT/'summary.json',dict(source_artifacts=763,new_observational_embeddings=0,new_reconstruction_runs=0,
        branches=dict(Counter(r['branch'] for r in trials)),stages=dict(stages),use_rows=3052,reconstruction_rows=1012,
        main_methods=23,literature_items=33,generative_adaptations=4,TIN_separate=1,pending_mechanisms=5,
        table_rows={'grouped_use_summary.csv':len(use_summary),'comparison_conditions.csv':len(conditions),
                    'reconstruction_summary.csv':len(recsummary),'reconstruction_tolerance_summary.csv':len(tolsummary)},
        sources=SOURCES,script_sha256=g.sha(__file__),created_utc=g.base.now()))
    print('SYNTHESIZED',dict(stages),len(use_summary),len(conditions),len(recsummary),flush=True)
if __name__=='__main__':main()
