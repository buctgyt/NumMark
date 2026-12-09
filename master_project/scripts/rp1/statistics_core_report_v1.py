"""Three-experiment presentation built only from saved results and new statistics."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,gzip,hashlib,html,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as u
REPORT=u.REPORT;OUT=u.OUT
def parsed(r):
    identifiers={'evidence_id','dataset','dataset_name','method','source_sha256','comparison_group','current_comparison_group','source_protocol'}
    return {k:v if k in identifiers or k.endswith('_sha256') else u.parse(v) for k,v in r.items()}
def readrows(p):return [parsed(r) for r in u.rows(ROOT/p)]
def compact(r,keys):return {k:r.get(k) for k in keys}
def rng(v):
    a=[float(x) for x in v if x is not None and x!='']
    return [min(a),max(a)] if a else None
def countval(a):return sum(bool(v) for v in a if v is not None)
def detection(record):
    r=u.read(ROOT/record);d=r.get('detection_validation',r.get('validation',{}))
    pos=d.get('positive_accepted',d.get('self_accepted',d.get('same_accepted')))
    false=d.get('false_families',d.get('wrong_family_false_count',d.get('wrong_families_accepted')))
    families=d.get('families',d.get('wrong_family_count',d.get('total_families')))
    other=d.get('other_content_accepted',d.get('other_data_accepted',d.get('other_accepted')))
    clean=d.get('unmarked_correct_key_accepted',d.get('unmarked_accepted'))
    if 'outcomes' in r:
        oo=r['outcomes'];same=[a for a in oo if a['case'] in ('same_data','self')];others=[a for a in oo if a['case'] in ('different_values_same_ids','other_data_same_ids')];wrong=[a for a in oo if a['case']=='wrong_key']
        pos=same[0]['accepted'] if same else None;other=others[0]['accepted'] if others else None
        false=sum(a['accepted'] for a in wrong);families=len(wrong)
        if r.get('wrong_key'):
            false=r['wrong_key']['false_accepts'];families=r['wrong_key']['wrong_keys']
        if r.get('nulls') and 'self' in r['nulls']:
            trials=r['nulls']['self']['trials'];groups={t['family'] for t in trials}
            false=sum(any(t['score']>=r['threshold'] for t in trials if t['family']==i) for i in groups);families=len(groups)
        if same and 'detection_checks_pass' in same[0]:d=dict(d,detection_checks_pass=same[0]['detection_checks_pass'])
        if 'threshold' in r:d=dict(d,threshold=r['threshold'])
    return dict(record=record,dataset=r['dataset'],method=r['method'],repeat=r.get('repeat'),
        positive_accepted=pos,threshold=d.get('threshold'),negative_families=families,negative_false_families=false,
        unmarked_accepted=clean,other_content_accepted=other,
        legacy_joint_check=d.get('detection_checks_pass',d.get('basic_checks_pass',d.get('detection_pass'))),
        acceptance_source='saved positive/self decision' if pos is not None else 'unavailable; not inferred from legacy combined check',
        status=r.get('status'),record_sha256=u.sha(ROOT/record))
def summarize_det(paths):
    dd=[detection(p) for p in paths]
    return dict(detected=sum(bool(r['positive_accepted']) for r in dd if r['positive_accepted'] is not None),
        evaluated=sum(r['positive_accepted'] is not None for r in dd),unavailable=sum(r['positive_accepted'] is None for r in dd),
        negative_false_count=sum(r['negative_false_families'] or 0 for r in dd),
        negative_family_count=sum(r['negative_families'] or 0 for r in dd),
        clean_accepts=sum(bool(r['unmarked_accepted']) for r in dd),clean_tests=sum(r['unmarked_accepted'] is not None for r in dd),
        other_accepts=sum(bool(r['other_content_accepted']) for r in dd),other_tests=sum(r['other_content_accepted'] is not None for r in dd),
        thresholds=[r['threshold'] for r in dd],negative_scope='descriptive sum across shared-input credentials, not independent population FPR'),dd
def stat_tables():
    execution=u.read(OUT/'execution.json');agg=defaultdict(list);dataset_rows=[]
    for ds in execution['datasets']:
        p=ROOT/ds['statistics_file'];assert u.sha(p)==ds['sha256']
        with gzip.open(p,'rt',encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                r=parsed(row);agg[(r['dataset'],r['method'],r['scope'],r['field'])].append(r)
        dataset_rows.append(compact(ds,['dataset','methods','candidates','field_channels','detail_rows','full_numeric_records','shape','statistics_file','layout']))
    fields=[]
    for (did,m,scope,f),rr in sorted(agg.items()):
        first=rr[0];assert len(rr)==3
        x=dict(dataset=did,method=m,scope=scope,field=f,unit=first['unit'],variance_unit=first['variance_unit'],repeats=3,
               n_range=rng([a['n'] for a in rr]),support_records=first['support_input_records'],full_numeric_records=first['full_numeric_records'],
               historical_task_scored=first['historical_task_scored'])
        for k in ['raw_mean','raw_variance','represented_mean','represented_variance','watermarked_mean','watermarked_variance',
                  'watermark_changed_fraction','representation_mean_delta','representation_variance_delta',
                  'watermark_mean_delta','watermark_variance_delta','total_mean_delta','total_variance_delta',
                  'watermark_mean_relative_delta','watermark_variance_relative_delta']:
            x[k+'_range']=rng([a[k] for a in rr])
        x['mean_relative_defined_repeats']=sum(a['watermark_mean_relative_delta'] is not None for a in rr)
        x['variance_relative_defined_repeats']=sum(a['watermark_variance_relative_delta'] is not None for a in rr)
        x['detail_file']='statistics/'+did+'.csv.gz'
        fields.append(x)
    u.csvwrite(REPORT/'statistics_by_method_field.csv',fields)
    u.csvwrite(REPORT/'statistics_dataset_coverage.csv',dataset_rows)
    return fields,dataset_rows

def build():
    REPORT.mkdir(parents=True,exist_ok=True)
    index=readrows('reports/rp1_use_unified_v1/use_impact_main_table.csv')
    fields,datasets=stat_tables()
    summaries=readrows('reports/rp1_statistics_core_v1/statistics_candidate_summary.csv')
    summaries_by=defaultdict(list)
    for r in summaries:summaries_by[(r['dataset'],r['method'])].append(r)
    # Condition-specific cost and attack tables: never attach their measurements as if the primary input were identical.
    costs=readrows('reports/rp1_cost_scale_v1/main_table.csv')
    costdrop={'full_message','message_ber','positive_score','embedding_diagnostics'}
    costrows=[dict(dataset='D24',condition='cost-scale-v1:'+str(r['rows']),**{k:v for k,v in r.items() if k not in costdrop}) for r in costs]
    u.csvwrite(REPORT/'experiment1_cost_conditions.csv',costrows)
    robust=readrows('reports/rp1_covertype_robustness_repeated_v2/main_table.csv')
    attacks=[]
    for r in robust:
        out=dict(experiment=3,kind='robustness',dataset='D24',condition='record-attack-v2:'+str(r['attack'])+':'+str(r['level']))
        out.update({k:v for k,v in r.items() if k not in {'ber_mean','ber_q10','ber_q90','full_message_rate'}})
        out['source']='reports/rp1_covertype_robustness_repeated_v2/main_table.csv'
        attacks.append(out)
    extras=[]
    sources=[
      ('parameter','reports/rp1_parameter_anomaly_v1/parameter_main_table.csv'),
      ('message_structure','reports/rp1_comparison_conditions_v1/message_type_comparison.csv'),
      ('capacity','reports/rp1_comparison_conditions_v1/input_size_comparison.csv')]
    for kind,src in sources:
        for r in readrows(src):
            paths=r.get('sources',r.get('records')) or [];de,dd=summarize_det(paths)
            setting=str(r.get('axis',''))+':'+str(r.get('value',r.get('setting')))
            row=dict(experiment=3,kind=kind,dataset=r['dataset'],method=r['method'],condition=setting,source=src,
                detected=de['detected'],observations=de['evaluated'],detection_rate=de['detected']/de['evaluated'] if de['evaluated'] else None,
                detection_unavailable=de['unavailable'],negative_false_count=de['negative_false_count'],negative_family_count=de['negative_family_count'],
                clean_accepts=de['clean_accepts'],other_accepts=de['other_accepts'],thresholds=de['thresholds'],
                legacy_joint_check_passes=r.get('detection_pass'),scope='paired existing configurations; no new attacks; source conditions not pooled with formal robustness',
                information_bits=r.get('information_bits',r.get('message_bits')),coded_bits=r.get('coded_bits'),
                input_records=r.get('support_cycles',r.get('input_rows')),records=paths)
            if kind=='parameter':
                row['metrics']={k:v for k,v in (r.get('ranges') or {}).items() if k not in {'ber','erased_bits','covered_information_positions'}}
                row.update(field_pass=r.get('field_pass'),budget_pass=r.get('budget_pass'),redundancy_unit=r.get('redundancy_unit'))
            else:
                row['metrics']=compact(r,['nrmse','changed_cells','projected_cells','budget_pass','field_pass','side_bytes','task_scopes'])
            saved=[u.read(ROOT/p) for p in paths]
            row['auxiliary_bytes']=[a.get('side_bytes') for a in saved]
            row['original_required']=[a.get('original_required',a.get('capability',a.get('method_capability',{})).get('original_required')) for a in saved]
            row['parameters']=[a.get('parameters',a.get('method_parameters')) for a in saved]
            extras.append(row)
    u.csvwrite(REPORT/'experiment3_main.csv',attacks+extras)
    coverage=readrows('reports/rp1_covertype_robustness_repeated_v2/method_coverage.csv')
    u.csvwrite(REPORT/'experiment3_baseline_eligibility.csv',coverage)
    # Full primary method-dataset registry, including non-execution and degenerate inputs.
    master=[];all_det=[]
    for r in index:
        did,m=r['dataset'],r['method'];paths=r.get('records') or [];de,dd=summarize_det(paths)
        for item in dd:
            assert item['dataset']==did
            assert item['method']==m or (m=='Shehab' and item['method']=='Shehab-capacity2048'),(m,item['method'])
            item['source_method']=item['method'];item['method']=m
        all_det+=dd
        ss=summaries_by.get((did,m),[])
        zero=r['group']=='zero_watermark'
        cr=[a['condition'] for a in costrows if did=='D24' and a['method']==m]
        ar=[a['condition'] for a in attacks if did=='D24' and a['method']==m]
        er=[a['kind']+':'+a['condition'] for a in extras if a['dataset']==did and a['method']==m]
        x=dict(dataset=did,dataset_name=r['dataset_name'],method=m,group=r['group'],status=r['status'],
            experiment1_detected=de['detected'],experiment1_evaluated=de['evaluated'],detection_unavailable=de['unavailable'],
            detection_role='same-input verification' if zero else 'positive detection at frozen rule',
            negative_false_count=de['negative_false_count'],negative_family_count=de['negative_family_count'],
            unmarked_accepts=de['clean_accepts'],unmarked_tests=de['clean_tests'],other_accepts=de['other_accepts'],other_tests=de['other_tests'],
            thresholds=de['thresholds'],legacy_joint_check_passes=r.get('detection_pass'),
            information_bits=r.get('information_bits'),coded_bits=r.get('coded_bits'),auxiliary_bytes=r.get('side_bytes'),original_required=r.get('original_required'),
            comparison_group=r.get('current_condition_key',r.get('current_comparison_group')),support_samples=r.get('support_samples'),
            field_checks=r.get('field_check_pass'),budget_checks=r.get('budget_check_pass'),
            experiment1_cost_conditions=cr,
            experiment2_statistics='complete_saved_candidates' if ss else ('unchanged_input_reuse_clean_reference; verification_status_separate' if zero else 'incompatible_no_watermarked_data'),
            statistics_details='statistics/'+did+'.csv.gz' if ss else 'clean_statistics.csv' if zero else None,
            statistics_fields=ss[0]['fields'] if ss else None,
            actual_modified_cells_range=rng([a['watermark_changed_cells'] for a in ss]),
            actual_modified_fraction_range=rng([a['watermark_changed_cells']/a['support_scalar_cells'] for a in ss]),
            experiment2_primary_metric=r.get('primary_metric'),raw_primary=r.get('full_raw_primary'),
            represented_primary=r.get('full_represented_primary'),watermarked_primary=r.get('full_watermarked_primary'),
            experiment3_robustness_conditions=ar,experiment3_parameter_conditions=er,
            joint_parameter_formal_attack='not yet evaluated under shared conditions' if cr or ar or er else 'not scheduled',
            source_records=paths,source_table='reports/rp1_use_unified_v1/use_impact_main_table.csv',
            scope_note='cost/attack/parameter links refer to their own input and protocols, not primary-row matched measurements; 3credentials not independent datasets',
            availability_reason=r.get('reason'))
        master.append(x)
    assert len(master)==880
    assert len([a for a in master if a['experiment2_statistics']=='complete_saved_candidates'])==618
    assert all(a['positive_accepted'] is not None for a in all_det if a['method'] in {r['method'] for r in index if r['group']!='zero_watermark'})
    u.csvwrite(REPORT/'three_experiments_master.csv',master)
    exp1keys=[k for k in master[0] if not k.startswith(('experiment2','experiment3','statistics','raw_primary','represented_primary','watermarked_primary','joint_parameter'))]
    u.csvwrite(REPORT/'experiment1_main.csv',[compact(r,exp1keys) for r in master])
    u.csvwrite(REPORT/'detection_details.csv',all_det)
    # Keep existing task measurements, exclude SQL and recovery columns.
    taskrows=u.rows(ROOT/'reports/rp1_use_results_views_v1/grouped_use_results.csv')
    tasks=[]
    for r in taskrows:
        if r['module']=='sql':continue
        rr=compact(r,['evidence_id','dataset','dataset_name','method','module','module_name','use','input_variant',
             'comparison_group','group_warning','repeats','information_bits','auxiliary_bytes','original_required','parameters',
             'embedding_support','scoring_scope','modification','distortion','constraints','metric','raw','represented','watermarked',
             'delta','affected','output_change','task_condition','limits','source_table','source_csv_line','source_sha256'])
        rr['statistics_details']='statistics/'+r['dataset']+'.csv.gz' if r['module']=='primary' else None
        rr['statistics_scope']='same primary saved input; full numerical validation and embedding support' if r['module']=='primary' else 'supplemental input/model result; no new statistics calculated for this variant'
        rr['detection_reference']='experiment1_main.csv primary matching condition only; supplemental inputs require original detection record'
        tasks.append(rr)
    assert len(tasks)==944 and sum(r['module']=='primary' for r in tasks)==618
    u.csvwrite(REPORT/'experiment2_main.csv',tasks)
    dataset_overview=[]
    for d in datasets:
        did=d['dataset'];mm=[r for r in master if r['dataset']==did and r['group']!='zero_watermark' and r['experiment1_evaluated']]
        tt=[r for r in tasks if r['dataset']==did]
        dataset_overview.append(dict(**d,dataset_name=next(r['dataset_name'] for r in master if r['dataset']==did),
            primary_all3_positive=sum(r['experiment1_detected']==3 for r in mm),
            historical_joint_all3=sum(r['legacy_joint_check_passes']==3 for r in mm),
            retained_task_evidence=len(tt),task_modules=dict(Counter(r['module_name'] for r in tt))))
    u.csvwrite(REPORT/'dataset_overview.csv',dataset_overview)
    # Small reproducible examples, selected for explanations rather than ranking.
    examples=[]
    selections=[('D01','QIM','PAY_AMT1'),('D15','QIM','TS1'),('D20','ATBaM-adapted','I'),
                ('D04','QIM','sst'),('D25','QIM','elevation')]
    for did,m,field in selections:
        options=[r for r in fields if r['dataset']==did and r['method']==m and r['scope']=='embedding_support']
        selected=next((r for r in options if r['field'].lower()==field.lower()),options[0] if options else None)
        if selected:examples.append(selected)
    u.csvwrite(REPORT/'representative_statistics.csv',examples)
    units=[]
    for d in datasets:
        rr=[r for r in fields if r['dataset']==d['dataset']]
        units.append(dict(dataset=d['dataset'],field_channels=d['field_channels'],
            missing_unit_fields=sorted({r['field'] for r in rr if 'not supplied' in r['unit'] or 'source field unit' in r['unit']})))
    u.csvwrite(REPORT/'unit_metadata_limits.csv',units)
    summary=dict(status='built',methods=len({r['method'] for r in master}),datasets=len(datasets),registry_rows=len(master),
        direct_combinations=618,statistical_candidates=1854,statistical_field_scope_rows=sum(d['detail_rows'] for d in datasets),
        aggregated_field_scope_rows=len(fields),use_evidence_rows=len(tasks),excluded_sql_rows=len(taskrows)-len(tasks),
        cost_conditions=len(costrows),robustness_conditions=len(attacks),parameter_conditions=len(extras),
        detection_records=len(all_det),detection_unknown=sum(r['positive_accepted'] is None for r in all_det),
        new_embedding=0,new_training=0,new_inference=0,new_attacks=0,new_detector_runs=0,
        source_files=u.SOURCES)
    u.write(OUT/'integration.json',summary)
    render(master,dataset_overview,examples,summary)
    print({k:v for k,v in summary.items() if k!='source_files'},flush=True)

def table(rr,cols):
    def val(v):
        if v is None:return '—'
        if isinstance(v,float):return format(v,'.7g')
        if isinstance(v,list) and len(v)==2 and all(isinstance(x,(int,float)) for x in v):return '～'.join(format(x,'.7g') for x in v)
        return str(v).replace('|','/')
    return '\n'.join(['|'+'|'.join(b for a,b in cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+
        ['|'+'|'.join(val(r.get(a)) for a,b in cols)+'|' for r in rr])
def render(master,datasets,examples,summary):
    text="""# 三个核心实验统一结果与数据统计量保持

## Material Passport
类型：冻结成品的描述统计补算＋历史结果整合。没有新增水印嵌入、检测调用、任务训练、推理或攻击。数值数据的当前适配实现与条件性观察，不是原论文全系统复现或普遍可用性认证。

"""
    text+=f"当前40项适配实现、22数据集、880登记组合。已完成618个直接嵌入组合、1854份保存成品的逐字段统计，共{summary['statistical_field_scope_rows']}条“成品—字段—范围”记录。全部22数据集有对应统计，130个直接不兼容组合保留。6种零水印保持各自注册输入不变，124已评价与8编码退化仍分列。原始统计参考不冒充不同注册子集的实测统计，未重复运行零水印用途评价。\n\n"
    text+="""| 核心实验 | 结果入口 | 本轮处理 |
|---|---|---|
| 实验一：水印有效性与计算成本 | [方法与数据集主表](experiment1_main.csv)、[成本条件表](experiment1_cost_conditions.csv)、[逐次检测](detection_details.csv) | 从保存判定取正例接受；负例单列；成本保留原独立规模条件 |
| 实验二：数据用途影响 | [用途主表](experiment2_main.csv)、[逐方法逐字段统计](statistics_by_method_field.csv)、[原始基线](clean_statistics.csv) | 新增均值/方差及配对变化；944条用途证据保留，27条SQL历史证据移出 |
| 实验三：鲁棒性与参数权衡 | [条件主表](experiment3_main.csv)、[攻击基线资格](experiment3_baseline_eligibility.csv) | 复用350个攻击条件及25个参数/消息结构/容量条件，移出恢复率主指标 |

[880行统一索引](three_experiments_master.csv)同时提供三类结果对应关系；不同输入的成本和攻击只建立条件链接，不填成同一成品的联合测量。[可筛选浏览](index.html)。方法数、用途记录数、字段数和攻击次数不可相加作为独立实验数。

## 统计定义和范围
- 按字段/通道计算均值与总体方差（ddof=0），均值保留字段单位，方差保留单位平方。表格、序列、网格都保留最后一维字段；DEM显式转为单个高程字段。跨时间/空间聚合只是统计摘要，不证明结构保持。
- 原始→表示、表示→水印、原始→水印分别计算有符号差、绝对差。相对变化分母接近零时记NA；数值稳定性阈值不是用途容差。
- 每份成品有完整验证数值范围和允许修改输入范围两种视图。完整范围在保存修改位置替换，其他位置原值不变；不能称全量源数据已嵌入。它也不一定等于旧任务的评分范围：Forest CoverType任务只评分512/2048条，统计完整验证数值范围为87151条；Hydraulic为279条数值输入/169条任务评分，PTB-XL为2198/2158。任务资格掩码不用于删去已有数值输入，训练和开发数据不纳入。实际修改比例单列。
- 同一比较使用共同有限值掩码。字段/通道单位缺失的原元数据保持未提供，不猜测单位。RNA-Seq仅当前已选512个字段，不代表所有基因。
- 三组凭据的最小—最大区间不是置信区间。相同均值/方差也不证明逐条数值或任务保持；不将任意浮点差异直接判为不可用。
- 本轮统一统计覆盖当前主任务成品。独立输入、训练用途、参数成品等补充条件保留原结果，没有自动声称其全部获得本轮新增统计。

## 22数据集覆盖
"""
    text+=table(datasets,[('dataset_name','数据集'),('methods','直接方法'),('candidates','成品'),('field_channels','字段/通道'),('full_numeric_records','完整数值记录'),('primary_all3_positive','正例3/3方法数'),('historical_joint_all3','历史完整检查3/3')])
    text+="\n\n最后两列含义不同：前者是保存的正确凭据接受，后者含负例等联合条件。不因展示口径变化修改历史阈值或将原失败配置宣称为可靠检测。基础3/3不是总体检出率100%。\n\n## 代表字段结果\n"
    text+=table(examples,[('dataset','数据'),('method','方法'),('field','字段'),('unit','单位'),('represented_mean_range','表示对照均值'),('watermark_mean_delta_range','水印均值变化'),('represented_variance_range','表示对照方差'),('watermark_variance_delta_range','水印方差变化')])
    text+="""

OISST的QIM当前成品，平均海温变化约0.000022—0.000146℃，方差相对变化约0.0047%—0.0084%；同批成品既有MHW事件成员变化约1.64%（5564—5627单元日）。因此统计量变化较小仍可能伴随事件输出变化，不能单用均值或方差代替用途评价。指标对应不同聚合对象和单位，百分比不能直接比较大小。

上述案例是明确选择的解释示例，不用于跨字段或方法排行。完整表中可按相同输入范围、消息量、辅助信息和预算筛选；数值变化需结合既有任务结果阅读。

## 保留的证据边界与下一缺口
- 当前正式鲁棒性只使用Forest CoverType；零水印不做鲁棒攻击。主表不引用已退出的旧Hydraulic攻击和2q/4q作为当前鲁棒性结论。
- 检测是唯一水印效果主指标；消息长度/编码长度仍是比较条件，历史恢复记录留在原始来源供追溯，不作为并列结果列。
- 350攻击条件中接口不支持项保留NA；27种原兼容方法的基线失败仍在资格表中，不只展示成功方法。
- 数据统计量保持已补齐当前618个主任务组合。实验三中“代表参数×正式攻击×用途变化”的共同条件联合证据仍待补，不通过拼接不同数据或规模制造结果。
- 查询实验停止扩展。字段约束属于实验一，继续保留。
- 现有数据集/方法覆盖不等于每种方法在所有规模、模型、攻击或用途上都已验证。

## 审计与复算
协议、输入与成品哈希见[冻结协议](../../configs/rp1/statistics_core_v1/protocol.json)；执行记录见[execution.json](../../results/rp1_statistics_core_v1/execution.json)。读取器对Fortran存储布局的修订单独登记，统计定义未改变。独立复核见[verification.json](../../results/rp1_statistics_core_v1/verification.json)（完成后生成）。详细逐次统计采用gzip CSV，保留全部字段和来源，不复制水印数值成品。
"""
    (REPORT/'report.md').write_text(text)
    # One filterable table with three tabs. Detailed numeric tables stay downloadable.
    tabs=[
      ('experiment1_main.csv','实验一：有效性与成本',['dataset_name','method','status','experiment1_detected','experiment1_evaluated','negative_false_count','negative_family_count','experiment1_cost_conditions']),
      ('experiment2_main.csv','实验二：用途影响',['dataset_name','method','module_name','metric','represented','watermarked','delta','statistics_details']),
      ('experiment3_main.csv','实验三：鲁棒性与参数',['dataset','method','kind','condition','status','detected','observations','detection_rate'])]
    data=[]
    for file,label,cols in tabs:
        data.append(dict(label=label,file=file,columns=cols,rows=[compact(r,cols) for r in readrows('reports/rp1_statistics_core_v1/'+file)]))
    encoded=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>RP1 三个核心实验</title>
<style>body{font:15px system-ui;margin:32px;color:#152237;background:#f6f8fb}button,input{padding:10px;margin:5px}table{border-collapse:collapse;background:white;width:100%}th,td{border:1px solid #d7dfe8;padding:9px;text-align:left;vertical-align:top}th{position:sticky;top:0;background:#e8eef7}td{max-width:280px;overflow-wrap:anywhere}a{color:#1756a9}p{line-height:1.7}.note{background:#e9f1fb;padding:12px}</style>
<h1>RP1：三个核心实验</h1><p class="note">40项适配实现 · 22数据集 · 880登记组合。检测为正确凭据接受次数；误接受单列。统计量逐字段比较，SQL查询退出主实验。不同输入条件不合并排名。</p>
<p><a href="report.md">报告与22数据集覆盖</a> · <a href="three_experiments_master.csv">880行统一索引</a> · <a href="statistics_by_method_field.csv">均值与方差表</a> · <a href="experiment1_cost_conditions.csv">计算成本表</a></p>
<div id="tabs"></div><input id="search" placeholder="搜索数据集、方法、条件" size="45"><span id="count"></span><div id="content"></div>
<script>const data=DATA;let active=0;
const labels={dataset_name:'数据集',dataset:'数据编号',method:'方法',status:'状态',experiment1_detected:'正例接受次数',experiment1_evaluated:'有效核验次数',negative_false_count:'错误凭据接受',negative_family_count:'错误凭据检查数',experiment1_cost_conditions:'独立成本条件',module_name:'用途子项',metric:'指标',represented:'表示对照',watermarked:'水印后',delta:'配对变化',statistics_details:'统计量明细',kind:'条件类型',condition:'实验条件',detected:'正例检出',observations:'有效次数',detection_rate:'检出比例'};const value=x=>x===null||x===undefined?'—':typeof x==='object'?JSON.stringify(x):String(x);
const esc=x=>value(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function render(){const d=data[active],q=document.getElementById('search').value.toLowerCase();const r=d.rows.filter(x=>JSON.stringify(x).toLowerCase().includes(q));document.getElementById('count').textContent=r.length+' 条条件/证据';document.getElementById('content').innerHTML='<p><a href="'+d.file+'">下载本实验主表</a></p><table><thead><tr>'+d.columns.map(k=>'<th>'+esc(labels[k]||k)+'</th>').join('')+'</tr></thead><tbody>'+r.map(x=>'<tr>'+d.columns.map(k=>'<td>'+esc(x[k])+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
data.forEach((d,i)=>{const b=document.createElement('button');b.textContent=d.label;b.onclick=()=>{active=i;render()};document.getElementById('tabs').append(b)});document.getElementById('search').oninput=render;render();</script></html>"""
    (REPORT/'index.html').write_text(page.replace('DATA',encoded))
if __name__=='__main__':build()
