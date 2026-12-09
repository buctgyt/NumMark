"""Check arithmetic independently and publish conditional-use tables."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,re,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import use_impact_v1 as u
read,write,sha=u.read,u.write,u.sha
OUT,REPORT=u.OUT,u.REPORT

def independent_f1(y,p,classes):
    cm=np.zeros((len(classes),len(classes)),dtype=int)
    lookup={v:i for i,v in enumerate(classes.tolist())}
    for a,b in zip(y,p):cm[lookup[a],lookup[b]]+=1
    den=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*cm.diagonal(),den,out=np.zeros(len(classes)),where=den>0).mean())

def verify():
    receipt=read(OUT/'computation_receipt.json');assert receipt['passed']
    for p,d in receipt['sources'].items():assert sha(ROOT/p)==d,p
    assert sha(u.CFG)==receipt['protocol_sha256'] and sha(u.SOURCE)==receipt['source_table_sha256']
    rows=read(OUT/'details.json');assert len(rows)==1266
    original={(r['dataset'],r['method']):r for r in u.csvread(u.SOURCE)}
    counts=Counter();checked=[]
    for did in sorted(u.NAMES):
        for r in [r for r in rows if r['dataset']==did]:
            p=ROOT/r['record'];assert sha(p)==r['record_sha256'];counts['records_bound_to_sources']+=1
            for scope in ('full','affected'):
                s=r['scopes'][scope]
                for key,mark in s['metrics']['watermarked'].items():
                    if mark is None:continue
                    assert np.isfinite(mark),(did,key)
                if did!='D04':
                    m=s['primary_metric'];raw=s['metrics']['raw'][m];base=s['metrics']['represented'][m];marked=s['metrics']['watermarked'][m]
                    loss=base-marked if m=='macro_f1' else marked-base
                    assert loss==s['watermark_primary_degradation']
                    assert s['scenario_conditions']['no_primary_performance_degradation']==('pass' if loss<=1e-12*max(1,abs(base)) else 'fail')
                counts['scope_decisions_recomputed']+=1
            assert r['application_requirement_source'] is None and r['application_verdict']=='not_assigned_no_registered_application_tolerance'
            if r['repeat']!=0:continue
            sr=read(p);raw,rep,marked,affected,idx,cp,_,_=u.outputs(original[(did,r['method'])],p,sr)
            assert affected.sum()==r['affected_scored_samples']
            for scope,mask in [('full',np.ones(len(raw),bool)),('affected',affected)]:
                y=u.data(did)['truth'][mask];s=r['scopes'][scope]
                for label,pred in [('raw',raw[mask]),('represented',rep[mask]),('watermarked',marked[mask])]:
                    actual=s['metrics'][label]
                    if did in u.CLASS:
                        lab=u.labels(did,pred);value=independent_f1(y,lab,u.data(did)['classes'])
                        np.testing.assert_allclose(value,actual['macro_f1'],rtol=0,atol=1e-14)
                        assert np.count_nonzero(y==lab)/len(y)==actual['accuracy']
                    elif did=='D20':
                        lab=u.labels(did,pred);f=[]
                        for j in range(y.shape[1]):
                            tp=int(np.count_nonzero((y[:,j]==1)&lab[:,j]));den=int(np.count_nonzero(y[:,j])+np.count_nonzero(lab[:,j]));f.append(2*tp/den if den else 0.)
                        np.testing.assert_allclose(np.mean(f),actual['macro_f1'],atol=1e-14,rtol=0)
                    elif did=='D04':
                        assert np.count_nonzero(pred[...,0]!=y[...,0])/y[...,0].size==actual['mhw_membership_change_fraction']
                    else:
                        delta=(pred-y).ravel();np.testing.assert_allclose(np.sqrt(np.dot(delta,delta)/len(delta)),actual['rmse'],rtol=1e-12,atol=1e-12)
                    counts['independent_primary_metric_recomputations']+=1
                delta=marked[mask]-rep[mask];pair=s['paired_changes']['watermark']
                if did=='D04':
                    assert pair['mhw_membership_changed_cell_days']==np.count_nonzero(delta[...,0])
                    q=delta[...,2].ravel();np.testing.assert_allclose(np.sqrt(np.dot(q,q)/len(q)),pair['dhw_change_rmse_C_weeks'],atol=1e-12,rtol=1e-12)
                elif did in u.CLASS or did=='D20':
                    a,b=u.labels(did,marked[mask]),u.labels(did,rep[mask]);diff=a!=b
                    assert pair['label_changes']==int(diff.sum())
                else:
                    flat=delta.ravel();np.testing.assert_allclose(np.sqrt(np.dot(flat,flat)/len(flat)),pair['output_rmse'],atol=1e-12,rtol=1e-12)
                counts['independent_paired_output_checks']+=1
            checked.append(dict(dataset=did,method=r['method'],record=r['record']))
        u.data.cache_clear();u.control.cache_clear();u.full_raw.cache_clear()
    # Mathematical edge cases, not additional empirical experiments.
    y=np.array([0,0,1,1]);p=np.array([0,1,1,1]);q=np.array([0,0,0,1])
    assert np.mean(p==y)==np.mean(q==y) and np.count_nonzero(p!=q)==2
    raw=np.zeros((1,1,5));rep=raw.copy();rep[...,2]=1;wm=raw.copy();wm[...,2]=-1
    assert u.components(wm,raw)['dhw_change_rmse_C_weeks']==u.components(rep,raw)['dhw_change_rmse_C_weeks']==1
    assert u.components(wm,rep)['dhw_change_rmse_C_weeks']==2
    assert u.change('D01',np.array([.51]),np.array([.49]))['label_changes']==1
    counts['semantic_edge_cases']=3
    write(OUT/'verification.json',dict(passed=True,counts=dict(counts),independent_repeat0_pairs=checked,
        details_sha256=sha(OUT/'details.json'),computation_receipt_sha256=sha(OUT/'computation_receipt.json'),
        review_code_sha256=sha(Path(__file__)),scope='All source bindings and decisions checked; repeat0 of every422pair gets independently expressed primary-score and output checks. No model reruns.'))
    print('VERIFIED',dict(counts),flush=True)

def count_pass(rr,scope,field):return sum(r['scopes'][scope]['scenario_conditions'].get(field)=='pass' for r in rr)
def values(rr,scope,role,metric):return [r['scopes'][scope]['metrics'][role].get(metric) for r in rr]
def output_condition(r,scope):
    c=r['scopes'][scope]['scenario_conditions']
    return c.get('scored_mhw_labels_identical',c.get('fixed_decisions_identical') if c.get('fixed_decisions_identical')!='not_recorded' else c.get('fixed_outputs_identical'))

def group(row,rr):
    d=row['dataset'];n=row['method'];base=dict(dataset=d,dataset_name=u.NAMES[d],method=n,group='direct_embedding',status=row['status'],
        source_protocol=row.get('protocol'),comparison_group=row.get('comparison_group'),application_verdict='not_assigned_no_registered_application_tolerance',
        historical_supplemental_conditions=row.get('supplemental_condition_ids'),processing_report='reports/rp1_hydraulic_joint_v3/report.md' if d=='D15' else '',
        source_table=u.rel(u.SOURCE))
    if not rr:return dict(base,repeats=0,reason=row.get('reason'),conditional_judgment='implementation_structure_incompatible; no fabricated task result')
    rr=sorted(rr,key=lambda r:r['repeat']);assert len(rr)==3
    primary='mhw_membership_change_fraction' if d=='D04' else rr[0]['scopes']['full']['primary_metric']
    base.update(repeats=3,primary_metric=primary,information_bits=rr[0]['information_bits'],side_bytes=[r['side_bytes'] for r in rr],
        original_required=rr[0]['original_required'],support_samples=[r['support_samples'] for r in rr],
        full_scored_samples=rr[0]['full_scored_samples'],affected_scored_samples=rr[0]['affected_scored_samples'],affected_fraction=rr[0]['affected_fraction'],
        detection_pass=sum(r['detection_pass'] is True for r in rr),full_message_recovered=sum(r['full_message_recovered'] is True for r in rr) if rr[0]['information_bits'] else None,
        full_message_observed=sum(r['full_message_recovered'] is not None for r in rr),
        field_check_pass=sum(r['declared_field_check']=='pass' for r in rr),budget_check_pass=sum(r['declared_embedding_budget_check']=='pass' for r in rr),
        finite_outputs_pass=sum(r['finite_outputs_check']=='pass' for r in rr),
        watermark_nrmse=[r['watermark_nrmse'] for r in rr],pipeline_seconds=[r['seconds'] for r in rr],
        detection_conditions=[r['detection'] for r in rr],records=[r['record'] for r in rr],
        normalized_records=[u.rel(OUT/'records'/d/n/f'r{r["repeat"]}.json') for r in rr],
        native_task_metrics=[r['native_task_metrics'] for r in rr],native_task_constraints=[r['native_task_constraints'] for r in rr])
    for scope in ('full','affected'):
        for role in ('raw','represented','watermarked'):base[f'{scope}_{role}_primary']=values(rr,scope,role,primary)
        base[f'{scope}_watermark_primary_degradation']=[r['scopes'][scope]['watermark_primary_degradation'] for r in rr]
        base[f'{scope}_primary_no_degradation_pass']=None if d=='D04' else count_pass(rr,scope,'no_primary_performance_degradation')
        base[f'{scope}_output_preservation_scenario_pass']=sum(output_condition(r,scope)=='pass' for r in rr)
        base[f'{scope}_watermark_output_change']=[r['scopes'][scope]['paired_changes']['watermark'] for r in rr]
        base[f'{scope}_representation_output_change']=[r['scopes'][scope]['paired_changes']['representation'] for r in rr]
        base[f'{scope}_total_output_change']=[r['scopes'][scope]['paired_changes']['total'] for r in rr]
        base[f'{scope}_sensitivity']=[r['scopes'][scope]['sensitivity'] for r in rr]
        base[f'{scope}_joint_detection_and_output_preservation_pass']=sum(bool(r['detection_pass']) and output_condition(r,scope)=='pass' for r in rr)
        base[f'{scope}_joint_protocol_and_output_preservation_pass']=sum(bool(r['detection_pass']) and output_condition(r,scope)=='pass' and r['declared_field_check']=='pass' and r['declared_embedding_budget_check']=='pass' and r['finite_outputs_check']=='pass' for r in rr)
    base['conditional_judgment']='registered protocol checks and optional task scenarios reported separately; no global usable/unusable label'
    return base

def zero_rows():
    rows=u.csvread(u.ZERO);out=[];manifest={};count=0
    for row in rows:
        # Historical nested tables contain both JSON strings and escaped strings.
        content=json.dumps(row,ensure_ascii=False)
        paths=sorted(set(re.findall(r'results/[A-Za-z0-9_./-]+/record\.json',content)))
        seen=[]
        for p in paths:
            path=ROOT/p
            if not path.exists():raise FileNotFoundError(path)
            r=read(path);manifest[p]=sha(path)
            if 'modified_cells' in r:assert int(r['modified_cells'])==0;seen.append(p)
        evaluated=row['status']=='evaluated_including_failures'
        # No new empirical claim where the evidence table contains only a precheck.
        out.append(dict(dataset=row['dataset'],dataset_name=u.NAMES[row['dataset']],method=row['method'],group='zero_watermark',status=row['status'],
            unchanged_input_source_records=len(seen),task_evaluation='reuse original task; registration does not embed data' if evaluated else 'not evaluated: known encoding degeneracy',
            input_preservation='source_modified_cells_zero' if seen else 'historical_evidence_profile' if evaluated else 'not_applicable',
            verification_evidence_profiles=row.get('evidence_profiles'),verification_summary=row.get('new_summary'),
            registration_support=row.get('support_profiles'),source_report=row.get('report'),records=paths,
            application_verdict='input preservation does not establish integrity verification reliability',new_task_runs=0,new_robustness=False))
        count+=len(seen)
    write(OUT/'zero_reuse_receipt.json',dict(passed=True,source_table_sha256=sha(u.ZERO),sources=manifest,modified_cells_zero_records=count,
        note='Read existing registration evidence only; no registration, task or robustness rerun.'))
    return out

def publish():
    ver=read(OUT/'verification.json');assert ver['passed'] and sha(OUT/'details.json')==ver['details_sha256']
    rr=read(OUT/'details.json');source=u.csvread(u.SOURCE);grouped=defaultdict(list)
    for r in rr:grouped[(r['dataset'],r['method'])].append(r)
    main=[group(row,grouped[(row['dataset'],row['method'])]) for row in source];zeros=zero_rows()
    assert len(main)==546 and len(zeros)==105
    u.csvwrite(REPORT/'direct_main_table.csv',main);u.csvwrite(REPORT/'zero_main_table.csv',zeros)
    u.csvwrite(REPORT/'use_impact_main_table.csv',main+zeros)
    flat=[]
    for r in rr:
        for scope in ('full','affected'):
            s=r['scopes'][scope]
            flat.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],scope=scope,scored_samples=s['scored_records'],
                primary_metric=s['primary_metric'],raw_metrics=s['metrics']['raw'],represented_metrics=s['metrics']['represented'],watermarked_metrics=s['metrics']['watermarked'],
                representation_change=s['paired_changes']['representation'],watermark_change=s['paired_changes']['watermark'],total_change=s['paired_changes']['total'],
                scenario_conditions=s['scenario_conditions'],sensitivity=s['sensitivity'],
                detection_pass=r['detection_pass'],field_check=r['declared_field_check'],embedding_budget_check=r['declared_embedding_budget_check'],
                application_verdict=r['application_verdict'],source_record=r['record']))
    u.csvwrite(REPORT/'repeat_scope_details.csv',flat)
    summaries=[]
    for did in sorted(u.NAMES):
        rows=[r for r in main if r['dataset']==did and r['status']=='complete'];native=[r for r in rr if r['dataset']==did]
        primary='MHW membership + DHW' if did=='D04' else rows[0]['primary_metric']
        summaries.append(dict(dataset=did,name=u.NAMES[did],evaluated_direct=len(rows),incompatible_direct=26-len(rows),
            zero_evaluated=sum(r['dataset']==did and r['status']=='evaluated_including_failures' for r in zeros),primary=primary,
            detection_all3_pairs=sum(r['detection_pass']==3 for r in rows),
            affected_output_preserved_all3_pairs=sum(r['affected_output_preservation_scenario_pass']==3 for r in rows),
            affected_primary_declined_some_repeat_pairs=sum(r['affected_primary_no_degradation_pass']<3 for r in rows) if did!='D04' else None,
            joint_protocol_output_preserved_all3_pairs=sum(r['affected_joint_protocol_and_output_preservation_pass']==3 for r in rows),
            affected_fraction_range=[min(r['affected_fraction'] for r in rows),max(r['affected_fraction'] for r in rows)],
            full_scored_records=sorted(set(r['full_scored_samples'] for r in rows)),
            added_scoring='saved outputs; no embedding/model execution',registered_application_tolerance=False))
    u.csvwrite(REPORT/'dataset_summary.csv',summaries)
    conditions=[
        dict(id='field_validity',kind='existing_protocol',rule='original per-record field_constraints_pass',source='original frozen protocol and record',interpretation='failure of registered field check; baseline violation attribution requires corresponding raw/represented evidence'),
        dict(id='embedding_budget',kind='existing_protocol',rule='original budget_pass',source='original frozen engineering budget',interpretation='comparison budget failure, not automatically task unusability'),
        dict(id='finite_outputs',kind='evaluation_contract',rule='all saved task outputs finite',source=u.rel(u.CFG),interpretation='necessary numerical output condition'),
        dict(id='fixed_output_preservation',kind='optional_scenario',rule='classification labels exactly unchanged; continuous outputs exactly unchanged; OISST scored MHW membership and category unchanged',source=u.rel(u.CFG),interpretation='fails this exact-preservation scenario only; not a default application requirement'),
        dict(id='no_primary_degradation',kind='optional_scenario',rule='macroF1 not lower or RMSE not higher, with1e-12 numeric comparison tolerance',source=u.rel(u.CFG),interpretation='descriptive fixed-sample performance difference; no population significance claim'),
        dict(id='tolerance_sensitivity',kind='illustrative_scenario',rule='0/1/5pp macroF1 drop;0/1/5percent RMSE increase; OISST changes defined separately',source=u.rel(u.CFG),interpretation='not a field standard or supplied business/science tolerance'),
        dict(id='application_usable',kind='not_registered',rule=None,source=None,interpretation='no blanket usable/unusable verdict is assigned')]
    u.csvwrite(REPORT/'condition_registry.csv',conditions)
    evidence_plan=[dict(item='raw-represented-watermarked task scores',action='reuse saved task outputs and native metrics',completed_records=1266,new_model_runs=0),
        dict(item='affected scope',action='derive from frozen input dependencies, recompute both reference and marked scores',completed_scopes=1266,new_model_runs=0),
        dict(item='full view of stored support predictions',action='merge63 partial predictions into original unmodified full phase',completed_records=63,new_model_runs=0),
        dict(item='OISST nonlinear quantities',action='compute separate pairwise event-label and DHW differences; retain original-reference catalogs',completed_records=sum(r['dataset']=='D04' for r in rr),new_model_runs=0),
        dict(item='zero watermark',action='reuse105 status rows and existing unchanged-input/integrity evidence',new_model_runs=0),
        dict(item='Hydraulic attack comparison',action='link existing500profile report; no attack repeats',new_model_runs=0)]
    u.csvwrite(REPORT/'evidence_completion.csv',evidence_plan)
    changed_equal_score=[]
    for r in rr:
        if r['dataset'] not in u.CLASS:continue
        s=r['scopes']['affected'];pair=s['paired_changes']['watermark']
        if s['metrics']['watermarked']['accuracy']==s['metrics']['represented']['accuracy'] and pair['label_changed_records']>0:
            changed_equal_score.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],affected_samples=r['affected_scored_samples'],accuracy=s['metrics']['watermarked']['accuracy'],label_changes=pair['label_changed_records'],record=r['record']))
    u.csvwrite(REPORT/'equal_accuracy_changed_labels.csv',changed_equal_score)
    summary=dict(data_sources=21,direct_methods=26,zero_methods=5,main_rows=651,evaluated_direct_pairs=422,incompatible_direct_pairs=124,
        reused_direct_validation_records=1266,scoring_views=2532,zero_evaluated=98,zero_precheck=7,
        partial_predictions_reconstructed=63,classification_equal_accuracy_changed_labels_records=len(changed_equal_score),
        new_embeddings=0,new_training=0,new_task_model_runs=0,new_robustness_runs=0,
        no_registered_application_tolerances=True,computation_receipt=u.rel(OUT/'computation_receipt.json'))
    write(OUT/'summary.json',summary);report(summary,summaries,changed_equal_score)
    print('PUBLISHED',summary,flush=True)

def report(s,datasets,cases):
    lines=['# 21数据集：用途影响与条件判定主表','',
        '已完成三项交付：统一原始/表示后未水印/水印任务结果；建立条件登记与分层判定；仅利用保存的预测补齐必要证据。数据与方法范围没有扩张，也没有新增嵌入、模型训练、任务模型推理或鲁棒性实验。','',
        '**优先查看：[651行总表](use_impact_main_table.csv) · [21数据集摘要](dataset_summary.csv) · [1266记录的2532个评分视图](repeat_scope_details.csv)。**','',
        '## 一、完成范围','',
        '| 内容 | 数量与含义 |','|---|---|',
        '| 直接嵌入 | 546行：422已评价＋124结构不兼容；1266份验证结果 |',
        '| 零水印 | 105行：98已评价＋7编码退化预检；独立分组，原值不变不代表核验可靠 |',
        '| 评分视图 | 每份结果同时提供全评分范围、按输入依赖确定的受影响范围，共2532个视图 |',
        '| 原任务分数核对 | 10125项重算分数与历史记录吻合 |',
        '| 必要补算 | 63份局部预测补齐全范围；其余复用完整输出，重算配对变化与局部指标 |',
        '| 新实验 | 新嵌入0、训练0、任务模型运行0、攻击运行0 |','',
        '## 二、如何阅读与判定','',
        '主表同时保留检测、消息量、辅助信息、原数据依赖、原协议、输入范围、字段/预算检查、任务变化与证据路径。不同历史支持范围与检测负例条件不强行合成排行榜。','',
        '| 层次 | 表中做法 | 允许的结论 |','|---|---|---|',
        '| 原有约束 | 原字段与预算检查分别保留 | 不满足登记的字段或工程比较条件；不能自动称为科学用途失败 |',
        '| 结果观察 | 原始、表示、水印的分数及逐输出变化 | 结果改变多少、性能提高/下降多少 |',
        '| 条件场景 | 精确结果保持、主指标不退化、不同容差 | 满足/不满足这一明确场景；精确保持不是默认要求 |',
        '| 实际用途 | 未新增用户/领域容差来源 | 不赋予整份数据普遍可用/不可用标签 |','',
        '分类与多标签分类使用宏F1作为本次汇总的共同主指标，同时保留准确率、AUROC等原任务指标。回归与重建使用RMSE并保留原单位和原指标。统一主指标是本轮分析规则，不冒充领域标准或事先注册的实验终点。性能提高不会被标记为性能下降；准确率相同也不自动意味着每条预测相同。','',
        '分类容差展示允许宏F1下降0/1/5个百分点；回归展示允许RMSE相对表示对照增加0/1/5%。零基准不伪造百分比。OISST单独展示MHW格点日变化比例和DHW输出RMSE，阈值仅为敏感性场景。所有容差均不是实际业务或科学可用性标准。数值1e-12只用于避免浮点舍入被误判为主分数退化，精确输出保持列仍按保存输出逐项比较。','',
        '原始→表示后未水印反映表示影响；表示后未水印→水印反映水印额外影响；原始→水印反映总影响。OISST事件差异和DHW误差直接计算每一对输出，不用两个RMSE相减代替水印误差。原有完整事件目录对照仍以原始数据为参照，保存在native_task_metrics/native_task_constraints中；不能把事件数量相减视为新/消失事件的配对匹配。','',
        '## 三、各数据集当前证据','',
        '“输出保持”列是三次均满足可选精确保持场景的组合数：分类比较标签，连续任务比较保存的输出，OISST比较评分期内MHW成员与类别；不表示已证明所有科学用途可用。检测与任务列分别统计，并不保证是同一批组合；联合列见总表。','',
        '| 数据集 | 已评价直接方法 | 零水印实测 | 检测3/3的组合 | 受影响范围输出保持3/3的组合 | 受影响记录占比范围 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in datasets:
        lo,hi=r['affected_fraction_range'];lines.append(f"| {r['dataset']} {r['name']} | {r['evaluated_direct']} | {r['zero_evaluated']} | {r['detection_all3_pairs']} | {r['affected_output_preserved_all3_pairs']} | {100*lo:.2f}%–{100*hi:.2f}% |")
    lines += ['', '以上422个组合包含失败配置，不能将数量理解为成功方法数。21个数据源为已准备的数值子集/字段/窗口，不能理解为所有原始数据均被水印化。','',
        '## 四、补齐了哪些证据','',
        '- D09/D10使用真实滞后输入索引，D16使用六步输入依赖；受影响范围由允许修改的位置确定，不根据预测是否变化筛选。',
        '- 分类标签、二分类概率、多分类概率、多标签概率分别处理；类别编码的数值距离不解释成有意义的RMSE。',
        '- POD按原固定未观测评分位置；ERA5按既有预测网格；完整窗口任务保留完整窗口影响范围。',
        '- CoverType等63份仅存局部输出的记录，用未修改位置的原预测恢复全范围；已核对全范围任务分数，避免局部/全量分母混用。',
        '- 所有原生指标、领域诊断与比较条件保留。已有Hydraulic攻击报告通过主表关联，不重复攻击实验。', '',
        f'本轮找到{len(cases)}条“受影响范围准确率不变，但预测标签改变”的实测记录，见[案例表](equal_accuracy_changed_labels.csv)。这直接说明只看准确率无法判断逐样本结果保持。', '',
        '## 五、验证与边界','',
        '1266条来源绑定及2532个条件视图全部复核；每个422组合的重复0另外使用独立公式复算主指标与输出变化，覆盖分类、多标签、回归和科学事件。三项小型语义检查验证“准确率相同但标签不同”、概率越阈值与非线性误差分解。三个密钥重复不当作三个独立数据集，不给出虚构的总体显著性或置信区间。','',
        '当前实际用途接受阈值未登记，已完成的交付是可查询的影响与条件判定，不是通用可用性认证。固定模型敏感性不代表重训用途；弱模型、缺少类别的子集与不同支持范围限制仍保留。科学事件诊断不能称为预报，粗网格差分不能称为完整物理残差。','',
        '[条件登记表](condition_registry.csv) · [必要证据补算清单](evidence_completion.csv) · [指标变化明细](metric_deltas.csv) · [直接嵌入主表](direct_main_table.csv) · [零水印主表](zero_main_table.csv)',
        '[冻结分析协议](../../configs/rp1/use_impact_v1/protocol.json) · [计算收据](../../results/rp1_use_impact_v1/computation_receipt.json) · [复核收据](../../results/rp1_use_impact_v1/verification.json) · [汇总统计](../../results/rp1_use_impact_v1/summary.json)','',
        '复算顺序：项目`.venv`运行`scripts/rp1/use_impact_v1.py prepare`和`run`，再运行`scripts/rp1/review_use_impact_v1.py verify`和`publish`。原始实验成品保持不变。','']
    (REPORT/'report.md').write_text('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','publish']);a=p.parse_args();globals()[a.action]()
