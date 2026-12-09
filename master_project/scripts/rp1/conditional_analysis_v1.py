"""Stage two: systematic conditional analysis of saved RP1 observations.

No embedding, detection, model, attack or recommendation-policy execution.
"""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import csv
import hashlib
import json
import math
import statistics as st

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_conditional_analysis_v1'
DOC = ROOT / 'docs/RP1_Three_Core_Experiments_Conditional_Analysis.md'
MANIFEST = {}


def read(path):
    p = ROOT / path
    MANIFEST[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def rows(path):
    return list(csv.DictReader(read(path).open(encoding='utf-8-sig')))


def save(name, data):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in data:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def number(x):
    try:
        return float(x) if math.isfinite(float(x)) else None
    except (TypeError, ValueError):
        return None


def fmt(x):
    return '—' if number(x) is None else '0' if float(x) == 0 else f'{float(x):.6g}'


def span(values, factor=1):
    vv = [float(v)*factor for v in values if number(v) is not None]
    if not vv: return '—'
    return fmt(vv[0]) if min(vv) == max(vv) else f'{fmt(min(vv))} ～ {fmt(max(vv))}'


def table(head, data):
    def esc(x): return str(x).replace('|', '／').replace('\n', ' ')
    return '| '+' | '.join(head)+' |\n|'+'|'.join(['---']*len(head))+'|\n'+''.join('| '+' | '.join(esc(v) for v in r)+' |\n' for r in data)+'\n'


def native_ok(r):
    return r['native_accept_all'] == 'True' and r['constraints_all'] == 'True'


def usable_for_comparison(r):
    return native_ok(r) and (r['payload_mode'] != 'provided_payload' or number(r['ber_max']) == 0)


def build():
    OUT.mkdir(exist_ok=True)
    all_rows = rows('reports/rp1_overall_comparison_v1/all_combinations.csv')
    audit = rows('reports/rp1_selection_guide_v2/method_function_audit.csv')
    costs = rows('reports/rp1_selection_guide_v2/cost_profiles.csv')
    cost_summary = rows('reports/rp1_selection_guide_v2/cost_summary.csv')
    attacks = rows('reports/rp1_overall_comparison_v1/experiment3_curves.csv')
    baseline = rows('reports/rp1_overall_comparison_v1/experiment3_baselines.csv')
    science = rows('reports/rp1_overall_comparison_v1/scientific_selected_outputs.csv')
    zeros = rows('reports/rp1_selection_guide_v2/zero_scenarios.csv')
    stages = rows('reports/rp1_core_findings_v1/budget_stages_rechecked.csv')
    mapping = rows('reports/rp1_core_findings_v1/receiver_ber_recalculation.csv')
    reps = rows('reports/rp1_overall_comparison_v1/representative_configurations.csv')
    parameters = rows('reports/rp1_overall_comparison_v1/experiment3_parameters.csv')
    resource = json.loads(read('reports/rp1_core_findings_v1/resource_profiles.json').read_text())
    terrain = rows('reports/rp1_core_findings_v1/terrain_recalculation.csv')
    for p in ['docs/RP1_Core_Findings_and_Benchmark_Value.md', 'docs/RP1_Condition_Explanation_Analysis.md',
              'reports/rp1_overall_comparison_v1/verification.json', 'scripts/rp1/conditional_analysis_v1.py']:
        read(p)
    primary = [r for r in all_rows if int(r['native_records'])]
    lookup = {(r['dataset'], r['method']):r for r in all_rows}
    groups = defaultdict(list)
    for r in primary: groups[r['condition_group']].append(r)
    multi = {g:rr for g,rr in groups.items() if len(rr) > 1}
    assert len(multi) == 76 and sum(map(len,multi.values())) == 459
    for rr in multi.values():
        assert all(json.loads(r['conditions']) == json.loads(rr[0]['conditions']) for r in rr)

    # Experiment one: retain all 880 registrations; success is defined per function.
    compatibility = []
    for r in all_rows:
        row = dict(r)
        row['comparison_function_met'] = usable_for_comparison(r) if int(r['native_records']) else ''
        row['diagnostic_scope'] = 'native rule + constraints + exact provided message; not a universal ownership guarantee'
        compatibility.append(row)
    save('experiment1_all_conditions.csv', compatibility)
    method_summary = []
    for a in audit:
        m = a['method']; rr = [r for r in primary if r['method'] == m]
        zz = [r for r in zeros if r['method'] == m]
        method_summary.append(dict(method=m,kind='zero' if zz else 'modifying',
            evaluated=len(rr) if not zz else sum(r['status']!='encoding_degeneracy' for r in zz),
            not_evaluated=22-len(rr) if not zz else 0,
            native_and_constraints=sum(native_ok(r) for r in rr) if not zz else '',
            exact_message=sum(number(r['ber_max'])==0 for r in rr) if a['payload_mode']=='provided_payload' else '',
            comparison_function_met=sum(usable_for_comparison(r) for r in rr) if not zz else '',
            zero_self_match=sum(r['same_accepted_all']=='True' and r['status']!='encoding_degeneracy' for r in zz) if zz else '',
            zero_degenerate=sum(r['status']=='encoding_degeneracy' for r in zz),
            zero_purpose=sorted({r['purpose'] for r in zz}),
            reference_requirements=a['receiver_requirements'], implementation_limits=a['implementation_limits']))
    save('experiment1_method_summary.csv', method_summary)
    save('experiment1_zero_conditions.csv', zeros)
    for r in costs:
        peers = [x for x in costs if x['comparable_cost_group']==r['comparable_cost_group'] and x['status']=='complete']
        for field,label in [('embed_or_register_ms','embed'),('detect_or_verify_ms','detect')]:
            r[label+'_observed_position'] = 1+sum(float(x[field])<float(r[field]) for x in peers) if r['status']=='complete' else ''
        r['measured_peers'] = len(peers)
        r['position_scope'] = 'observed time at this input size; native work, redundancy, side information can differ; not successful-service ranking'
    save('experiment1_cost_conditions.csv', costs)

    # Experiment two: all common-condition groups, then complete-message pair comparisons.
    gp = []; pair_rows = []
    for g, rr in sorted(multi.items()):
        good = [r for r in rr if usable_for_comparison(r)]
        losses = [float(r['loss_mean']) for r in good]
        least=[r for r in rr if float(r['nrmse_mean'])==min(float(x['nrmse_mean']) for x in rr)]
        gp.append(dict(condition_group=g,dataset=rr[0]['dataset'],dataset_name=rr[0]['dataset_name'],
            metric=rr[0]['task_metric'],unit=rr[0]['loss_unit'],function=rr[0]['payload_mode'],
            methods=[r['method'] for r in rr],observed=len(rr),comparison_function_met=len(good),
            function_met_methods=[r['method'] for r in good],
            minimum_nrmse_methods=[r['method'] for r in least],
            minimum_nrmse_has_function_met=any(usable_for_comparison(r) for r in least),
            exactly_unchanged_methods=[r['method'] for r in good if all(float(v)==0 for v in json.loads(r['loss_values']))],
            signed_mean_change_min=min(losses) if losses else '',signed_mean_change_max=max(losses) if losses else '',
            signed_mean_change_spread=max(losses)-min(losses) if losses else '',
            conditions=json.loads(rr[0]['conditions']),
            source_records=[p for r in rr for p in json.loads(r['source_records'])]))
        message = [r for r in rr if r['payload_mode']=='provided_payload']
        for a,b in combinations(sorted(message,key=lambda r:r['method']),2):
            nr_a,nr_b = float(a['nrmse_mean']),float(b['nrmse_mean'])
            la,lb = float(a['loss_mean']),float(b['loss_mean'])
            # Mean of absolute per-credential changes, NOT abs(mean signed change).
            aa = st.mean(abs(float(x)) for x in json.loads(a['loss_values']))
            ab = st.mean(abs(float(x)) for x in json.loads(b['loss_values']))
            pair_rows.append(dict(condition_group=g,dataset=a['dataset'],metric=a['task_metric'],unit=a['loss_unit'],
                method_a=a['method'],method_b=b['method'],both_function_met=usable_for_comparison(a) and usable_for_comparison(b),
                both_historical_checks=a['saved_correctness_all']=='True' and b['saved_correctness_all']=='True',
                nrmse_a=nr_a,nrmse_b=nr_b,signed_change_a=la,signed_change_b=lb,
                absolute_change_a=aa,absolute_change_b=ab,
                signed_order_opposes_nrmse=(nr_a-nr_b)*(la-lb)<0,
                preservation_order_opposes_nrmse=(nr_a-nr_b)*(aa-ab)<0,
                task_signed_gap=abs(la-lb),task_absolute_change_gap=abs(aa-ab),
                ber_max_a=a['ber_max'],ber_max_b=b['ber_max'],
                scope='overlapping descriptive pairs, no significance or independent-sample interpretation'))
    assert len(pair_rows)==1489
    save('experiment2_condition_groups.csv', gp)
    save('experiment2_message_pairs.csv', pair_rows)
    proxy = []
    for metric in sorted({r['metric'] for r in pair_rows}):
        rr=[r for r in pair_rows if r['metric']==metric and r['both_function_met'] and r['nrmse_a']!=r['nrmse_b']]
        opp=[r for r in rr if r['signed_order_opposes_nrmse']]
        absopp=[r for r in rr if r['preservation_order_opposes_nrmse']]
        proxy.append(dict(metric=metric,unit=rr[0]['unit'] if rr else '',eligible_pairs=len(rr),
            signed_opposite=len(opp),signed_datasets=sorted({r['dataset'] for r in opp}),
            maximum_signed_opposite_gap=max((r['task_signed_gap'] for r in opp),default=0),
            preservation_opposite=len(absopp),preservation_datasets=sorted({r['dataset'] for r in absopp}),
            maximum_preservation_opposite_gap=max((r['task_absolute_change_gap'] for r in absopp),default=0),
            signed_opposite_historical_checks=sum(r['both_historical_checks'] for r in opp),
            note='no practical-effect cutoff; numeric order only; overlapping pairs'))
    save('experiment2_metric_order_comparison.csv',proxy)
    patterns=[]
    for a,b,metric in sorted({(r['method_a'],r['method_b'],r['metric']) for r in pair_rows}):
        rr=[r for r in pair_rows if (r['method_a'],r['method_b'],r['metric'])==(a,b,metric)]
        good=[r for r in rr if r['both_function_met']]
        def subset(predicate):return sorted({r['dataset'] for r in good if predicate(r)})
        patterns.append(dict(method_a=a,method_b=b,metric=metric,observed_datasets=sorted({r['dataset'] for r in rr}),
            function_met_datasets=sorted({r['dataset'] for r in good}),
            a_lower_nrmse=subset(lambda r:r['nrmse_a']<r['nrmse_b']),
            a_lower_absolute_task_change=subset(lambda r:r['absolute_change_a']<r['absolute_change_b']),
            a_higher_absolute_task_change=subset(lambda r:r['absolute_change_a']>r['absolute_change_b']),
            equal_absolute_task_change=subset(lambda r:r['absolute_change_a']==r['absolute_change_b']),
            signed_a_minus_b_min=min((r['signed_change_a']-r['signed_change_b'] for r in good),default=None),
            signed_a_minus_b_max=max((r['signed_change_a']-r['signed_change_b'] for r in good),default=None),
            interpretation='per-metric paired observations within each dataset; parameters and conditions vary across datasets; no pooled score'))
    save('experiment2_cross_dataset_patterns.csv',patterns)
    # Scientific outputs retain exact provenance and independent scopes; no automatic rank.
    for r in science:
        original=lookup[(r['dataset'],r['method'])]
        same_sources=set(json.loads(r['source_records'])).issubset(set(json.loads(original['source_records'])))
        r['joined_to_primary']=r['exact_primary_record_match']=='True' and same_sources
        r['primary_condition_group']=original['condition_group'] if r['joined_to_primary'] else ''
        r['primary_function_met']=usable_for_comparison(original) if r['joined_to_primary'] else ''
        r['comparison_limit']='same metric/scope/reference required; touched subset varies by method; numeric values alone do not prove same positions'
    save('experiment2_scientific_conditions.csv',science)

    # Experiment three: keep preattack BER and receiver conditions on every curve point.
    attack_map={}
    for r in attacks:
        b=[x for x in baseline if x['method']==r['method']]
        r['preattack_ber_mean']=st.mean(float(x['ber']) for x in b if x['ber']) if any(x['ber'] for x in b) else ''
        r['information_bits']=sorted({x['information_bits'] for x in b})
        r['coded_bits']=sorted({x['coded_bits'] for x in b})
        r['side_bytes']=[int(x['side_bytes']) for x in b]
        r['parameters']=[json.loads(x['parameters']) if x['parameters'].strip() else {'registration':'not available in saved baseline table'} for x in b]
        r['reference_access']=lookup[('D24',r['method'])]['reference_access']
        r['observed_ber_position']=''
        if r['ber_mean']:
            peers=[x for x in attacks if x['attack']==r['attack'] and x['level']==r['level'] and x['ber_mean']]
            r['observed_ber_position']=1+sum(float(x['ber_mean'])<float(r['ber_mean']) for x in peers)
        r['position_limit']='same Forest protocol only; baseline BER, coded bits, credentials and side information differ; not equal-resource rank'
        attack_map[(r['method'],r['attack'],r['level'])]=r
    save('experiment3_attack_conditions.csv',attacks)
    changes=[]
    # Names of attacks are read from saved protocol rather than assumed aliases.
    actual_ops=sorted({r['attack'] for r in attacks if r['attack']!='multifaceted'})
    assert len(actual_ops)==4,actual_ops
    for op1,op2 in combinations(actual_ops,2):
        for level in ['10','30','50','70','90']:
            mm=sorted({r['method'] for r in attacks if r['attack']==op1 and r['level']==level and r['ber_mean']}
                      &{r['method'] for r in attacks if r['attack']==op2 and r['level']==level and r['ber_mean']})
            for a,b in combinations(mm,2):
                vals=[float(attack_map[(m,op,level)]['ber_mean']) for op in [op1,op2] for m in [a,b]]
                da,db=vals[0]-vals[1],vals[2]-vals[3]
                changes.append(dict(method_a=a,method_b=b,attack_a=op1,attack_b=op2,level=level,
                    a_ber_attack_a=vals[0],b_ber_attack_a=vals[1],a_ber_attack_b=vals[2],b_ber_attack_b=vals[3],
                    reversed=da*db<0,first_gap_pp=100*da,second_gap_pp=100*db,
                    comparison_scope='observed mean order across operations; shared methods/data; not independent evidence count'))
    save('experiment3_operation_order.csv',changes)
    par=[]
    for m,p1,p2 in [('QIM','2','10'),('ATBaM-adapted','1','4')]:
        for stage in ['validation_A','validation_B']:
            for op in ['delete','update']:
                for level in ['10','30','50','70','90']:
                    a=next((r for r in parameters if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,p1,stage,op,level)),None)
                    b=next((r for r in parameters if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,p2,stage,op,level)),None)
                    if not a or not b:continue
                    par.append(dict(method=m,stage=stage,attack=op,level=level,parameter_a=p1,parameter_b=p2,
                        ber_a=a['ber_mean'],ber_b=b['ber_mean'],f1_loss_a=a['task_loss_pp_mean'],f1_loss_b=b['task_loss_pp_mean'],
                        ber_a_minus_b_pp=100*(float(a['ber_mean'])-float(b['ber_mean'])),
                        f1_loss_a_minus_b_pp=float(a['task_loss_pp_mean'])-float(b['task_loss_pp_mean']),
                        task_reference='same operation applied to clean input; not un-attacked clean input'))
    save('experiment3_parameter_pairs.csv',par)

    summary=dict(date='2026-11-02',methods=len(audit),datasets=22,registered=len(all_rows),primary=len(primary),
        multi_condition_groups=len(multi),multi_group_configurations=sum(map(len,multi.values())),
        message_groups=sum(r['function']=='provided_payload' for r in gp),
        message_groups_with_candidate=sum(r['function']=='provided_payload' and r['comparison_function_met']>0 for r in gp),
        minimum_nrmse_changes_candidate=sum(r['function']=='provided_payload' and r['comparison_function_met']>0 and not r['minimum_nrmse_has_function_met'] for r in gp),
        function_met_primary=sum(usable_for_comparison(r) for r in primary),
        complete_message_and_native_and_constraints=sum(usable_for_comparison(r) and r['payload_mode']=='provided_payload' for r in primary),
        message_pairs=len(pair_rows),function_met_pairs=sum(r['both_function_met'] for r in pair_rows),
        cost_conditions=len(costs),cost_group_sizes=len({r['comparable_cost_group'] for r in costs}),
        science_outputs=len(science),science_joined=sum(r['joined_to_primary'] for r in science),
        attack_points=len(attacks),attack_operation_comparisons=len(changes),
        attack_order_reversals=sum(r['reversed'] for r in changes),parameter_pairs=len(par),cross_dataset_patterns=len(patterns),
        new_embedding=0,new_detection=0,new_training=0,new_attacks=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    render(locals())
    (OUT/'source_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def render(v):
    primary=v['primary']; gp=v['gp']; pairs=v['pair_rows']; summary=v['summary']
    outlink='../reports/rp1_conditional_analysis_v1/'
    text='''# RP1第二步交付：三个核心实验的条件分析

日期：2026-11-02。目的：从整体结果解释方法表现成立的条件，为后续两个用户视角的选择表准备依据。本报告尚不发布推荐名单。

本轮只读取既有结果，重新计算分组差值与观测次序；没有新增嵌入、检测、模型训练或攻击。使用学术研究技能的统计解释与复核流程。分析属于已知结果后的探索性比较，不是预注册验证。

## 1. 交付范围与阅读规则

'''
    text+=table(['交付','覆盖','解释范围'],[
        ['实验一条件表','40项实现、22个数据集、880个登记组合；231项成本配置','修改数据与零水印分开；缺测与失败分开；成本组内比较'],
        ['实验二条件表',f"76个多方法组、459个配置、{summary['message_pairs']}项消息方法两两对照；584条科学输出汇总",'控制输入、任务与功能条件；保留失败、并列、微小变化；科学指标不合成总分'],
        ['实验三条件表',f"300个攻击曲线点；{summary['parameter_pairs']}项同输入参数对照",'正式Forest协议与A/B参数实验分开；零水印不开展鲁棒性评价'],
        ['条件性结论与补证清单','见第5、6节','每条结论都有范围、反例及不支持的推论；仅为更强主张补证']])
    text+='''本报告区分两种任务比较：**性能变化**用有符号F1下降或相对RMSE增加；**结果保持**用每份凭据变化的绝对值，再求均值。性能提高并不等于结果更接近无水印对照。这两种比较均不使用人为可用性阈值。

消息型配置进入“完整功能下的用途对照”，需原生正凭据核验、字段与预算检查满足，且保存消息BER均为0；非独立消息型按其原生规则。这个条件只是本次比较功能要求，不是任意用途的标准或所有权可信保证。失败结果完整保留。三份凭据不是三个独立数据集，重复两两对照不作为独立样本；不进行显著性推断。

同组还可能有不同编码冗余、消息位模式、辅助文件和原生参数，所得是**当前配置的观测差异**，不是全部资源等价的算法排名。科学评价中的受影响位置集合可能随方法改变，不能只因列名相同就直接排名。

## 2. 实验一：兼容性与成本的条件分析主表

'''
    text+=table(['条件或问题','全范围结果／具体证据','解释程度','对后续选择的影响'],[
        ['输入与接口能否完成评价','748个有失真登记组合中639个已测，109个未测；未测含74个表示／接口候选、35个机制待核查','未测不是算法失败；已测也不代表恢复成功','先界定输入与实现适用范围'],
        ['核验通过是否等于完整恢复',f"639个已测组合中362个满足原生核验与约束；再按独立指定消息检查后，{summary['complete_message_and_native_and_constraints']}个消息配置满足完整功能条件",'ATBaM在22个输入满足原生规则，但仅14个完整恢复；功能要求改变候选范围','明确需要核验原生标记，还是完整指定消息；不将不同功能的原生分数合并'],
        ['只选最低数值误差是否会选错功能',f"54个消息多方法组中42组有完整功能候选；其中21组的最低NRMSE配置没有满足完整功能的候选",'若最低值并列，只有并列配置全部不满足才计入；不是所有低扰动方法都失败','省略恢复条件会实质改变候选，不能仅按失真排序'],
        ['预算限制是否保持编码','Forest HGW／NSHGW／SCPW A/B原生与舍入BER为0；预算处理后17.19%—34.38%','分阶段证据定位当前适配；QIM同样被预算处理仍BER=0，是反例','将预算内编码保持作为适配条件，不能仅记录最终数值误差'],
        ['辅助信息和恢复范围','HGW／NSHGW与QIM在22个输入有共同条件对照；同时完整恢复的配对子集分别10、14个','低扰动与低修改比例、更大辅助文件同时存在，尚不是单因素因果','比较扰动时同时说明辅助信息、处理范围和恢复结果'],
        ['输入规模与实际工作量','33项方法有计时，230／231配置完成；同一功能分组在7档规模形成56个条件组','HGW处理数值上限16,384；64倍行数对应约1.48倍嵌入耗时，不能作为全量处理复杂度','按功能和规模比较核心调用时间，并报告处理上限'],
        ['嵌入与检测成本是否同向','65,536行下NSHGW嵌入约5,547.90 ms、检测约76.92 ms；Gort约4,914.70 ms和4,050.70 ms','两个阶段成本明显不同；没有函数级耗时分解，不猜测唯一算法原因','批量发布与频繁核验应分别看两个阶段，不合成任意加权总分'],
        ['零水印的输入不变与核验目标','6项、132组合；BC2009有8个编码退化；完整性核验与来源核验分别登记','不改数据并不等于特征无碰撞；历史已知问题保留，不新增负例或鲁棒性批次','按核验目标和登记范围分组，不把零扰动当作对修改数据方法的全面优势']])
    text+='''**成本明细：** 下表保留全部33项已计时方法及7项缺测。增长倍数对应各方法实际首末完成规模；Shehab从2,048行开始，其余从1,024行开始。时间是保存的核心调用计时中位数，初始化、辅助信息和处理量另见明细。成本测量不能借用主任务BER证明同配置成功。

'''
    costgroups={g:f'C{i+1:02d}' for i,g in enumerate(sorted({r['cost_group'] for r in v['cost_summary'] if r['cost_group']}))}
    access={'no_original_reference':'不访问原始数组','original_reference':'需要原始数组','original_equivalent_side_information':'需要原值等价辅助信息','four_private_original_center_vectors':'需要4个原始中心向量'}
    defs=[]
    for g,label in costgroups.items():
        r=next(x for x in v['costs'] if x['comparable_cost_group']==g)
        defs.append([label,'零水印' if r['kind']=='zero' else '修改数值',r['information_bits'],access.get(r['reference_access'],r['reference_access'])])
    text+=table(['成本组','方式','独立信息位','接收条件'],defs)
    text+='0独立信息位表示没有独立指定消息接口，不表示没有水印。组内仍保留实际处理量和原生编码差异；以下不同组分开解释。\n\n'
    text+=table(['方法','成本组','首→末行数','嵌入／注册ms（末档）','检测／核验ms（末档）','嵌入增长倍数'],
                [[r['method'],costgroups.get(r['cost_group'],'未测'),f"{r.get('first_rows')}→{r.get('last_rows')}" if r['cost_status']=='observed' else '未测',fmt(r.get('embed_or_register_ms')),fmt(r.get('detect_or_verify_ms')),fmt(r.get('embed_growth'))] for r in v['cost_summary']])
    text+=f"[全部方法功能与覆盖]({outlink}experiment1_method_summary.csv)；[880组合条件]({outlink}experiment1_all_conditions.csv)；[56个规模条件组的逐配置成本与观测次序]({outlink}experiment1_cost_conditions.csv)；[零水印条件]({outlink}experiment1_zero_conditions.csv)。\n\n"
    text+='''## 3. 实验二：用途影响的条件分析主表

### 3.1 全部共同条件组都纳入，而非只选择失败案例

下表按数据集展示其多方法条件组的覆盖。不同组之间不计算总排名。“功能满足配置”采用第1节规则；“全部重复任务分数不变”是数值恰为0，不是可用性判定，也不保证逐条预测相同。最后一列只计算同组、消息完整恢复且核验与约束满足的两两对照。

'''
    dtable=[]
    for ds in sorted({r['dataset'] for r in gp}):
        gg=[r for r in gp if r['dataset']==ds]
        pp=[r for r in pairs if r['dataset']==ds and r['both_function_met']]
        dtable.append([ds+' '+gg[0]['dataset_name'],len(gg),sum(r['observed'] for r in gg),sum(r['comparison_function_met'] for r in gg),sum(len(r['exactly_unchanged_methods']) for r in gg),len(pp)])
    text+=table(['数据集','多方法组','配置数','功能满足配置','全部重复主任务分数不变','消息用途对照数'],dtable)
    text+='''每组的逐方法结果、参数与评分范围见[第一步完整逐配置表](../reports/rp1_overall_comparison_v1/experiment2_method_results.md)；本轮[76组条件表](../reports/rp1_conditional_analysis_v1/experiment2_condition_groups.csv)保留全组成员和支持范围。分组统计未覆盖的单方法条件组仍在第一步639项结果中，不能虚构同条件竞争者。

### 3.2 数值误差排序能否替代任务排序？

对所有满足功能条件的消息方法对照，逐组计算NRMSE与任务的相对次序。以下不设10%等差异筛选界限；数值略有差异也会被登记，所以必须同时看最大差值和具体数据，不能把计数当成普遍严重损害。

'''
    units={'macro_f1':'F1百分点','rmse':'相对RMSE增幅的百分点','mhw_membership_change_fraction':'成员变化比例','slope_change_rmse_degrees':'度'}
    text+=table(['指标','可比较对照','性能／输出变化次序与NRMSE相反','最大差值（原变化单位）','绝对变化保持次序与NRMSE相反','最大绝对变化差'],
                [[r['metric'],r['eligible_pairs'],r['signed_opposite'],fmt(r['maximum_signed_opposite_gap'])+' '+units[r['metric']],r['preservation_opposite'],fmt(r['maximum_preservation_opposite_gap'])+' '+units[r['metric']]] for r in v['proxy']])
    text+='''“次序相反”指NRMSE较低的一方在另一指标上数值更差；这些是共享数据、方法的重叠对照，不是独立重复。性能侧的负变化是得分改善，保持侧则将改善也计为偏离。两类结果分开才能避免“改善越多等于原结果保持越好”的误读。

具体而言，分类209项对照中，性能次序反向37项，绝对变化保持次序反向4项；后者只涉及PTB-XL，最大绝对变化差约0.05613个F1百分点。回归253项对照中，相应为108项与44项，最大绝对变化差约0.01353个相对RMSE增幅百分点。因此“较低数值误差未必保持任务”不能主要靠水印后得分偶然改善来论证；两种口径得出的范围确实不同。

**当前解释：** NRMSE不能唯一决定指定用途输出；但多数反向差异较小。不能据此写成“小扰动普遍严重损害任务”。已有DEM共同3,844个位置的对照提供更具体例子：Gort的NRMSE约0.002399低于GAHSW的0.002677，坡度变化RMSE却约0.803095°高于0.701452°。坡度计算依赖邻域差分；尚未隔离两方法空间修改模式的唯一作用。

**反例：** Hydraulic中HGW、NSHGW相对默认QIM同时具有更低NRMSE与更小F1下降。数值误差仍可用于筛选，不能替代具体任务。

### 3.3 科学计算的条件检查

下表覆盖12个数据集已有科学输出。精确关联仅表示来源可对应主任务记录，不自动证明各方法使用共同评分位置；未精确关联的旧汇总保留其数值，但不继承主任务的水印功能结果，也不用于联合推荐。

'''
    science=v['science']; sci=[]
    for ds in sorted({r['dataset'] for r in science}):
        rr=[r for r in science if r['dataset']==ds]
        name=next(r['dataset_name'] for r in primary if r['dataset']==ds)
        sci.append([ds+' '+name,len({r['method'] for r in rr}),len(rr),sum(r['joined_to_primary'] for r in rr),', '.join(sorted({r['metric'] for r in rr})), '包含处理范围／受影响子集，须核对共同位置' if any('support' in r['scope'] or 'touched' in r['scope'] for r in rr) else '须核对对照定义与评分范围'])
    text+=table(['数据集','所选输出覆盖方法','输出汇总行','精确关联主任务行','所选输出','比较限制'],sci)
    text+='''这里统计的是第一步选定的代表输出，不等于该数据集全部科学评价覆盖；例如CAMELS其他方法有历史科学汇总，但所选均值／累计列仍缺可关联数值。完整科学覆盖仍为358个方法—数据集组合。

**已支持的条件解释：** OISST中相同MHW成员结果不能保证事件类别和DHW相同；PTB-XL、HAR、RNA-Seq的任务分数保持不能替代波形、频谱或表达排序评价。它们说明评价输出不同，不证明科学任务整体比机器学习任务更敏感。

**参数反例：** Hydraulic代表输入A中QIM强度10与2均BER=0，但F1下降分别9.5与0个百分点；B中均为0。这支持参数影响用途比较，不支持低强度在所有输入上更优。与历史主表输入不同，不合并均值。

逐字段统计量的22份原始明细仍缺失，不能形成可信的全方法统计量条件排名；544条重新训练、异常检测、聚类等补充证据仍按原模型、输入和任务单独保存。本轮不把它们混入固定模型比较。\n\n'''
    text+=f"[全部1,489项消息对照]({outlink}experiment2_message_pairs.csv)；[指标次序比较]({outlink}experiment2_metric_order_comparison.csv)；[逐方法对的跨数据集支持与反例]({outlink}experiment2_cross_dataset_patterns.csv)；[584条科学输出的关联条件]({outlink}experiment2_scientific_conditions.csv)。\n\n"
    text+='''## 4. 实验三：鲁棒性与参数的条件分析主表

### 4.1 所有正式曲线的条件都保留

当前正式鲁棒性只覆盖Forest固定512行、10个数值字段；14项方法入选，13项有独立消息BER。不同方法原生编码、辅助信息、入选凭据数及攻击前BER不同。下表是同一协议的观测比较，不是全部资源等价排名。未支持删除的方法不填成BER=100%或0。

'''
    bb=v['baseline']; aa=v['attacks']; names=sorted({r['method'] for r in aa})
    attack_labels=[('delete','删除'),('update','更新'),('replace','替换'),('zero','置零')]
    actual=v['actual_ops']
    # Actual saved names are asserted here to prevent silently empty columns.
    attack_labels=[(x,{'delete':'删除','update':'更新','replace':'替换','replacement':'替换','zero':'置零','zero_out':'置零'}.get(x,x)) for x in actual]
    body=[]
    for m in names:
        br=[r for r in bb if r['method']==m]; ar=[r for r in aa if r['method']==m]
        vals=[]
        for op,_ in attack_labels:
            rr=next((r for r in ar if r['attack']==op and r['level']=='50'),None)
            vals.append(fmt(100*float(rr['ber_mean'])) if rr and rr['ber_mean'] else '原生分数' if rr else '不支持')
        body.append([m,span([r['ber'] for r in br],100),','.join(sorted({r['coded_bits'] for r in br})),span([r['side_bytes'] for r in br])]+vals)
    text+=table(['方法','攻击前BER%','编码位','辅助文件B']+[label+'50% BER%' for _,label in attack_labels],body)
    text+='''AK按自身原生分数评价，不与BER混排；零水印不进入本项目鲁棒性比较。表中的原生编码未标准化不是0编码位。辅助文件大小不包含全部接收端资料。部分新增方法的历史攻击前表没有参数字段，逐点条件表明确标为未登记，不能把它们认定为参数条件已经完全核实。

### 4.2 方法次序是否随操作改变？

对四种单攻击的全部共同方法、五档相同强度进行两两次序检查；不将复合攻击与相同百分比的单攻击比较，也不跨缺失曲线补值。

'''
    reversals=v['changes']; rt=[]
    for op1,op2 in combinations(actual,2):
        rr=[r for r in reversals if r['attack_a']==op1 and r['attack_b']==op2]
        rev=[r for r in rr if r['reversed']]
        rt.append([op1+'／'+op2,len(rr),len(rev),len({(r['method_a'],r['method_b']) for r in rev}),', '.join(sorted({r['level'] for r in rev},key=int)) or '无'])
    text+=table(['操作对比','方法对×强度比较数','观测次序反转数','涉及方法对数','出现反转的强度%'],rt)
    text+='''这些计数只是全曲线的检查范围，不能视为独立支持次数。小数值差异、重叠攻击分布和入选凭据差异都可能影响均值顺序；没有宣称反转具有统计显著性。

清楚的例子是QIM与ATBaM：50%删除下BER约50.54%与4.06%，更新下约6.42%与14.30%，相对次序反转。已有A/B记录操作诊断显示QIM/2对重排敏感、ATBaM/1对ID重写敏感，反向操作分别保持BER=0。这提供了对应关系这一条件的解释，但不是正式曲线全部差异的唯一原因。

### 4.3 同输入参数对照是否揭示代价？

参数结果来自独立的Forest A/B批次，不与正式曲线合并。下表将现有所有参数配对列出，任务变化以施加相同操作的无水印输入为对照。BER差与F1下降差均为“前一参数减后一参数”；负值仅表示该指标数值更低。

'''
    text+=table(['方法','输入','操作／强度%','参数对','BER差（百分点）','F1下降差（百分点）'],
                [[r['method'],r['stage'],r['attack']+'/'+r['level'],r['parameter_a']+' vs '+r['parameter_b'],fmt(r['ber_a_minus_b_pp']),fmt(r['f1_loss_a_minus_b_pp'])] for r in v['par']])
    text+='''ATBaM间隔4在攻击前已有14.06%—15.63% BER，间隔1为0；间隔4降低了NRMSE，却付出消息恢复代价。QIM强度2在已测更新操作下没有表现出比10更高的BER，但删除下两者都可能高误码。因此既有实验不支持“更强扰动必然更鲁棒”，也不支持“所有参数调整都存在一升一降的权衡”。

原生辅助信息需求和处理操作比抽象的“鲁棒性总分”更直接。保留顺序、保留ID、需要原始参考等条件应进入下一阶段的场景描述，但本轮不将局部诊断外推为普遍推荐。

'''
    text+=f"[全部300个曲线点及条件]({outlink}experiment3_attack_conditions.csv)；[所有操作次序对照]({outlink}experiment3_operation_order.csv)；[同输入参数对照]({outlink}experiment3_parameter_pairs.csv)。\n\n"
    claims_and_gaps(v,text)


def claims_and_gaps(v,text):
    claims=[
        dict(id='C1',experiment='一／二',finding='功能要求会改变用途比较的候选范围；任务保持不等于消息恢复成功',support='54个消息组中42组有完整功能候选，其中21组的最低NRMSE配置不满足完整功能；失败和并列均保留',counterexample='Hydraulic部分方法既完整恢复也保持F1；不能因失败案例否定所有低扰动结果',strength='全范围描述＋局部阶段诊断',boundary='原生核验与完整消息不是同一要求；不保证可信所有权',implication='先明确功能要求再比较用途；失败不凭低扰动获得推荐',sources=['experiment1_all_conditions.csv','experiment2_condition_groups.csv']),
        dict(id='C2',experiment='一',finding='较低耗时必须结合实际处理量与阶段解释',support='231项成本配置、56个规模条件组；HGW处理上限；NSHGW嵌入与检测成本不同',counterexample='AK、ATBaM等随规模接近同比增长；不是所有方法都因处理上限而曲线平缓',strength='观测扩展性＋保存处理诊断',boundary='尚无全部方法函数级耗时解释；未用相同用途成品测所有成本',implication='不同阶段和工作量分别比较，不能仅按总耗时选方法',sources=['experiment1_cost_conditions.csv']),
        dict(id='C3',experiment='二',finding='性能优劣与结果保持的排序不同；数值误差仍不能唯一替代用途指标',support='分类209项对照：性能次序反向37项、保持次序反向4项；回归253项：108与44项；DEM共同位置有反向次序',counterexample='Hydraulic中低NRMSE与低F1下降同向；多数反向差异很小',strength='全范围分口径描述＋共同评分位置对照',boundary='不证明科学任务普遍更敏感，不把相关性解释为具体空间模式的唯一作用',implication='先区分性能要求与原结果保持要求，避免以微小改善宣称保持更好',sources=['experiment2_metric_order_comparison.csv','experiment2_scientific_conditions.csv']),
        dict(id='C4',experiment='三',finding='方法的相对恢复表现随操作改变，接收端对应关系是已有证据支持的条件之一',support='四种单攻击、五档强度全曲线检查；QIM／ATBaM50%删除与更新次序反转；重排／ID对照',counterexample='QIM对仅重写ID保持，ATBaM对保留ID重排保持；不是任意操作都导致失败',strength='系统曲线描述＋局部受控操作',boundary='编码、消息、凭据数及攻击前BER不同；局部诊断不能唯一解释全部曲线',implication='按实际数据处理类型比较，不计算攻击混合总名次',sources=['experiment3_attack_conditions.csv','experiment3_operation_order.csv']),
        dict(id='C5',experiment='二／三',finding='方法选择需要保留参数条件；不存在由当前证据支持的普遍单调权衡',support='Hydraulic QIM A强度10→2，F1下降9.5→0且BER保持0；Forest所有现有参数对照',counterexample='Hydraulic B两强度均无下降；ATBaM增大间隔减小扰动却提高攻击前误码',strength='同输入参数对照',boundary='只有代表方法和有限参数；Hydraulic收益不能借用Forest鲁棒性证明联合最优',implication='比较方法及参数配置，收益与代价均允许不存在或因条件改变',sources=['experiment3_parameter_pairs.csv'])]
    save('conditional_findings.csv',claims)
    gaps=[
        dict(priority='P0',claim='C1',question='若要把当前预算失败方法列入特定数据候选，原生参数是否能在预算内保持编码？',trigger='准备推荐Forest HGW／NSHGW／SCPW之一，而非仅解释失败',existing='阶段BER、预算修改量、A/B成品已在',minimum='先核查原生参数与预算映射；仅有明确可行配置时补该配置的嵌入与核验',changes_selection='可从当前失败转为候选；也可能确认当前预算边界',action='有条件补实验，本轮不自动运行'),
        dict(priority='P0',claim='C2/C5',question='准备联合比较的用途、成本和鲁棒性是否属于同一配置？',trigger='第三步准备声称某配置同时具有用途与保护优势',existing='各记录输入、参数与来源已保存',minimum='逐候选先匹配输入、参数与功能；不匹配时分开报告，只有联合结论必需才补缺项',changes_selection='防止把不同配置的单项最佳拼成推荐',action='先查现有记录，不重做全方法实验'),
        dict(priority='P1',claim='C3',question='科学指标是否使用共同评分位置和相同对照？',trigger='把旧科学汇总用于具体方法间的联合排序',existing='584项选定输出已有来源与范围；部分不能精确关联',minimum='优先核对来源和位置；必要时读取现有成品，仅重算待比较指标',changes_selection='区分方法差异与评分分母差异',action='仅针对拟比较项补算'),
        dict(priority='P1',claim='C3',question='逐字段统计量是否需要承担第三步方法选择依据？',trigger='选择场景要求均值或方差保持',existing='22份统计量压缩明细缺失，原水印成品优先复用',minimum='仅在明确指标和候选范围后补算对应均值／方差，不新增嵌入',changes_selection='可恢复统计量保持维度的证据',action='按用途需要补，不阻断其他已支持结论'),
        dict(priority='P1',claim='C4/C5',question='是否准备将固定输入上的次序推广到新数据或更多参数？',trigger='准备使用通常更优、推荐默认参数等推广措辞',existing='已有部分A/B输入及固定模型结果',minimum='先使用现有独立输入验证；只有结论仍需扩大时才选少量输入或参数',changes_selection='检验推荐是否稳定而非固定输入偶然结果',action='不默认扩展鲁棒性数据集'),
        dict(priority='暂不补',claim='C2/C3/C4',question='是否需要解释所有耗时差异、完成所有缺测和跨领域鲁棒性？',trigger='当前阶段没有此项主张',existing='缺口与覆盖已公开',minimum='保留限制，不用大规模补跑替代分析',changes_selection='对现阶段有边界的结论不构成必要证据',action='不运行')]
    save('necessary_evidence_gaps.csv',gaps)
    text+='## 5. 条件性结论：与选择有关，但尚不是推荐名单\n\n'
    text+=table(['编号／实验','条件性结论','证据及解释程度','反例与边界','影响哪项选择'],
                [[r['id']+'／'+r['experiment'],r['finding'],r['support']+'；'+r['strength'],r['counterexample']+'；'+r['boundary'],r['implication']] for r in claims])
    text+='''这五条是围绕三个主实验组织的候选结论，不是五个独立新实验，也不是算法普遍定理。数据所有者侧重C1、C2、C4及参数条件；数据使用者侧重C3、C5，同时保留水印功能状态。具体方法建议留到第三步按场景生成。

## 6. 只补会改变选择的证据

'''
    text+=table(['优先级／对应结论','问题及触发条件','最小补证动作','为什么影响选择'],
                [[r['priority']+'／'+r['claim'],r['question']+' '+r['trigger'],r['minimum'],r['changes_selection']] for r in gaps])
    text+='''## 7. 第二步完成情况与第三步入口

本轮完成的是现有范围的系统比较：全部多方法条件组、全部成本配置、全部正式攻击点及现有参数对照都有对应表，失败、并列、未评价与无法精确关联的科学汇总均保留；条件性结论明确区分描述、关联和受控诊断。尚未完成的证据没有改写为已验证。

可以进入第三步，但只使用上述证据支持的条件：数据所有者表侧重兼容性、成本与预期处理下的恢复；数据使用者表侧重指定用途结果，同时标出水印是否完成功能。无同配置联合证据的项目分开报告，不能成为“全面领先”的推荐。

本轮不要求用户提供通用可用性阈值。第三步可以提供条件性候选与实际代价；若用户要求自动做唯一选择，才需要明确其成本、用途容差和数据处理优先级。

[本轮全部数据及复算说明](../reports/rp1_conditional_analysis_v1/README.md)；[第一步整体报告](RP1_Three_Core_Experiments_Overall_Analysis.md)；[前期局部诊断](RP1_Condition_Explanation_Analysis.md)。本报告作为第二步的统一阅读入口。
'''
    detailed = ROOT/'docs/RP1_Three_Core_Experiments_Conditional_Analysis_Details.md'
    detailed.write_text(text.replace('# RP1第二步交付：三个核心实验的条件分析', '# RP1第二步：详细数据与计算说明', 1))
    DOC.write_text('''# RP1：三个主实验的结果与解释

更新：2026-11-02。本次只简化报告表达，实验数据和计算结果不变。

## 一、三个实验分别告诉我们什么？

| 实验 | 比较内容 | 目前看到的主要结果 |
|---|---|---|
| **实验一：兼容性与计算成本** | 能否嵌入和恢复水印？嵌入、检测分别需要多久？ | 部分方法的数据改动很小，但消息恢复有错误；耗时较低的实现，可能只对部分数值执行嵌入 |
| **实验二：数据用途影响** | 水印前后，任务得分和科学计算结果改变多少？ | 有些方法几乎不改变任务得分，有些配置影响较大；数值误差较小，不保证科学计算误差也较小 |
| **实验三：鲁棒性与参数** | 删除、更新数据后，消息还能恢复多少？调整参数后有什么变化？ | 方法之间的先后次序随操作改变；调低强度有时可以减少任务影响，同时保持消息恢复 |

这里的“方法配置”就是**方法名称＋参数设置**。同一种方法换了参数，结果可能不同。

## 二、五条观察，用实际结果说明

### 1. 数据改动小，还要检查水印能否恢复

Forest CoverType的两份代表输入中，NSHGW嵌入后消息BER为0；随后将超出允许幅度的数值修改限制回来，BER变为32.81%。BER是消息错误位所占比例，越低越好。

**这说明：限制数据改动的步骤，可能破坏已经嵌入的水印。选择时要检查最终保存数据的恢复结果。** 这个原因针对当前适配实现；在Hydraulic的代表输入中，NSHGW能够完整恢复消息。

### 2. 比较速度，要同时看实际处理了多少数据

HGW的输入行数扩大64倍，嵌入时间只增加约1.48倍。但该实现最多选择16,384个数值参与嵌入。比较时间时，也要列出实际参与嵌入的数值数量。

另外，在65,536行实验中，NSHGW嵌入约5.55秒，检测约0.077秒。**嵌入速度与检测速度应分别比较。** 这些是当前实现的测量结果，不是算法复杂度证明。

### 3. 数值误差小，不保证具体任务的误差也小

DEM高程数据中，在相同3,844个位置上计算坡度：

| 方法 | 高程数值NRMSE，越低越好 | 坡度变化RMSE，越低越好 |
|---|---|---|
| Gort2017 | 0.00240 | 0.803° |
| GAHSW | 0.00268 | 0.701° |

Gort的高程数值误差更小，但GAHSW的坡度结果变化更小。两项配置都完整恢复消息。

**如果用户需要计算坡度，就要比较坡度结果，不能只按高程NRMSE选择。** 坡度涉及相邻网格的差分，整体数值误差不能唯一决定差分误差。当前数据不能据此判定哪种结果“不可用”。

对于机器学习任务，也要分清“得分提高”和“结果保持不变”。例如F1提高了，只能说明这次得分更高，不能据此说原任务结果保持得更好。很多已测方法的任务得分差异很小，不宜强行推荐先后。

### 4. 删除数据和更新数据，可能需要不同的方法

Forest CoverType正式实验中，攻击强度为50%：

| 操作 | QIM消息BER | ATBaM消息BER | 本次误码更低的方法 |
|---|---|---|---|
| 删除记录 | 50.54% | 4.06% | ATBaM |
| 更新记录 | 6.42% | 14.30% | QIM |

**用户预计会遇到什么操作，就重点比较该操作下的BER。** 这些配置的编码冗余、入选重复和攻击前误码不同；攻击前QIM平均BER约0.52%，ATBaM为0。因此，上表描述当前配置的表现，不能推出算法的总体排名。

### 5. 默认参数表现差，不代表该方法调参后仍然差

Hydraulic代表输入A中：

| QIM强度参数 | 无水印F1 | 水印后F1 | 消息BER |
|---|---|---|---|
| 10 | 1.000 | 0.905 | 0 |
| 2 | 1.000 | 1.000 | 0 |

将强度从10降到2，任务得分恢复到无水印水平，消息仍完整恢复。另一份输入B中，两种强度的F1本来就都没有下降。

**因此，应比较“方法＋参数”，避免仅凭一个默认参数排除方法。** 这还没有证明强度2在所有数据和攻击下都更好。

## 三、这些结果怎样用于下一步？

| 使用者 | 下一步需要看的表 |
|---|---|
| **数据所有者** | 方法及参数、能否完成所需水印功能、嵌入与检测耗时、预计的数据处理操作下的BER，同时列出任务影响 |
| **数据使用者** | 数据集与任务、方法及参数、无水印结果、水印后结果、变化量，同时注明水印恢复结果 |

当前已经有依据比较具体方法及参数，但还不能给出所有数据通用的最佳方法。推荐时，先核对用途、成本、鲁棒性结果是否来自同一方法配置；缺少某项就明确标出。

本轮没有新增实验。[详细数据与计算说明](RP1_Three_Core_Experiments_Conditional_Analysis_Details.md)保留全部比较范围、反例和必要补证清单；[原始结果与派生表](../reports/rp1_conditional_analysis_v1/README.md)用于复核。
''')
    (OUT/'README.md').write_text('''# 第二步：条件分析数据

[直接阅读统一交付](../../docs/RP1_Three_Core_Experiments_Conditional_Analysis.md)。数据仅由既有结果派生；来源哈希见source_manifest.json，计算定义见脚本。

- experiment1：880组合、40方法、6项零水印、231成本配置。
- experiment2：76个共同条件组、1,489项消息对照、性能与绝对变化分列、584项科学输出范围。
- experiment3：300个正式攻击点、全部单攻击操作次序对照、同输入参数对照。
- conditional_findings.csv：条件性结论及反例；necessary_evidence_gaps.csv：按主张触发的必要补证。

复算命令：`.venv/bin/python scripts/rp1/conditional_analysis_v1.py`。核对命令：`.venv/bin/python scripts/rp1/verify_conditional_analysis_v1.py`。均不运行嵌入、检测、训练或攻击。

观测次序不是统计显著名次；相同功能组不表示原生冗余及实际工作量完全相同；两两对照共享数据，不作为独立重复。
''')


if __name__=='__main__':
    build()
