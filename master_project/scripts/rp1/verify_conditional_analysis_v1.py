"""Independent arithmetic and provenance checks for the stage-two deliverable."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import csv
import hashlib
import json
import math
import re
import statistics as st

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_conditional_analysis_v1'


def rows(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig')))
def result(p):return rows('reports/rp1_conditional_analysis_v1/'+p)
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)
def met(r):
    return r['native_accept_all']=='True' and r['constraints_all']=='True' and (r['payload_mode']!='provided_payload' or float(r['ber_max'])==0)


def main():
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    # Previous input report already checked raw task records. Confirm its source
    # chain still holds, and independently recheck this report's derived values.
    prior=json.loads((ROOT/'reports/rp1_overall_comparison_v1/source_manifest.json').read_text())
    for p,h in prior.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    original=rows('reports/rp1_overall_comparison_v1/all_combinations.csv')
    index={(r['dataset'],r['method']):r for r in original}
    comp=result('experiment1_all_conditions.csv');assert len(comp)==880
    for r in comp:
        source=index[(r['dataset'],r['method'])]
        for k,v in source.items():assert r[k]==v,(r['method'],k)
        if int(source['native_records']):assert (r['comparison_function_met']=='True')==met(source)
        else:assert r['comparison_function_met']==''
    primary=[r for r in original if int(r['native_records'])]
    groups=defaultdict(list)
    for r in primary:groups[r['condition_group']].append(r)
    multi={g:rr for g,rr in groups.items() if len(rr)>1}
    grouped=result('experiment2_condition_groups.csv');assert len(grouped)==len(multi)==76
    for r in grouped:
        rr=multi[r['condition_group']];good=[x for x in rr if met(x)]
        assert set(json.loads(r['methods']))=={x['method'] for x in rr}
        assert int(r['comparison_function_met'])==len(good)
        lowest=[x for x in rr if float(x['nrmse_mean'])==min(float(y['nrmse_mean']) for y in rr)]
        assert set(json.loads(r['minimum_nrmse_methods']))=={x['method'] for x in lowest}
        assert (r['minimum_nrmse_has_function_met']=='True')==any(met(x) for x in lowest)
        assert set(json.loads(r['exactly_unchanged_methods']))=={x['method'] for x in good if all(float(v)==0 for v in json.loads(x['loss_values']))}
        if good:
            close(r['signed_mean_change_min'],min(float(x['loss_mean']) for x in good))
            close(r['signed_mean_change_max'],max(float(x['loss_mean']) for x in good))
        else:assert r['signed_mean_change_min']==r['signed_mean_change_max']==''
    pairs=result('experiment2_message_pairs.csv')
    expected={(g,a['method'],b['method']) for g,rr in multi.items()
              for a,b in combinations(sorted([x for x in rr if x['payload_mode']=='provided_payload'],key=lambda x:x['method']),2)}
    assert len(pairs)==len(expected)==1489
    assert {(r['condition_group'],r['method_a'],r['method_b']) for r in pairs}==expected
    for r in pairs:
        a=index[(r['dataset'],r['method_a'])];b=index[(r['dataset'],r['method_b'])]
        assert (r['both_function_met']=='True')==(met(a) and met(b))
        for x,label in [(a,'a'),(b,'b')]:
            losses=json.loads(x['loss_values'])
            close(r['signed_change_'+label],st.mean(losses))
            close(r['absolute_change_'+label],st.mean(abs(v) for v in losses))
        nr=float(r['nrmse_a'])-float(r['nrmse_b'])
        assert (r['signed_order_opposes_nrmse']=='True')==(nr*(float(r['signed_change_a'])-float(r['signed_change_b']))<0)
        assert (r['preservation_order_opposes_nrmse']=='True')==(nr*(float(r['absolute_change_a'])-float(r['absolute_change_b']))<0)
    for r in result('experiment2_metric_order_comparison.csv'):
        rr=[x for x in pairs if x['metric']==r['metric'] and x['both_function_met']=='True' and float(x['nrmse_a'])!=float(x['nrmse_b'])]
        assert int(r['eligible_pairs'])==len(rr)
        for prefix,flag,gap in [('signed','signed_order_opposes_nrmse','task_signed_gap'),('preservation','preservation_order_opposes_nrmse','task_absolute_change_gap')]:
            ss=[x for x in rr if x[flag]=='True']
            assert int(r[prefix+'_opposite'])==len(ss)
            assert set(json.loads(r[prefix+'_datasets']))=={x['dataset'] for x in ss}
            close(r['maximum_'+prefix+'_opposite_gap'],max((float(x[gap]) for x in ss),default=0))
    patterns=result('experiment2_cross_dataset_patterns.csv')
    assert len(patterns)==len({(x['method_a'],x['method_b'],x['metric']) for x in pairs})
    for r in patterns:
        rr=[x for x in pairs if (x['method_a'],x['method_b'],x['metric'])==(r['method_a'],r['method_b'],r['metric'])]
        assert set(json.loads(r['observed_datasets']))=={x['dataset'] for x in rr}
        good=[x for x in rr if x['both_function_met']=='True']
        assert set(json.loads(r['function_met_datasets']))=={x['dataset'] for x in good}
        for field,sign in [('a_lower_absolute_task_change',-1),('a_higher_absolute_task_change',1),('equal_absolute_task_change',0)]:
            ds=set()
            for x in good:
                d=float(x['absolute_change_a'])-float(x['absolute_change_b'])
                if (sign==-1 and d<0) or (sign==1 and d>0) or (sign==0 and d==0):ds.add(x['dataset'])
            assert set(json.loads(r[field]))==ds
    costs=result('experiment1_cost_conditions.csv')
    assert len(costs)==231
    for r in costs:
        raw=json.loads((ROOT/r['source_record']).read_text())
        for field,stage,label in [('embed_or_register_ms','registration' if raw['kind']=='zero' else 'embedding','embed'),('detect_or_verify_ms','verification' if raw['kind']=='zero' else 'detection','detect')]:
            tt=[1000*x['wall_seconds'] for x in raw.get('timings',[]) if x['stage']==stage]
            if tt:close(r[field],st.median(tt))
            else:assert r[field]==''
            if r['status']=='complete':
                rr=[x for x in costs if x['comparable_cost_group']==r['comparable_cost_group'] and x['status']=='complete']
                assert int(r[label+'_observed_position'])==1+sum(float(x[field])<float(r[field]) for x in rr)
                assert all(x['input_sha256']==r['input_sha256'] and x['field_budget_ticks']==r['field_budget_ticks'] for x in rr)
    science=result('experiment2_scientific_conditions.csv')
    assert len(science)==584
    for r in science:
        x=index[(r['dataset'],r['method'])]
        joined=r['exact_primary_record_match']=='True' and set(json.loads(r['source_records'])).issubset(set(json.loads(x['source_records'])))
        assert (r['joined_to_primary']=='True')==joined
        if joined:assert r['primary_condition_group']==x['condition_group'] and (r['primary_function_met']=='True')==met(x)
        else:assert r['primary_condition_group']==r['primary_function_met']==''
    # Recover each point's mean from saved observations, including AK's native score.
    attacks=result('experiment3_attack_conditions.csv');assert len(attacks)==300
    cache={}; nobs=0
    for r in attacks:
        obs=[]
        for p in json.loads(r['source_records']):
            if p not in cache:cache[p]=json.loads((ROOT/p).read_text())
            obs.extend(x for x in cache[p]['observations'] if x['attack']==r['attack'] and str(x['level'])==r['level'])
        assert len(obs)==int(r['observations']);nobs+=len(obs)
        close(r['native_score_mean'],st.mean(x['score'] for x in obs))
        bb=[x['ber'] for x in obs if x['ber'] is not None]
        if bb:close(r['ber_mean'],st.mean(bb))
        else:assert r['ber_mean']==''
    assert nobs==21900
    amap={(r['method'],r['attack'],r['level']):r for r in attacks}
    order=result('experiment3_operation_order.csv')
    ops=sorted({r['attack'] for r in attacks if r['attack']!='multifaceted'})
    keys=set()
    for op1,op2 in combinations(ops,2):
        for level in ['10','30','50','70','90']:
            common=sorted({r['method'] for r in attacks if r['attack']==op1 and r['level']==level and r['ber_mean']}
                          &{r['method'] for r in attacks if r['attack']==op2 and r['level']==level and r['ber_mean']})
            keys.update((a,b,op1,op2,level) for a,b in combinations(common,2))
    assert len(order)==len(keys)==1590
    assert {(r['method_a'],r['method_b'],r['attack_a'],r['attack_b'],r['level']) for r in order}==keys
    for r in order:
        vals=[float(amap[(r[m],r[op],r['level'])]['ber_mean']) for op in ['attack_a','attack_b'] for m in ['method_a','method_b']]
        assert (r['reversed']=='True')==((vals[0]-vals[1])*(vals[2]-vals[3])<0)
        close(r['first_gap_pp'],100*(vals[0]-vals[1]));close(r['second_gap_pp'],100*(vals[2]-vals[3]))
    params=rows('reports/rp1_overall_comparison_v1/experiment3_parameters.csv')
    pi={(r['method'],r['parameter'],r['stage'],r['attack'],r['level']):r for r in params}
    par=result('experiment3_parameter_pairs.csv');assert len(par)==16
    for r in par:
        a=pi[(r['method'],r['parameter_a'],r['stage'],r['attack'],r['level'])]
        b=pi[(r['method'],r['parameter_b'],r['stage'],r['attack'],r['level'])]
        close(r['ber_a_minus_b_pp'],100*(float(a['ber_mean'])-float(b['ber_mean'])))
        close(r['f1_loss_a_minus_b_pp'],float(a['task_loss_pp_mean'])-float(b['task_loss_pp_mean']))
    doc=ROOT/'docs/RP1_Three_Core_Experiments_Conditional_Analysis.md'
    detailed=ROOT/'docs/RP1_Three_Core_Experiments_Conditional_Analysis_Details.md'
    for p in [doc,detailed,OUT/'README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            assert (p.parent/link.split('#')[0]).exists(),link
    checks={
        'Simpson aggregation':'按条件组、任务和操作拆分，不从跨任务总均值推断方法优势',
        'ecological inference':'固定数据／配置观测不外推任意新输入',
        'selection bias':'同时保留全部639项及完整功能子集，公开筛选规则',
        'collider bias':'不在功能筛选子集上估计方法因素的因果效应',
        'base rate':'原生正凭据通过不解释为可信所有权概率',
        'regression to mean':'极端Hydraulic案例的参数结果有A/B反例，不估计一般收益',
        'survivorship':'880登记范围、失败、未测、科学关联缺口均保留',
        'multiple searching':'1,489项用途及1,590项操作比较均保存，不选显著案例；不做显著性检验',
        'forking paths':'性能和绝对变化两种定义明确分列；既有结果后的探索性分析',
        'correlation causation':'NRMSE／用途、辅助信息／扰动的关系不写成单因素因果',
        'reverse causation':'处理阶段与受控操作仅解释已测顺序，非全局因果模型'}
    status=dict(passed=True,status='derived arithmetic and provenance verified; no new experimental or causal validation',
        source_hashes=len(manifest),prior_source_hashes=len(prior),registered=880,multi_groups=76,message_pairs=1489,
        cross_dataset_patterns=len(patterns),cost_records=231,scientific_outputs=584,attack_points=300,
        attack_observations=21900,operation_comparisons=1590,parameter_pairs=16,
        statistical_checks=checks,new_experiments=0)
    (OUT/'verification.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    (OUT/'verification.md').write_text('# 第二步复核\n\n派生计算与来源检查通过；不等于新增独立实验验证。\n\n'+
        f'核对880项登记、76组、1,489项任务对照、{len(patterns)}项跨数据集方法对汇总、231项原始计时、584项科学输出关联、21,900条原始攻击观察、1,590项操作次序比较和16项参数对照。来源哈希一致，本地链接存在。\n\n'+
        '统计解释11类风险：\n\n'+''.join('- '+k+'：'+v+'。\n' for k,v in checks.items())+
        '\n限制：参数缺字段、科学评分位置关联不全、部分统计量明细缺失、固定输入推广范围有限；未用插值、阈值或虚构结果填补。\n')
    files=[doc,detailed,Path(__file__),ROOT/'scripts/rp1/conditional_analysis_v1.py']+[p for p in OUT.iterdir() if p.is_file() and p.name!='artifact_manifest.json']
    (OUT/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in status.items() if k!='statistical_checks'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
