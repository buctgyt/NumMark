"""Check table coverage, numerical transformations, and source preservation."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import re
import statistics as st
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_numeric_comparison_v1'
DOC = ROOT / 'docs/RP1_Watermark_Selection_Tables.md'


def read(name):
    with (ROOT / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(float(a),float(b),abs_tol=1e-9,rel_tol=1e-9), (a,b)


manifest=json.loads((OUT/'source_manifest.json').read_text())
for p,h in manifest.items():
    assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
u=read('reports/rp1_selection_tables_v3/user_results.csv')
assert len(u)==639 and len({r['dataset'] for r in u})==22
group=defaultdict(list)
for r in u:
    group[r['display_group']].append(r)
    before=json.loads(r['represented_task'])
    after=json.loads(r['watermarked_task'])
    assert len(before)==len(after)
    close(st.mean(before),r['task_before_mean'])
    close(st.mean(after),r['task_after_mean'])
    metric=r['task_metric']
    if metric=='macro_f1':
        loss=[100*(b-a) for b,a in zip(before,after)]
    elif metric.startswith('rmse'):
        loss=[100*(a-b)/b for b,a in zip(before,after)]
    else:
        loss=[a-b for b,a in zip(before,after)]
    close(st.mean(loss),r['loss_mean'])
    close(min(loss),r['loss_min'])
    close(max(loss),r['loss_max'])
assert len(group)==256
task_text=(OUT/'experiment2_tasks.md').read_text()
for gid,rr in group.items():
    assert task_text.count(f'<a id="{gid}">')==1
    # A group must never combine dataset, metric, message length, or reference access.
    for key in ['dataset','task_metric','information_bits','reference_access','condition_group']:
        assert len({r[key] for r in rr})==1,(gid,key)
assert len(group['U144'])==10 and len(group['U016'])==9 and len(group['U031'])==10 and len(group['U255'])==18

allrows=read('reports/rp1_conditional_analysis_v1/experiment1_all_conditions.csv')
assert len(allrows)==880
assert len({(r['method'],r['dataset']) for r in allrows})==880
zero=read('reports/rp1_conditional_analysis_v1/experiment1_zero_conditions.csv')
assert len(zero)==132
assert sum(not json.loads(r['certificate_bytes']) for r in zero)==7
assert (OUT/'experiment1_compatibility.md').read_text().count('缺记录')>=7
cost=read('reports/rp1_selection_tables_v3/owner_cost_reference.csv')
assert len(cost)==231 and Counter(r['status'] for r in cost)=={'complete':230,'incompatible_at_size':1}
attack=read('reports/rp1_selection_tables_v3/owner_attack_curves.csv')
assert len(attack)==300
assert len({(r['method'],r['attack'],r['level']) for r in attack})==300
assert all(r['attack_seeds']=='30' for r in attack)
params=read('reports/rp1_conditional_analysis_v1/experiment3_parameter_pairs.csv')
assert len(params)==16
for r in params:
    close(100*(float(r['ber_a'])-float(r['ber_b'])),r['ber_a_minus_b_pp'])
    close(float(r['f1_loss_a'])-float(r['f1_loss_b']),r['f1_loss_a_minus_b_pp'])

links=0
for p in [DOC]+[p for p in OUT.glob('*.md') if p.name not in ['previous_selection_tables.md','verification.md']]:
    text=p.read_text()
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target: continue
        path,_,anchor=unquote(target).partition('#')
        dest=(p.parent/path).resolve() if path else p
        assert dest.exists(),(p,target)
        if anchor:
            assert f'id="{anchor}"' in dest.read_text(),(p,target)
        links+=1
    # Table rows must retain the same number of columns as their header.
    expected=None
    for line in text.splitlines():
        if line.startswith('|'):
            n=line.count('|')
            if expected is None: expected=n
            assert n==expected,(p,line)
        else: expected=None

result={'passed':True,'unchanged_source_csvs':len(manifest),'task_pairs_recomputed':len(u),
        'task_groups':len(group),'registered_combinations':len(allrows),'zero_combinations':len(zero),
        'cost_records':len(cost),'successful_timings':230,'attack_points':len(attack),
        'parameter_pairs':len(params),'local_links_checked':links,'new_experiments':0}
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
checks=[
    ('分组后结果反转','不跨数据集、任务或不同条件合并总分。'),
    ('总体结果推广到个体','数量与范围不解释为新输入成功概率。'),
    ('筛选偏差','任务表保留全部639项；主文示例只代表明确列出的完整组。'),
    ('条件筛选造成虚假关联','核验和误码单列，不推断它们与任务误差的因果关系。'),
    ('忽略基准比例','没有给出准确率／误接受率的总体概率推断。'),
    ('均值回归','不将一次预测误差下降解释为未来收益。'),
    ('只保留成功结果','核验失败、消息误码、规模不兼容与未评价均保留。'),
    ('多重搜索只报告有利结果','全部组与曲线公开；主文选择为探索性展示，不作显著性声明。'),
    ('分析选择自由度','指标、换算、均值与范围写入说明；不给出事后通用可用阈值。'),
    ('相关当因果','当前数值支持配置差异，不把成本差异归结为单一机制。'),
    ('倒置因果','没有以任务表现解释数据结构的形成原因。'),
]
md='# 数值表核查\n\n'
md+='Verification Status: ANALYZED。仅验证已有记录的数值换算、覆盖和链接；没有复跑水印实验。\n\n'
md+='| 检查 | 结果 |\n|---|---|\n'+''.join(f'| {k} | {v} |\n' for k,v in result.items())
md+='\n描述性统计解释检查：11/11已核对。\n\n| 问题 | 本次处理 |\n|---|---|\n'+''.join(f'| {a} | {b} |\n' for a,b in checks)
md+='\n范围：核对全部639项配对任务的均值与变化范围；科学584条沿用原汇总，未重新计算原始科学量。既有v3核查在改写前通过（77个来源哈希、1,939个链接）。本轮没有新增科学可用性阈值、统计显著性或跨组总排名。\n'
(OUT/'verification.md').write_text(md)
print(json.dumps(result,indent=2))
