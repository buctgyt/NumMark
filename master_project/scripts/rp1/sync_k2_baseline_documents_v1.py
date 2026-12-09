"""Sync completed baseline status into current document pointers; no experiments."""
from pathlib import Path
import json,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_baselines_20261115'
def load(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
q=load(OUT/'baseline_quality.json');assert load(OUT/'independent_verification.json')['status']=='PASS'
assert q['status']=='completed'
names={'pooled_regression':'合并回归','catboost':'CatBoost'};eligible=q['eligible_models'];passed='、'.join(names[k] for k in eligible)
state=('原始基线完成；'+passed+'通过') if eligible else '原始基线完成；两个模型均未通过最低能力检查'
next_action='登记通过模型的水印用途配置' if eligible else '保留结果；当前模型配置暂不接入水印'
before=OUT/'before';before.mkdir(exist_ok=True)
for rel in ['configs/rp1/research_three_tables_v5.json','configs/rp1/four_task_protocol_current.json','configs/rp1/research_tables_current.json']:
 p=ROOT/rel;dest=before/p.name
 if not dest.exists():shutil.copyfile(p,dest)
p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
for t in d['tasks']:
 if t['id'] in ['EL-M','EL-T']:
  t['status']=state;t['next']=next_action;t['source']='configs/rp1/k2_electricity_task_v1.json'
d['notes']=[n.replace('未新增实验，不重复训练或预测。','生成表格不新增实验，不重复训练或预测。') for n in d['notes']]
dump(p,d)
current={'version':'1.0','task':'电力负荷预测','status':'raw_baselines_completed','config':'configs/rp1/k2_electricity_task_v1.json','runner':'scripts/rp1/run_k2_baselines_v1.py','data_manifest':'data/rp1_k2_electricity_v1/manifest.json','report':'reports/rp1_k2_baselines_20261115/电力负荷预测_原始基线与任务配置.html','run_manifest':'reports/rp1_k2_baselines_20261115/run_manifest.json','quality':'reports/rp1_k2_baselines_20261115/baseline_quality.json','raw_model_fits':2,'reference_conditions':3,'runs_per_condition':1,'eligible_models':eligible,'watermark_experiments_run':False,'attack_experiments_run':False,'rule':'completed or started conditions cannot rerun; original models and predictions are reused'}
dump(ROOT/'configs/rp1/k2_current_execution.json',current)
p=ROOT/'configs/rp1/four_task_protocol_current.json';d=load(p);d['version']='v2.5';d['task_configs']['K2']='configs/rp1/k2_electricity_task_v1.json';d['k2_current_execution']='configs/rp1/k2_current_execution.json';d['authorization_scope']='K1分类水印批次已完成；K2仅原始预测基线完成，不包含水印或攻击。分别查看k1_current_execution与k2_current_execution。';dump(p,d)
p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['k2_current_execution']='configs/rp1/k2_current_execution.json';d['experiment_execution']='表格只读汇总保存结果。K1水印批次见k1_current_execution；K2原始基线见k2_current_execution，水印与攻击未开展。';dump(p,d)
p=ROOT/'docs/README.md';s=p.read_text();marker='**电力负荷预测原始基线已完成（K2 v1）**'
if marker not in s:
 head,rest=s.split('\n',1)
 paragraph='\n\n'+marker+'：全部321条序列、最后168小时；两个模型各拟合一次，三个简单参照无拟合。'+state+'。见[基线结果与可执行配置](../reports/rp1_k2_baselines_20261115/电力负荷预测_原始基线与任务配置.html)。本批未开展水印和攻击；三张表已回填原始表现，分类历史结果不变。\n'
 p.write_text(head+paragraph+rest)
p=ROOT/'AGENTS.md';s=p.read_text();marker='K2 v1原始基线已完成：'
if marker not in s:
 with p.open('a') as f:
  f.write('\n'+marker+'5个固定条件全部完成，两个模型各拟合一次；主分数为321客户RMSE等权均值。'+''.join(names[k]+'='+format(q['models'][k]['mean_series_rmse'],'.9f')+'；' for k in names)+'最佳简单参照为'+q['best_reference']+'='+format(q['best_reference_mean_rmse'],'.9f')+'。'+state+'。独立只读核验见independent_verification.json，不再次拟合或预测。当前入口configs/rp1/k2_current_execution.json；三张表同步原始基线结果，水印与攻击未开展。若最低能力未通过，禁止自动换评价周、删客户、扩参数或重跑替换。\n')
print(state,flush=True)
