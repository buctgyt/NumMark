"""Promote the completed author-code run as current; preserve historical runs."""
from pathlib import Path
import json,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_author_source_20261115_v2'
def load(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
q=load(OUT/'baseline_quality.json');assert load(OUT/'independent_verification.json')['status']=='PASS'
before=OUT/'before';before.mkdir(exist_ok=True)
for rel in ['configs/rp1/k2_current_execution.json','configs/rp1/research_three_tables_v5.json','configs/rp1/four_task_protocol_current.json','configs/rp1/research_tables_current.json','docs/README.md']:
 p=ROOT/rel;dest=before/p.name
 if not dest.exists():shutil.copyfile(p,dest)
count=len(q['eligible_models']);state=f'作者R源码基线完成；{count}个模型优于最佳简单参照'
p=ROOT/'configs/rp1/k2_current_execution.json';old=load(p)
current={'version':'2.0','task':'电力负荷预测','status':'raw_baselines_completed','implementation':'author_R_source','config':'configs/rp1/k2_author_source_v2.json','runner':'scripts/rp1/run_k2_author_source_v2.py','R_wrapper':'scripts/rp1/run_k2_author_source_v2.R','data_manifest':'data/rp1_k2_electricity_v1/manifest.json','report':q['report'],'quality':str((OUT/'baseline_quality.json').relative_to(ROOT)),'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT)),'raw_model_fits':2,'reference_conditions_reused':3,'runs_per_condition':1,'eligible_models':q['eligible_models'],'quality_rule_origin':q['quality_rule_origin'],'watermark_experiments_run':False,'attack_experiments_run':False,'historical_python_v1':'reports/rp1_k2_baselines_20261115','rule':'completed or started conditions cannot rerun; author R source preserved; no automatic tuning'}
dump(p,current)
p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
for t in d['tasks']:
 if t['id'] in ('EL-M','EL-T'):
  t['status']=state;t['next']='以作者源码结果安排后续水印用途；原始误差单列';t['source']='configs/rp1/k2_author_source_v2.json'
dump(p,d)
p=ROOT/'configs/rp1/four_task_protocol_current.json';d=load(p);d['version']='v2.6';d['task_configs']['K2']='configs/rp1/k2_author_source_v2.json';d['k2_current_execution']='configs/rp1/k2_current_execution.json';d['authorization_scope']='K1既有分类水印批次保留；K2已按用户要求直接运行作者R源码原始基线，无水印和攻击。Python v1保留为历史结果。';dump(p,d)
p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['k2_current_execution']='configs/rp1/k2_current_execution.json';d['experiment_execution']='三表只读汇总保存结果。K2当前采用作者R源码v2，Python适配v1保留；水印与攻击未开展。';dump(p,d)
p=ROOT/'docs/README.md';s=p.read_text();marker='**电力负荷预测已切换为作者R源码（K2 v2）**'
if marker not in s:
 head,rest=s.split('\n',1)
 rest=rest.replace('**电力负荷预测原始基线已完成（K2 v1）**','**历史Python适配结果（K2 v1）**')
 p.write_text(head+'\n\n'+marker+'：'+state+'。两个真实模型各运行一次，源码文件未修改。见[源码实验报告](../'+q['report']+')。原始表现对照不等于Monash准入规定；本轮未开展水印或攻击。\n'+rest)
p=ROOT/'AGENTS.md';s=p.read_text();marker='K2 v2作者R源码实验已完成：'
if marker not in s:
 with p.open('a') as f:f.write('\n'+marker+'两个真实模型各拟合一次，合并回归平均RMSE='+format(q['models']['pooled_regression']['mean_series_rmse'],'.9f')+'，CatBoost='+format(q['models']['catboost']['mean_series_rmse'],'.9f')+'。'+state+'。源码、配置和执行包装已冻结；未调参、未运行水印或攻击。独立核验及当前报告位于reports/rp1_k2_author_source_20261115_v2/；当前入口k2_current_execution.json和三张表采用此版本，Python v1全部产物保留。\n')
print(state)
