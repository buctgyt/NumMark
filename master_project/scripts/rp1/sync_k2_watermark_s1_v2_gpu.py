"""Expose the completed prediction experiment without altering historical baselines."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_watermark_s1_20261115_v2_gpu'
def load(p):return json.loads(p.read_text())
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
verified=(OUT/'independent_verification.json').exists() and load(OUT/'independent_verification.json')['status']=='PASS'
run=load(OUT/'run_summary.json') if (OUT/'run_summary.json').exists() else None
record={'version':'2.0-gpu','task':'电力负荷预测／模型输入用途','config':'configs/rp1/k2_watermark_s1_v2_gpu.json',
 'runner':'scripts/rp1/run_k2_watermark_s1_v2_gpu.py','report':str((OUT/'DeepAR_首批水印模型输入用途实验.html').relative_to(ROOT)),
 'summary':str((OUT/'run_summary.json').relative_to(ROOT)), 'display_summary':str((OUT/'display_summary.json').relative_to(ROOT)),
 'status':'verified' if verified else ('completed_awaiting_verification' if run else 'queued_or_running'),
 'planned_conditions':24,'model_fits':0,'training_purpose_run':False,'attacks_run':False}
dump(ROOT/'configs/rp1/k2_watermark_current.json',record)
if not verified:print(record['status']);raise SystemExit(0)
count=run['utility_completed'];n=run['protection_completed'];state=f'DeepAR模型输入用途：{n}个保护条件，{count}项预测评分'
p=ROOT/'configs/rp1/k2_current_execution.json';d=load(p);d['watermark_experiments_run']=True;d['watermark_current']='configs/rp1/k2_watermark_current.json';d['next_action']='整理已完成模型输入用途结果；继续准备训练用途输入与目标分离适配';dump(p,d)
p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
for t in d['tasks']:
 if t['id']=='EL-M':t['status']=state;t['next']='汇总各水印的保护与预测变化；补充后续适用方法';t['source']='configs/rp1/k2_watermark_s1_v2_gpu.json'
 if t['id']=='EL-T':t['status']='DeepAR原始基线完成；训练用途尚未开展';t['next']='完成水印输入与原始监督目标分离的适配'
dump(p,d)
p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['k2_watermark_current']='configs/rp1/k2_watermark_current.json';d['experiment_execution']='三表只读汇总。分类既有结果保留；'+state+'。本批复用已训模型，无新训练、无攻击。';dump(p,d)
p=ROOT/'configs/rp1/benchmark_registry_v1.json';d=load(p)
if not any(x.get('output')==str(OUT.relative_to(ROOT)) for x in d['completed_batches']):
 d['completed_batches'].append({'output':str(OUT.relative_to(ROOT)),'methods':[s['id'] for s in load(ROOT/'configs/rp1/k2_watermark_s1_v2_gpu.json')['methods']],
  'datasets':['electricity_hourly_v3'],'stages':['S1'],'protection_conditions':n,'utility_scores':count,'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT))})
 before=OUT/'registry_before_completion.json'
 if not before.exists():before.write_text(p.read_text())
 dump(p,d)
# The frozen admission snapshot remains the execution authority for the finished batch;
# completion is a registry bookkeeping change, saved separately and checked on finalization.
p=ROOT/'AGENTS.md';text=p.read_text();marker='K2首批模型输入用途已完成：'
if marker not in text:
 with p.open('a') as f:f.write('\n'+marker+state+'。8种既有消息型算法的电力负荷数值适配，三档强度；逐条件保护门槛通过才预测。新增模型训练0次，干净输入固定随机数对照一次，转换等价输入复用。结果reports/rp1_k2_watermark_s1_20261115_v2_gpu/，当前指针k2_watermark_current.json；旧K1和DeepAR原始结果保留，已启动条件不重跑。训练用途与攻击尚未开展。\n')
print(state)
