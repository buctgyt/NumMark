"""Publish the selected DeepAR task and actual execution status."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'reports/rp1_k2_deepar_20261115_v3'
def load(p):return json.loads(p.read_text())
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
complete=(OUT/'independent_verification.json').exists() and load(OUT/'independent_verification.json')['status']=='PASS'
failed=(OUT/'pipeline_failed.json').exists() or ((OUT/'condition/exit.json').exists() and load(OUT/'condition/exit.json')['exit_code']!=0)
state='DeepAR原始基线完成' if complete else ('DeepAR执行异常，未自动重试' if failed else 'DeepAR原始模型训练中')
next_action='以保存的DeepAR模型登记模型输入用途水印配置，并补齐训练用途的输入与目标分离接口' if complete else ('检查已保存异常记录' if failed else '完成单次训练后自动核验和同步结果，再接入水印用途')
quality=str((OUT/'baseline_quality.json').relative_to(ROOT)) if complete else 'reports/rp1_k2_author_source_20261115_v2/baseline_quality.json'
current={'version':'3.0','task':'电力负荷预测','selected_model':'DeepAR',
 'status':'raw_baseline_completed' if complete else ('execution_failed' if failed else 'raw_baseline_running'),
 'display_status':state,'next_action':next_action,'implementation':'author_GluonTS_source',
 'config':'configs/rp1/k2_deepar_v3.json','runner':'scripts/rp1/run_k2_deepar_v3.py',
 'worker':'scripts/rp1/k2_deepar_worker_v3.py','data_manifest':'data/rp1_k2_electricity_v1/manifest.json',
 'report':str((OUT/'电力负荷预测_DeepAR主模型.html').relative_to(ROOT)),
 'quality':quality,'quality_is_historical_until_completion':not complete,
 'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT)),
 'raw_model_fits_completed':1 if (OUT/'condition/observed/fit_completed.json').exists() else 0,
 'runs_per_condition':1,'watermark_experiments_run':False,'attack_experiments_run':False,
 'model_choice_basis':'Monash NeurIPS2021 supplement Table 13, Electricity Hourly minimum mean RMSE = 477.99',
 'retired_from_future_k2_runs':['pooled_regression','catboost'],
 'rule':'One native fit; no automatic retry or test-based tuning. Weekly reference descriptive only.'}
dump(ROOT/'configs/rp1/k2_current_execution.json',current)
p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
for task in d['tasks']:
 if task['id'] in ('EL-M','EL-T'):
  task['model']='DeepAR；采用作者源码与固定配置'
  task['status']=state+'；尚无水印结果';task['next']=next_action;task['source']='configs/rp1/k2_deepar_v3.json'
  task['features']='321条小时负荷序列；原生季节滞后，历史输入长751小时'
  if task['id']=='EL-M':
   task['io']='历史负荷与时间特征 → 未来168小时负荷'
   task['watermark']='修改预测时读取的历史负荷；原始DeepAR模型、时间戳、未来168小时真实目标固定。'
  else:
   task['io']='训练历史负荷及原始目标 → DeepAR模型'
   task['watermark']='后续修改训练输入并重训；原始监督目标与干净评价数据固定。输入与目标分离接口待完成。'
dump(p,d)
p=ROOT/'configs/rp1/four_task_protocol_current.json';d=load(p);d['version']='v2.7';d['task_configs']['K2']='configs/rp1/k2_deepar_v3.json';d['authorization_scope']='K1既有结果保留；K2依用户要求采用论文平均RMSE最优的DeepAR，只运行该模型原始基线。较弱预测基线不再新增运行；水印与攻击尚未开展。';dump(p,d)
p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['experiment_execution']='三表只读汇总保存结果。K2当前采用作者DeepAR源码v3：'+state+'。旧回归与CatBoost保留历史结果，不再新增运行；水印和攻击尚未开展。';dump(p,d)
p=ROOT/'docs/README.md';text=p.read_text();marker='<!-- K2_DEEPAR_CURRENT -->';end='<!-- /K2_DEEPAR_CURRENT -->'
entry=marker+'\n**电力负荷预测固定采用DeepAR（K2 v3）**：'+state+'。按论文Electricity Hourly平均RMSE最优模型选择，后续聚焦水印用途影响；合并回归和CatBoost不再新增运行。见[当前报告](../reports/rp1_k2_deepar_20261115_v3/电力负荷预测_DeepAR主模型.html)。\n'+end
if marker in text:
 a=text.index(marker);b=text.index(end,a)+len(end);text=text[:a]+entry+text[b:]
else:
 h,rest=text.split('\n',1);text=h+'\n\n'+entry+'\n\n'+rest.replace('**电力负荷预测已切换为作者R源码（K2 v2）**','**历史作者R源码结果（K2 v2）**')
p.write_text(text)
p=ROOT/'AGENTS.md';text=p.read_text();marker='# 电力预测固定采用论文优选模型（K2 v3）'
if marker not in text:
 with p.open('a') as f:f.write('\n\n'+marker+'\n\n用户要求“论文中效果最好的模型是什么，我们就用什么”，并停止新增明显较弱预测基线。按既定主指标Mean RMSE选择论文补充材料第26页表13的DeepAR（Electricity Hourly为477.99）；不按其他指标或本轮评价分数改选。配置configs/rp1/k2_deepar_v3.json，入口run_k2_deepar_v3.py，观察包装k2_deepar_worker_v3.py。原始321条序列和最后168小时划分不变，直接调用固定作者源码，Python3.7.4、GluonTS0.8.0及MXNet1.7.0.post2独立环境。原始DeepAR仅训练一次，种子20261114；默认100轮×50批，保留原生学习率调度和模型选择。100条预测样本是一次概率预测的内部计算，不是100次实验。保存样本、中位数、取整预测、模型和原生R评分。\n\n后续本任务以DeepAR作为用途模型，合并回归与CatBoost保留历史结果，不再新增运行。原生季节滞后最大721、输入历史长751，不沿用旧回归模型只有30值及训练均值缩放的规则。训练用途仍保留，但水印输入与原始监督目标分离接口须适配后才能开展；不能把改整段训练序列称为目标保持原始。当前授权完成DeepAR原始基线，不开展水印或攻击。当前状态见k2_current_execution.json和reports/rp1_k2_deepar_20261115_v3/；已启动条件不重跑，异常不自动重试。\n')
if complete and 'K2 v3 DeepAR原始基线已完成：' not in p.read_text():
 q=load(OUT/'baseline_quality.json')
 with p.open('a') as f:f.write('\nK2 v3 DeepAR原始基线已完成：平均RMSE='+format(q['models']['deepar']['mean_series_rmse'],'.9f')+'；一次真实训练和一次预测调用，保存完整原生模型与321×100×168样本。独立只读核验通过，旧K1/K2产物未改写；水印实验尚未开展。\n')
print(state)
