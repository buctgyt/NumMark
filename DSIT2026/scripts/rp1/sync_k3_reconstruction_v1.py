"""Update current reading entries only after the completed batch is verified."""
from k3_reconstruction_v1 import *
def main():
 assert load(OUT/'independent_verification.json')['status']=='PASS'
 run=load(OUT/'run_summary.json');u=run['utility_completed'];state=f'原始重建完成；24个保护条件，{u}项重建用途评分'
 current={'status':'verified','config':str(CFG.relative_to(ROOT)),'runner':'scripts/rp1/run_k3_reconstruction_v1.py','report':str((OUT/'海温场重建_原始基线与水印用途.html').relative_to(ROOT)),'summary':str((OUT/'run_summary.json').relative_to(ROOT)),'display_summary':str((OUT/'display_summary.json').relative_to(ROOT)),'original_model_fits':1,'watermark_model_fits':0}
 dump(ROOT/'configs/rp1/k3_current_execution.json',current)
 p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
 for t in d['tasks']:
  if t['id']=='SST-M':t.update(status=state,source=str(CFG.relative_to(ROOT)),next='整理相同强度下的重建误差与输出变化',model='原始832周训练POD100＋QR选100个观测点；水印数据不训练',metrics='U06 重建RMSE相对增加；U07 重建输出变化RMSE')
 dump(p,d)
 p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['k3_current_execution']='configs/rp1/k3_current_execution.json';d['experiment_execution']=f'分类576项、电力预测22项、海洋热浪88项用途结果保留；海温场新增24个保护条件、{u}项重建用途评分。原始重建模型建立1次，无水印训练或攻击。';dump(p,d)
 p=ROOT/'configs/rp1/benchmark_registry_v1.json';d=load(p)
 if not any(b.get('output')==str(OUT.relative_to(ROOT)) for b in d['completed_batches']):
  d['completed_batches'].append({'output':str(OUT.relative_to(ROOT)),'methods':[s['id'] for s in C['methods']],'datasets':[C['dataset']],'stages':['S1'],'protection_conditions':24,'utility_scores':u,'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT))});dump(p,d)
 p=ROOT/'AGENTS.md';marker='# 海温场重建模型输入用途（K3 v1，2026年11月15日）'
 if marker not in p.read_text():
  with p.open('a') as f:f.write('\n\n'+marker+'\n\n用户明确授权原始基线与首批水印用途整批实验，取代旧任务暂缓限制。配置configs/rp1/k3_reconstruction_v1.json，入口run_k3_reconstruction_v1.py，结果reports/rp1_k3_reconstruction_20261115_v1/，当前阅读入口configs/rp1/k3_current_execution.json。作者SSPOR_pub提交b264ebdb96dc86c4d497a9b516a44be1d2357a70的MATLAB数值流程转为Python；全量GPU float64精确SVD、POD100、QR选择100观测位置、无正则化求解。按先前协议筛选1990—2016年真实周坐标，排除文件首帧1989-12-31；832周训练，576周评价，44219海点，评分44119个未观测海点。原始模型只建立一次，不在水印数据上训练。\n\n8种消息型数值适配、三档强度，24个保护条件完成；'+str(u)+'项正式重建用途评分。每条件64位原始信息消息覆盖全部576×100观测载体，按各位置原始训练SD归一化；无攻击BER=0且约束通过才计算用途和转换对照。U06为全球固定未观测范围重建RMSE相对增加，U07为重建输出变化RMSE，格点周等权。没有重复种子、攻击、容量或保留比例。配置、代码、数据、模型与结果冻结；所有已启动条件禁止重跑。原分类、预测、海洋热浪结果不改写，指标分任务汇总。\n')
 print(state,flush=True)
if __name__=='__main__':main()
