"""Synchronize current reading entries after verification; preserve old results."""
from k4_mhw_domain_v1 import *

def main():
 assert load(OUT/'independent_verification.json')['status']=='PASS'
 run=load(OUT/'run_summary.json');n=run['protection_completed'];u=run['utility_completed'];state=f'原始识别完成；{n}个保护条件，{u}项事件归属评分'
 record={'version':'1.0','task':'海洋热浪识别／领域计算用途','config':str(CFG.relative_to(ROOT)),'runner':'scripts/rp1/run_k4_mhw_domain_v1.py','report':str((OUT/'海洋热浪识别_原始结果与水印用途.html').relative_to(ROOT)),'summary':str((OUT/'run_summary.json').relative_to(ROOT)),'display_summary':str((OUT/'display_summary.json').relative_to(ROOT)),'status':'verified','model_fits':0,'attacks_run':False}
 dump(ROOT/'configs/rp1/k4_current_execution.json',record)
 p=ROOT/'configs/rp1/research_three_tables_v5.json';d=load(p)
 # The user chose the readable scenario name; all current-table occurrences align.
 d=json.loads(json.dumps(d,ensure_ascii=False).replace('程序输入用途','领域计算用途'))
 for t in d['tasks']:
  if t['id']=='MHW-P':
   t.update(status=state,source=str(CFG.relative_to(ROOT)),next='汇总不同区域、强度的事件变化；原始参照与计算程序保持固定',model='直接调用作者Python marineHeatWaves.detect；不训练模型',metrics='U08 事件归属改变率（改变格点日／全部固定评价格点日）')
 dump(p,d)
 p=ROOT/'configs/rp1/research_tables_current.json';d=load(p);d['purpose_scenarios']=['模型输入用途','训练用途','领域计算用途'];d['k4_current_execution']='configs/rp1/k4_current_execution.json';d['experiment_execution']='分类576项评分、电力预测22项评分均保留；海洋热浪另完成'+state+'。各任务按各自指标统计，无攻击、无新模型训练。';dump(p,d)
 p=ROOT/'configs/rp1/benchmark_registry_v1.json';d=load(p)
 if not any(b.get('output')==str(OUT.relative_to(ROOT)) for b in d['completed_batches']):
  d['completed_batches'].append({'output':str(OUT.relative_to(ROOT)),'methods':[s['id'] for s in C['methods']],'datasets':[dataset(r['id']) for r in C['regions']],'stages':['S3'],'protection_conditions':n,'utility_scores':u,'run_manifest':str((OUT/'run_manifest.json').relative_to(ROOT))});dump(p,d)
 p=ROOT/'AGENTS.md';marker='# 海洋热浪领域计算用途（K4 v1，2026年11月15日）'
 if marker not in p.read_text():
  with p.open('a') as f:f.write('\n\n'+marker+'\n\n用户明确授权完成海洋热浪原始程序结果与首批水印用途实验，旧任务暂缓限制不再适用于本批。固定作者ecjoliver/marineHeatWaves提交d7292bf08ade0af213fa760b0d7e4adfe5f52894，完整调用Python detect；仅两处.item()兼容处理。932个海洋格点、四区域，气候参照1982—2011（只传该30年），载体2012—2021连续日海温，评分2013—2020。事件成员包括原生合并间隔，边界事件保留并标记。不训练模型。\n\n配置configs/rp1/k4_mhw_domain_v1.json，入口run_k4_mhw_domain_v1.py，结果reports/rp1_k4_mhw_20261115_v1/。8种已核验消息型数值适配×三档强度×四区域，共'+str(n)+'个保护条件，'+str(u)+'项正式事件归属评分；无攻击BER和预算通过才计算用途及转换对照。同一转换按精确float64数组共享。64位原始信息消息，无新增ECC/CRC、无重复试验、无攻击或容量实验。无攻击误码保留，不调参重跑。公开辅助信息为格点/日期/气候SD，不向提取器传原始海温。\n\n当前阅读表使用“领域计算用途”；K1和K2已有结果不改写，分类、预测、事件评分分开统计。每条件排他登记、配置与源码冻结，宿主机持久运行，无自动重试。历史日数据提取只读复用，旧MHW/DHW协议及结果不并入本批。当前入口configs/rp1/k4_current_execution.json。\n')
 print(state,flush=True)

if __name__=='__main__':main()
