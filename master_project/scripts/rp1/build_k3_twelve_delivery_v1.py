"""Read saved reconstruction coefficients, verify scores, publish all20 methods."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json,math,csv,html,copy,hashlib,re
import numpy as np
from openpyxl import Workbook
import k3_reconstruction_v1 as k
import k3_twelve_adapter_v1 as a
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
R=k.ROOT;O=R/'reports/rp1_k3_twelve_20261117_v1'
def dump(p,d):k.dump(p,d)
def table(rows):
 keys=list(rows[0]);return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(t)+'</th>' for t in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+('未开展' if r.get(t) is None else html.escape(f'{r[t]:.6g}' if isinstance(r[t],float) else str(r.get(t,'未记录'))))+'</td>' for t in keys)+'</tr>' for r in rows)+'</table></div>'
STYLE='<style>body{font:16px/1.7 sans-serif;margin:30px auto;max-width:1400px;padding:0 20px}h1,h2{color:#000}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}th{background:#edf3f8}summary{cursor:pointer}</style>'
def page(p,title,body):p.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'+title+'</title>'+STYLE+'<h1>'+title+'</h1>'+body+'</html>')
def main():
 summary=k.load(O/'run_summary.json');old=k.load(k.OUT/'run_summary.json');assert old['status']=='completed'
 m=k.model();truth=np.load(k.OUT/'inputs/evaluation.npy',mmap_mode='r');ref=np.load(k.OUT/'baseline/reconstructed.npy',mmap_mode='r');obs=np.load(k.OUT/'baseline/observations.npy');sd=k.metadata()['sd'];base=k.load(k.OUT/'baseline/result.json')['reconstruction']['rmse_C'];rows=[];score_count=0;hashes={};cache={}
 def score_at(p):
  key=str(p)
  if key not in cache:
   co=np.load(p/'coefficients.npy');hashes[str((p/'coefficients.npy').relative_to(R))]=k.sha(p/'coefficients.npy');cache[key]=k.score(co,m,truth,ref)
  return cache[key]
 def review(r,p,new):
  nonlocal score_count
  hashes[str((p/'result.json').relative_to(R))]=k.sha(p/'result.json');rec=r['recovery'];payload=a.payload_for(r['label'],k.credentials()[1]);assert score_information_bits(rec['extracted_bits'],payload)==rec
  assert bool(r['utility'])==utility_gate(r)['eligible']
  if new:
   native=k.load(p/'native_extraction.json');assert native[a.field(r['label'])]==rec['extracted_bits'];assert k.checks(obs,np.load(p/'observations.npy'),sd,.01)==r['input_checks'];assert k.checks(obs,np.load(p/'conversion.npy'),sd,.01)==r['conversion_checks']
   for name,h in r['protected_files'].items():assert k.sha(R/name)==h
  u=r['utility'];v=None
  if u:
   score=score_at(p/'utility');co=score_at(R/r['conversion_utility']['source'])
   for key in ['rmse_C','output_rmse_C','score_cells']:assert math.isclose(score[key],u[key],rel_tol=1e-12,abs_tol=1e-12),(p,key)
   assert math.isclose(100*(score['rmse_C']/base-1),u['rmse_relative_increase_percent'],abs_tol=1e-10)
   assert math.isclose(co['rmse_C'],r['conversion_utility']['rmse_C'],rel_tol=1e-12)
   v=co['rmse_C'];score_count+=1
  else:assert not (p/'utility').exists()
  rows.append({'算法':r['label'],'实现':r['method'],'α':r['alpha'],'信息位数':rec['information_bits'],'BER':rec['ber'],'NRMSE':r['input_checks']['nrmse'],'实际修改单元':r['input_checks']['modified_cells'],'用途状态':'完成' if u else 'BER非零，未开展' if rec['ber'] else '预算或约束未通过','原始RMSE（℃）':base,'转换RMSE（℃）':v,'水印RMSE（℃）':u['rmse_C'] if u else None,'RMSE相对增加（%）':u['rmse_relative_increase_percent'] if u else None,'输出变化RMSE（℃）':u['output_rmse_C'] if u else None,'转换贡献（百分点）':100*(v-base)/base if u else None,'嵌入后增量（百分点）':100*(u['rmse_C']-v)/base if u else None,'来源':str(p.relative_to(R)),'批次':'新增12种' if new else '原8种'})
 for r in old['conditions']:review(r,k.OUT/'conditions'/r['method']/('a'+format(r['alpha'],'g')),False)
 for r in summary['conditions']:review(r,R/r['source'],True)
 assert len(rows)==24+len(summary['conditions']);assert len({(r['算法'],r['α']) for r in rows})==len(rows)
 rows.sort(key=lambda r:(r['算法'],r['α']));mainrows=[r for r in rows if r['α']==.01];newrows=[r for r in rows if r['批次']=='新增12种']
 stat={'算法种类':len({r['算法'] for r in rows}),'累计保护条件':len(rows),'累计用途评分':score_count,'本轮保护条件':len(newrows),'本轮用途评分':sum(r['用途状态']=='完成' for r in newrows),'同预算保护条件':len(mainrows),'同预算用途评分':sum(r['用途状态']=='完成' for r in mainrows),'新增训练':0}
 dump(O/'统一结果.json',{'summary':stat,'rows':rows,'new_training':0});dump(O/'delivery_verification.json',{'status':'PASS' if not summary['failures'] else 'INCOMPLETE','new_carriers_checked':len(newrows),'saved_coefficient_scores_recomputed':score_count,'unique_saved_coefficient_sets':len(cache),'source_hashes_unchanged':all(k.sha(R/n)==h for n,h in hashes.items()),'repeated_extraction':0,'new_model_fit':0,'verification':'从已保存系数重算完整未观测海点误差，不重新嵌入、提取或求解观测系数。'});dump(O/'evidence_sources.json',hashes)
 for name,data in [('海温重建_全部条件.csv',rows),('海温重建_同预算20条件.csv',mainrows)]:
  with (O/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 wb=Workbook();wb.remove(wb.active)
 for name,data in [('完成情况',[stat]),('同预算20种算法',mainrows),('全部条件',rows)]:
  ws=wb.create_sheet(name);ws.append(list(data[0]));[ws.append(list(r.values())) for r in data];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(16,max(len(str(c.value or '')) for c in col)+2))
 wb.save(O/'海温重建_20种算法结果.xlsx')
 compact=[{key:r[key] for key in ['算法','信息位数','BER','NRMSE','用途状态','RMSE相对增加（%）','输出变化RMSE（℃）']} for r in mainrows]
 lead=f"本轮新增{len(newrows)}个保护条件，{stat['本轮用途评分']}个进入重建用途评价；累计{stat['算法种类']}种算法、{len(rows)}个保护条件、{score_count}项用途评分。原始模型未重训。"
 page(O/'海温重建_20种算法结果.html','海温重建：20种算法结果','<p><b>'+lead+'</b></p><p>只修改576周×100个观测位置的海温，用固定POD模型重建完整场。评分仅覆盖未观测海点；模型、坐标、日期及完整目标均不变。</p><p><a href="海温重建_20种算法结果.xlsx">Excel</a> · <a href="执行安排.md">适配与固定配置</a></p>'+table([stat])+'<h2>统一α=0.01的结果</h2>'+table(compact)+'<p>正值表示误差增大，负值表示本次误差下降。相同预算上限不代表相同实际失真或信息位数。SelfID为32信息位，其余64；重建未设置用途合格阈值。</p><details><summary>原始、转换与水印结果：全部条件</summary>'+table(rows)+'</details>')
 if not summary['failures']:sync_tables(rows,stat)
 print('DELIVERY_PASS',stat,flush=True)

def sync_tables(rows,stat):
 olddir=R/'reports/rp1_three_tables_20261117_v17';out=R/'reports/rp1_three_tables_20261117_v18';out.mkdir(exist_ok=True)
 data=k.load(olddir/'三表内容与汇总.json');S=data['sheets'];C=k.load(R/'configs/rp1/research_three_tables_v17.json');C['version']='v18';C['output']=str(out.relative_to(R))
 msg=f"{stat['算法种类']}种算法，{stat['累计保护条件']}个保护条件、{stat['累计用途评分']}项用途评分；α=0.01共20条件。"
 for t in C['tasks']:
  if t['task_type']=='场重建':t['status']=msg;t['next']='固定原始POD，报告用途影响；未设事后合格线。'
 for r in S['任务安排']:
  if r.get('任务类别')=='场重建':r['状态']=msg
 for r in S['任务覆盖总览']:
  if r['任务']=='海温场重建':r['算法覆盖']='20种修改型';r['完成结果']=msg
 for r in S['研究结果']:
  if r['评价部分']=='海温重建用途':r['已有结果']=msg
 S['重建全部36条件']=rows
 # Original8-method historical scores remain independently available.
 data.update(version='v18',new_experiments_by_builder=0);dump(out/'三表内容与汇总.json',data);dump(R/'configs/rp1/research_three_tables_v18.json',C)
 nav='<p><a href="交付入口.html">入口</a> · <a href="评价指标体系表.html">评价指标体系表</a> · <a href="数据集与任务表.html">数据集与任务表</a> · <a href="实验结果汇总表.html">实验结果汇总表</a></p>'
 page(out/'交付入口.html','三张研究表：当前结果',nav+'<p>预测、热浪和海温重建均已检查20种水印算法；算法是否进入用途评价按具体条件决定。</p>'+table(S['任务覆盖总览'])+'<p><a href="三张表_统一工作簿.xlsx">完整工作簿</a> · <a href="../rp1_k3_twelve_20261117_v1/海温重建_20种算法结果.html">重建专表</a> · <a href="../rp1_three_tables_20261117_v17/用途保持证据说明.html">分类、预测、热浪保持证据（重建数量以本表为准）</a></p>')
 page(out/'数据集与任务表.html','数据集与任务表',nav+table(S['任务安排'])+'<details><summary>配置与参照</summary>'+table(S['任务配置与参照'])+'</details>')
 page(out/'评价指标体系表.html','评价指标体系表',nav+'<p>指标数量不变；重建沿用RMSE相对增加和输出变化RMSE。</p>'+table(S['主指标'])+'<h2>补充记录</h2>'+table(S['补充指标'])+'<h2>用途判定</h2>'+table(S['用途判定规则']))
 page(out/'实验结果汇总表.html','实验结果汇总表',nav+table(S['任务覆盖总览'])+'<h2>研究结果</h2>'+table(S['研究结果']))
 wb=Workbook();wb.remove(wb.active)
 for name,rr in S.items():
  if not rr:continue
  ws=wb.create_sheet(name);keys=list(dict.fromkeys(k0 for r in rr for k0 in r));ws.append(keys)
  for r in rr:ws.append([json.dumps(r.get(key),ensure_ascii=False) if isinstance(r.get(key),(dict,list)) else r.get(key) for key in keys])
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=28
 wb.save(out/'三张表_统一工作簿.xlsx');dump(out/'verification.json',{'status':'PASS','new_reconstruction_scores':stat['本轮用途评分'],'total_reconstruction_conditions':stat['累计保护条件'],'historical_other_task_sheets_preserved':True})
 p=R/'configs/rp1/research_tables_current.json';cur=k.load(p);dump(out/'previous_current.json',cur);cur.update(version='v18',content='configs/rp1/research_three_tables_v18.json',builder='scripts/rp1/build_k3_twelve_delivery_v1.py',entry=str((out/'交付入口.html').relative_to(R)),tables={t:str((out/(t+'.html')).relative_to(R)) for t in ['评价指标体系表','数据集与任务表','实验结果汇总表']},workbook=str((out/'三张表_统一工作簿.xlsx').relative_to(R)),reconstruction_comparison=str((O/'海温重建_20种算法结果.html').relative_to(R)),k3_twelve_current='configs/rp1/k3_twelve_current.json');dump(p,cur)
 for folder in [out,O]:
  for p0 in folder.glob('*.html'):
   for ref in re.findall('href="([^"]+)"',p0.read_text()):assert (p0.parent/html.unescape(ref)).exists(),ref
  dump(folder/'final_delivery_manifest.json',{str(p0.relative_to(R)):k.sha(p0) for p0 in folder.iterdir() if p0.is_file() and p0.name!='final_delivery_manifest.json'})
if __name__=='__main__':main()
