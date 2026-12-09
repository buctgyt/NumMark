"""Record the user's stop/scope decision; never changes experimental artifacts."""
from pathlib import Path
import json,time,hashlib,shutil
R=Path('/home/gaoyutao/OISSTv2');O=R/'reports/rp1_scpw_task_expansion_20261117_v1'
def load(p):return json.loads(p.read_text())
def dump(p,r):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 cfg=load(R/'configs/rp1/scpw_task_expansion_v1.json');before=O/'before_user_stop';before.mkdir(exist_ok=True)
 records=[];protected={}
 for c in cfg['conditions']:
  p=R/c['output'];state='not_started'
  if (p/'started.json').exists():state='interrupted_by_user'
  if (p/'protection.json').exists():state='protection_completed'
  if (p/'result.json').exists():state='completed'
  records.append({'condition':c['id'],'state':state,'current_comparison':'excluded_by_scope_decision','saved_result':str((p/'result.json').relative_to(R)) if (p/'result.json').exists() else None})
  for f in p.rglob('*'):
   if f.is_file():protected[str(f.relative_to(R))]=sha(f)
 policy={'status':'stopped_by_user','decision_unix':time.time(),'authorization':'用户明确因计算成本先不跑，并将SCPW和GAHSW定义为不适配','methods':['SCPW','GAHSW'],'datasets':['Electricity','Tourism','NOAA OI SST V2','NOAA OISST v2.1'],'display_status':'本轮不适配','reason':'当前实验范围内的计算与适配成本取舍','scientific_meaning':'项目实施范围决定，不是算法理论上无法用于这些数据的结论','classification':'Dry Bean、HTRU2已完成结果继续保留','new_scope_results':'本轮已完成SCPW结果归档保留，不纳入这四套数据的当前正式算法比较','restart':'不自动重启；后续重新纳入须明确授权，不重跑已完成条件','service':'rp1-scpw-task-expansion-20261117-v1.service','service_state':'inactive/dead, MainPID=0','conditions':records,'GAHSW':'配对审查保留，没有启动真实数据实验'}
 dump(O/'用户停止与适配范围决定.json',policy);dump(R/'configs/rp1/scpw_gahsw_task_scope_20261117.json',policy)
 regp=R/'configs/rp1/benchmark_registry_v1.json';shutil.copy2(regp,before/regp.name);reg=load(regp)
 ids={c['method'] for c in cfg['conditions']}
 for r in reg['methods']:
  if r['id'] in ids:r.update(status='pending',deferred_by_user=True,execution_authorized=False,scope_status='本轮不适配',reason='用户明确停止预测及海温扩展；按计算与适配成本退出本轮范围。已有结果保留，不自动重启。')
 reg.setdefault('task_execution',{})['scpw_tasks_v1'].update(status='stopped_by_user',execution_authorized=False,scope_policy='configs/rp1/scpw_gahsw_task_scope_20261117.json');dump(regp,reg)
 ptr=R/'configs/rp1/scpw_task_expansion_current.json';shutil.copy2(ptr,before/ptr.name);p=load(ptr);p.update(status='stopped_by_user',execution_authorized=False,scope_policy='configs/rp1/scpw_gahsw_task_scope_20261117.json');dump(ptr,p)
 summary=O/'run_summary.json';shutil.copy2(summary,before/summary.name);s=load(summary);s.update(status='stopped_by_user',scope_status='本轮不适配',conditions_disposition=records,current_formal_comparison_conditions=0);dump(summary,s)
 page=O/'SCPW任务扩展进度与结果.html';shutil.copy2(page,before/page.name);t=page.read_text();t=t.replace('<h1>SCPW任务覆盖扩展</h1>','<h1>SCPW任务覆盖扩展：已按用户要求停止</h1><p><strong>预测与海温任务中，SCPW、GAHSW按计算与适配成本列为“本轮不适配”。已有分类结果保留；本轮已完成结果归档，不计当前正式覆盖。未完成条件不再继续。</strong></p>');t=t.replace('运行中','已停止／未运行');page.write_text(t)
 current=R/'configs/rp1/research_tables_current.json';shutil.copy2(current,before/current.name);p=load(current);p['task_scope_override']='configs/rp1/scpw_gahsw_task_scope_20261117.json';dump(current,p)
 assert all(sha(R/p)==h for p,h in protected.items());dump(O/'用户停止核验.json',{'status':'PASS','preserved_artifacts':len(protected),'experimental_artifacts_unchanged':True,'new_admissions_blocked':sorted(ids),'classification_admissions_unchanged':True})
 print('STOPPED, scope updated; preserved',len(protected),'artifacts')
if __name__=='__main__':main()
