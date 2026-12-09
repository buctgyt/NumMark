"""Independent aggregation and integrity checks; reads saved files only."""
from pathlib import Path
import json,csv,hashlib,math,collections
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_metric_completion_20261123_v2'
def read(n):return json.loads((O/n).read_text())
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
count=0
def ck(v,label):
 global count
 assert v,label;count+=1
x=read('inputs.json');n=read('classification.json');a=read('attack_summary.json');t=read('retention.json');u=rows(R/'reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv');scores=rows(O/'补齐指标后的用途保护联合表.csv');xm={r['condition_id']:r for r in x};um={r['用途评分ID']:r for r in u};nm={r['用途评分ID']:r for r in n}
ck(len(xm)==len(x)==408,'unique carrier coverage');ck(set(xm)=={r['保护条件ID'] for r in u},'exact formal scope');ck(len(nm)==len(n)==552,'classification coverage');ck({r['用途评分ID'] for r in u if r['数据集'] in ['Dry Bean','HTRU2']}==set(nm),'classification exact scope');ck(len(scores)==len(u)==791,'joint coverage')
ff=collections.defaultdict(list)
for f in rows(O/'输入指标_逐字段.csv'):ff[f['condition_id']].append(f)
for r in x:
 f=ff[r['condition_id']];pos=[v for v in f if float(v['reference_sd'])>0];ck(len(f)==r['fields'],'field count')
 for key,computed in [('NRMSE',math.sqrt(math.fsum(float(v['mse'])/float(v['reference_sd'])**2 for v in pos)/len(pos))),('normalized_mean_change',math.fsum(abs(float(v['mean_delta']))/float(v['reference_sd']) for v in pos)/len(pos)),('normalized_variance_change',math.fsum(abs(float(v['variance_delta']))/float(v['reference_sd'])**2 for v in pos)/len(pos)),('modified_percent',100*math.fsum(float(v['modified_cells'])/float(v['n']) for v in f)/len(f))]:
  ck(math.isfinite(r[key]) and math.isclose(r[key],computed,rel_tol=1e-10,abs_tol=1e-12),'field aggregation '+key)
 ck(sum(int(float(v['modified_cells'])) for v in f)==r['modified_cells'],'count aggregate')
for r in n:
 ck(math.isclose(r['NFR百分比'],100*r['由对变错数']/r['评价记录数'],abs_tol=1e-12),'NFR denominator')
 ck(sum(r[k] for k in ['由对变错数','由错变对数','错误类别间变化数'])==int(um[r['用途评分ID']]['改变数量']),'flip decomposition')
for r in scores:
 v=xm[r['保护条件ID']];ck(float(r['归一化均值变化'])==v['normalized_mean_change'],'exact input join');ck(float(r['NFR百分比'])==nm[r['用途评分ID']]['NFR百分比'] if r['用途评分ID'] in nm else r['NFR百分比']=='','NFR join applicability')
at=rows(R/'reports/rp1_stage2_link_audit_v1/攻击结果引用.csv');by=collections.defaultdict(list)
for r in at:by[r['攻击载体ID']].append(r)
for r in a:
 rr=by[r['载体编号']];groups=collections.defaultdict(list)
 for v in rr:groups[v['攻击']].append(v)
 allok=all(v['纳入当前有效BER']=='True' for v in rr);ck((r['mBER'] is not None)==allok,'missing attack never zero-filled')
 ck(len(groups)==r['攻击类型数'],'attack family count')
 if allok:
  value=math.fsum(math.fsum(float(v['原记录BER']) for v in vs)/len(vs) for vs in groups.values())/len(groups)
  ck(math.isclose(value,r['mBER'],abs_tol=1e-14),'mBER independent formula')
for r in t:
 rr=[v for v in by[r['载体编号']] if v['攻击']==r['截取方式']];complete=all(v['纳入当前有效BER']=='True' for v in rr);ck((r['状态']=='已完成汇总')==complete,'retention completeness')
 if complete:
  passing=[float(v['实际保留比例']) for v in rr if float(v['原记录BER'])==0]+[1.0]
  ck(r['最小可恢复实际保留比例']==min(passing),'observed minimum only')
 else:ck(r['最小可恢复实际保留比例'] is None,'incomplete grid not reported complete')
for f in ['input_checks.json','classification_checks.json','attack_checks.json']:
 cc=read(f);ck(all(r['passed'] for r in cc),'saved raw result checks '+f)
for name,digest in read('source_manifest.json').items():ck(sha(R/name)==digest,'source integrity '+name)
summary=read('summary.json');ck(summary['new_experiments']==0,'no new experiment');ck(sum(r['mBER'] is not None for r in a)==160,'160 full mBER');ck(sum(r['状态']=='已完成汇总' for r in t)==224,'224 complete retention')
# Published examples must be backed by the joined predictions and frozen task scores.
r=nm['U0005'];ck((r['由对变错数'],r['由错变对数'])==(13,14),'published example');ck(float(um['U0005']['性能变化'])<0,'example F1 improves')
verify=dict(status='PASS',independent_checks=count,raw_result_comparison_checks=sum(len(read(f)) for f in ['input_checks.json','classification_checks.json','attack_checks.json']),source_files_unchanged=len(read('source_manifest.json')),formal_carriers=len(x),classification_scores=len(n),utility_join_rows=len(scores),complete_mber=160,complete_retention=224,new_experiments=0,scope='当前正式用途配置与已登记攻击集合；未覆盖的容量与接口单列',script_hashes={f:sha(R/f) for f in ['scripts/rp1/complete_saved_metrics_v2.py','scripts/rp1/publish_metric_completion_v2.py','scripts/rp1/verify_metric_completion_v2.py']})
(O/'verification.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2)+'\n');print(json.dumps(verify,ensure_ascii=False,indent=2),flush=True)
