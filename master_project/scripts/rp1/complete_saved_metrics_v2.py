"""Complete the report metrics from saved values and predictions only.
No embedding/extraction/attack/model implementation is imported or executed.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,csv,hashlib,collections,math,ast,argparse
from fractions import Fraction
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_metric_completion_20261123_v2'
SOURCES={};CACHE={};CHECKS=[]
MP={'dry_bean':'Dry Bean','htru2':'HTRU2','electricity':'Electricity','tourism':'Tourism','weekly':'周海温','daily':'日海温'};REV={v:k for k,v in MP.items()}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def track(p):
 p=R/p;name=str(p.relative_to(R))
 if name not in SOURCES:SOURCES[name]=digest(p)
 return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(track(p).open(encoding='utf-8-sig')))
def array(p,key=None):
 p=track(p)
 if key is None:return np.load(p,mmap_mode='r',allow_pickle=False)
 with np.load(p,allow_pickle=False) as z:return z[key].copy()
def save(n,x):
 O.mkdir(exist_ok=True);(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(n,rr):
 if not rr:return
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def check(name,a,b,src,atol=1e-10,rtol=1e-8):
 ok=bool(np.allclose(a,b,atol=atol,rtol=rtol));CHECKS.append(dict(check=name,source=src,passed=ok));assert ok,(name,src,a,b)
def write_sources():
 p=O/'source_manifest.json';old=json.loads(p.read_text()) if p.exists() else {};old.update(SOURCES);save('source_manifest.json',old)
def key(r):return (MP[r['task']],r['stage'],r.get('region',''),r['method'],float(r['alpha']))
def rowkey(r):return (r['数据集'],r['用途阶段'],r['区域'],r['实现版本'],float(r['强度α']))
def load_scope():
 read('configs/rp1/saved_metric_completion_v2.json')
 u=rows('reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv');return u,{r['保护条件ID']:r for r in u}
# Reuse only the pure data-context function from the frozen reader, not its top-level code.
src=track('scripts/rp1/complete_saved_metric_analysis_v1.py').read_text();node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='context');exec(compile(ast.Module(body=[node],type_ignores=[]),'<saved context reader>','exec'))
def preflight():
 _,formal=load_scope();old=read('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json')['inputs'];om={key(r):r for r in old if not r['zero']};templates={k[:-1]:v for k,v in om.items()};raw={r['id']:r for r in read('reports/midterm_20261123_v12/原始输入统计字段核对.json')};manifest=[]
 for cid,r in formal.items():
  k=rowkey(r);a=float(r['强度α']);tpl=om.get(k) or templates.get(k[:-1]);task=REV[r['数据集']]
  if tpl:
   host=tpl['carrier'].replace('/a'+str(tpl['alpha'])+'/', '/a'+str(a)+'/');source=tpl['source'].replace('/a'+str(tpl['alpha'])+'/', '/a'+str(a)+'/')
  else:
   source=raw[cid]['source'];host=str(Path(source).parent/('watermarked/carrier.csv' if task in ['dry_bean','htru2'] else 'observations.npy' if task=='weekly' else 'sst.npy'))
  assert (R/host).is_file(),(cid,host)
  assert (R/source).is_file(),(cid,source)
  transpose=task in ['electricity','tourism'] or (task in ['weekly','daily'] and 'rp1_task_supplement_' in host)
  manifest.append(dict(condition_id=cid,task=task,dataset=r['数据集'],stage=r['用途阶段'],region=r['区域'],method=r['实现版本'],algorithm=r['算法'],alpha=a,carrier=host,source=source,transpose=transpose,reuse_condition=tpl['condition'] if k in om else None,formal_protection_source=r['保护记录'],information_bits=int(r['消息信息位数'])))
 assert len(manifest)==408
 save('input_manifest.json',manifest);save('preflight.json',dict(status='PASS',formal_carriers=len(manifest),reuse=sum(x['reuse_condition'] is not None for x in manifest),compute=sum(x['reuse_condition'] is None for x in manifest),new_experiments=0));write_sources();print('preflight PASS',len(manifest),flush=True)
def inputs():
 manifest=read(str((O/'input_manifest.json').relative_to(R)));old=read('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json');oldrows={r['condition']:r for r in old['inputs']};oldfields=collections.defaultdict(list)
 for r in rows('reports/rp1_saved_metric_analysis_20261117_v1/输入指标_逐字段.csv'):oldfields[r['condition']].append(r)
 result=[];fields=[]
 for m in manifest:
  cid=m['condition_id'];rr=[];rec=read(m['source']);historical=rec.get('input_checks',{}).get('nrmse',rec.get('input_checks',{}).get('nrmse_all_fields_train_sd'))
  if m['reuse_condition']:
   c=m['reuse_condition'];v=oldrows[c]
   for r in oldfields[c]:
    z={k:(None if val in ['',None] else float(val)) for k,val in r.items() if k not in ['condition','field']};z['field']=r['field'];rr.append(z)
   assert len(rr)==v['fields'];status='复用同定义已计算结果'
  else:
   x,sd,valid,names,ids,orig=context(m['task'],m['stage'],m['region']);p=track(m['carrier'])
   if p.suffix=='.csv':
    with p.open() as f:cn=next(csv.reader(f))
    assert cn==names;y=np.loadtxt(p,delimiter=',',skiprows=1,dtype=np.float64)
    ip=p.parent/'row_ids.npy';assert ip.exists();assert np.array_equal(array(ip),ids)
   else:y=array(m['carrier']);y=y.T if m['transpose'] else y
   assert x.shape==y.shape and np.isfinite(y).all();assert valid is None or np.array_equal(x[~valid],y[~valid])
   for j in range(x.shape[1]):
    xx=np.asarray(x[:,j],dtype=np.float64);yy=np.asarray(y[:,j],dtype=np.float64)
    if valid is not None:xx=xx[valid[:,j]];yy=yy[valid[:,j]]
    de=yy-xx;dm=float(de.mean());dc=de-dm;dv=float(2*np.mean((xx-xx.mean())*dc)+np.mean(dc*dc));mse=float(np.mean(de*de));nc=int(np.count_nonzero(de));s=float(sd[j]);assert s>0 or nc==0
    rr.append(dict(field=names[j],n=len(xx),reference_sd=s,raw_mean=float(xx.mean()),mean_delta=dm,raw_variance=float(xx.var()),variance_delta=dv,mse=mse,modified_cells=nc,modified_fraction=nc/len(xx),normalized_mean_change=abs(dm)/s if s else None,normalized_variance_change=abs(dv)/s**2 if s else None,normalized_mse=mse/s**2 if s else None))
   checks=rec.get('input_checks',{})
   if 'mse_by_field' in checks:check('per-field MSE against raw result',[r['mse'] for r in rr],checks['mse_by_field'],cid,1e-10,1e-7)
   if 'rmse_by_field' in checks:check('per-field RMSE against raw result',np.sqrt([r['mse'] for r in rr]),checks['rmse_by_field'],cid,1e-10,1e-7)
   if checks.get('modified_cells') is not None:check('modified cells',sum(r['modified_cells'] for r in rr),checks['modified_cells'],cid,0,0)
   status='从保存数据补算';del y
  pos=[r for r in rr if r['reference_sd']>0];nrmse=float(np.sqrt(np.mean([r['normalized_mse'] for r in pos])));mu=float(np.mean([r['normalized_mean_change'] for r in pos]));var=float(np.mean([r['normalized_variance_change'] for r in pos]));modified=100*float(np.mean([r['modified_fraction'] for r in rr]));total=int(sum(r['n'] for r in rr));nc=int(sum(r['modified_cells'] for r in rr))
  if historical is not None:
   comparable=float(np.sqrt(sum(r['normalized_mse']*r['n'] for r in pos)/sum(r['n'] for r in pos))) if m['task']=='tourism' and m['stage']=='S2' else nrmse
   check('historical NRMSE aggregation',comparable,historical,cid,1e-10,1e-7)
  if m['reuse_condition']:
   for computed,k in [(nrmse,'U01_nrmse_field_equal'),(mu,'U02_mean_change'),(var,'U03_variance_change'),(modified,'U04_modified_percent_field_equal')]:check('reused '+k,computed,v[k],cid)
  result.append(dict(**m,NRMSE=nrmse,normalized_mean_change=mu,normalized_variance_change=var,modified_percent=modified,modified_cells=nc,total_cells=total,fields=len(rr),historical_NRMSE=historical,status=status))
  fields.extend(dict(condition_id=cid,**r) for r in rr)
  if len(result)%25==0:print('inputs',len(result),'/',len(manifest),flush=True)
 save('inputs.json',result);csvout('输入指标_全部正式配置.csv',result);csvout('输入指标_逐字段.csv',fields);save('input_checks.json',CHECKS);write_sources();print('inputs DONE',len(result),len(fields),flush=True)
def nfr():
 u,_=load_scope();old=read('reports/rp1_positive_loss_change_20261118_v1/results.json')['classification'];om={(MP[r['task']],r['stage'],r['method'],r['model'],float(r['alpha'])):r for r in old};out=[];changed=[];resolved={m['condition_id']:m['source'] for m in read(str((O/'input_manifest.json').relative_to(R)))}
 for r in u:
  if r['数据集'] not in ['Dry Bean','HTRU2']:continue
  k=(r['数据集'],r['用途阶段'],r['实现版本'],r['模型或程序'],float(r['强度α']));prev=om.get(k)
  path=prev['output_source'] if prev else str(Path(resolved[r['保护条件ID']]).parent/'watermarked'/r['模型或程序']/'paired_predictions.csv');pr=rows(path);predkey='candidate_prediction' if 'candidate_prediction' in pr[0] else 'watermarked_prediction'
  def code(a):
   try:return str(int(float(a)))
   except ValueError:return a
  truth=np.array([code(z['true_code']) for z in pr]);base=np.array([code(z['original_prediction']) for z in pr]);wm=np.array([code(z[predkey]) for z in pr]);n=len(pr);neg=(base==truth)&(wm!=truth);pos=(base!=truth)&(wm==truth);ch=base!=wm
  def macro(v):
   return float(np.mean([2*np.sum((v==c)&(truth==c))/(np.sum(v==c)+np.sum(truth==c)) for c in np.unique(truth)]))
  check('classification macroF1',100*(macro(base)-macro(wm)),float(r['性能变化']),r['用途评分ID']);check('classification changed count',int(ch.sum()),int(r['改变数量']),r['用途评分ID'],0,0);check('classification denominator',n,int(r['评分单元数']),r['用途评分ID'],0,0)
  value=100*float(neg.mean())
  if prev:check('existing NFR',value,prev['NFR_percent'],r['用途评分ID'])
  out.append(dict(用途评分ID=r['用途评分ID'],保护条件ID=r['保护条件ID'],数据集=r['数据集'],用途=r['用途阶段'],水印算法=r['算法'],实现版本=r['实现版本'],强度α=float(r['强度α']),模型=r['模型或程序'],评价记录数=n,由对变错数=int(neg.sum()),由错变对数=int(pos.sum()),错误类别间变化数=int((ch&(~neg)&(~pos)).sum()),NFR百分比=value,类别改变率百分比=100*float(ch.mean()),来源=path,计算状态='复用并核对' if prev else '从保存预测补算'))
  for j in np.flatnonzero(ch):changed.append(dict(用途评分ID=r['用途评分ID'],记录ID=pr[j]['row_id'],真实类别=truth[j],原始预测=base[j],含水印预测=wm[j],变化='由对变错' if neg[j] else '由错变对' if pos[j] else '错误类别间变化'))
 assert len(out)==552;save('classification.json',out);csvout('分类NFR_全部正式评分.csv',out);csvout('分类变化记录.csv',changed);save('classification_checks.json',CHECKS);write_sources();print('NFR DONE',len(out),'new',sum(r['计算状态']=='从保存预测补算' for r in out),flush=True)
def attacks():
 a=rows('reports/rp1_stage2_link_audit_v1/攻击结果引用.csv');car={r['载体编号']:r for r in rows('reports/rp1_six_dataset_robustness_protocol_20261122_v1/载体清单.csv')};idx={(r['carrier_id'],r['id']):r for r in read('reports/rp1_six_structural_robustness_20261122_v1/results_index.json')};group=collections.defaultdict(list)
 for r in a:group[r['攻击载体ID']].append(r)
 protocol=read('configs/rp1/saved_metric_completion_v2.json')['mber'];fam=[];summary=[];ret=[];gaps=[]
 for cid,ar in group.items():
  c=car[cid];ds=c['数据集'];expected=['noise','quantization','delete_random']+(['crop_time','crop_space'] if ds in ['周海温','日海温'] else ['crop_records_center'] if ds in ['Dry Bean','HTRU2'] else ['crop_time']);means={};allcomplete=True
  meta=dict(载体编号=cid,数据集=ds,用途=c['用途阶段'],区域=c['区域'],水印类型='失真水印' if c['类型']=='修改型' else '无失真水印',水印算法=c['算法'],实现版本=c['实现版本'],信息位数=int(c['信息位数']),强度α=c['强度α'])
  for attack in expected:
   rr=[r for r in ar if r['攻击']==attack];grid=protocol['numeric_grid'] if attack in ['noise','quantization'] else protocol['deletion_grid'] if attack=='delete_random' else protocol['crop_retained_grid'];assert len(rr)==len(grid) and {float(r['强度']) for r in rr}==set(grid)
   valid=[r for r in rr if r['纳入当前有效BER']=='True'];values=[]
   for r in valid:
    src=read(r['结果来源']);rec=src.get('recovery');assert rec is not None,(cid,r['结果来源']);n=int(r['消息信息位数']);assert rec['information_bits']==n
    value=Fraction(rec['errors'],n);check('BER record',float(value),float(r['原记录BER']),r['攻击条件ID'],1e-14,0);values.append(value)
   complete=len(valid)==len(rr);allcomplete &=complete;mean=sum(values,Fraction())/len(values) if values else None
   if complete:means[attack]=mean
   fam.append(dict(**meta,攻击类型=attack,登记档位=len(rr),有效档位=len(valid),完整=complete,已完成档位平均BER=float(mean) if mean is not None else None))
   for r in rr:
    if r['纳入当前有效BER']!='True':gaps.append(dict(**meta,攻击类型=attack,强度=r['强度'],状态=r['状态'],原因=r['原因'],来源=r['结果来源'],攻击条件ID=r['攻击条件ID']))
   if attack.startswith('crop'):
    passing=[(1.,None)] if float(c['无攻击BER'])==0 else [];verified=[]
    for r in valid:
     sel=idx[(cid,r['攻击条件ID'])];actual=sel['retained_units']/sel['original_units'];check('actual retention',actual,float(r['实际保留比例']),r['攻击条件ID'],1e-14,0)
     ber=float(r['原记录BER']);verified.append((actual,ber));
     if ber==0:passing.append((actual,r))
    minimum=min(passing,key=lambda x:x[0]) if passing else None;observed=minimum[0] if minimum else None
    ordered=sorted(verified);nonmono=any(b1==0 and b2>0 for (q1,b1),(q2,b2) in zip(ordered,ordered[1:]))
    lowpass=bool(valid and any(float(r['强度'])==min(grid) and float(r['原记录BER'])==0 for r in valid))
    ret.append(dict(**meta,截取方式=attack,已测有效档位=len(valid),登记档位=len(grid),最小可恢复实际保留比例=observed if complete else None,已验证的最小保留比例=observed if valid else None,最低测试档通过=lowpass,恢复非单调=nonmono,状态='已完成汇总' if complete else '接口或历史结果缺口；未完成',解释='最低测试档仍完整恢复，恢复边界未探明' if complete and lowpass else '已测截取均未完整恢复，仅完整数据通过' if complete and observed==1 else '固定截取方式下已测网格内的最小值' if complete else '保留已验证结果，不报告完整网格最小值',最小值证据=minimum[1]['结果来源'] if minimum and minimum[1] else c['保护记录']))
  total=sum(means.values(),Fraction())/len(expected) if allcomplete else None
  summary.append(dict(**meta,攻击类型数=len(expected),攻击集合='、'.join(expected),完整攻击条件数=sum(r['纳入当前有效BER']=='True' for r in ar),登记攻击条件数=len(ar),mBER=float(total) if total is not None else None,精确mBER=str(total) if total is not None else '',状态='完整攻击集合已汇总' if allcomplete else '攻击集合不完整，不计算mBER',说明='CuiXu2020特征退化，单列诊断，不参与推荐' if c['算法']=='CuiXu2020' else '同数据、用途、消息长度和攻击集合内比较'))
 # The earlier HTRU2 summary keeps its exact original attack set.
 previous=read('reports/rp1_htru2_mber_20261118_v1/summary.json')
 for p in previous:
  z=[r for r in summary if r['数据集']=='HTRU2' and r['用途']=='S1' and r['实现版本']==p['method']]
  assert len(z)==1
  if z[0]['mBER'] is not None:check('HTRU2 existing mBER',z[0]['mBER'],p['mBER'],p['method'],1e-14,0)
  # Some older receivers used a different ID policy; retained historical output remains diagnostic.
 save('attack_summary.json',summary);save('retention.json',ret);csvout('多攻击平均误码率.csv',summary);csvout('各类攻击平均误码率.csv',fam);csvout('最小可恢复数据保留比例.csv',ret);csvout('提取接口与攻击结果缺口.csv',gaps);save('attack_checks.json',CHECKS);write_sources();print('attacks DONE',len(summary),'complete mBER',sum(r['mBER'] is not None for r in summary),'retention',sum(r['状态']=='已完成汇总' for r in ret),'/',len(ret),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','inputs','nfr','attacks']);args=parser.parse_args();O.mkdir(exist_ok=True);globals()[args.stage]()
