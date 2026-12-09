"""Second batch: wait for numeric verification, then one-shot structural attacks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time,json,csv,hashlib,signal,traceback,subprocess,concurrent.futures,collections,html
from pathlib import Path
import numpy as np
import robustness_six_numeric_adapter_v1 as base
import robustness_structural_adapter_v1 as ad
from run_six_numeric_robustness_v1 import dump,sha,rd,rel,rows
from benchmark_contract_v1 import require_admission,score_information_bits
R=base.R;FIRST=R/'reports/rp1_six_numeric_robustness_20261122_v1';O=R/'reports/rp1_six_structural_robustness_20261122_v1';CFG=R/'configs/rp1/six_structural_robustness_execution_v1.json'

def claim(p,data):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(data,f,ensure_ascii=False)

def load_selection(c):
 with np.load(R/c['selection_file'],allow_pickle=False) as z:return {k:z[k] for k in z.files}

def prepare():
 assert not (O/'manifest.json').exists(),'Already frozen';O.mkdir(exist_ok=True)
 planned=rows(R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1/攻击条件清单.csv')
 sourcejobs=rd(FIRST/'jobs.json');hashes={};jobs=[];scopes={};cache={}
 def protect(p,h=None):
  p=R/p if not Path(p).is_absolute() else Path(p);k=rel(p)
  if k not in cache:cache[k]=sha(p)
  if h is not None:assert cache[k]==h,k
  hashes[k]=cache[k];return cache[k]
 for job in sourcejobs:
  c=job['carrier'];v=base.load(c);entry=require_admission(v['impl'],v['dataset'],v['stage']);s=ad.scope(v,c)
  for p,h in job['input_hashes'].items():protect(p,h)
  for p,h in entry['approved_source_sha256'].items():protect(p,h)
  if s not in scopes:
   ss={};path=O/'selections'/hashlib.sha256(s.encode()).hexdigest()[:16];path.mkdir(parents=True,exist_ok=True)
   for p in ad.selections(v,c):
    arrays={k:p.pop(k) for k in ['flat','rows','cols'] if k in p};fn=path/(p['attack']+'_'+format(p['level'],'g')+'.npz');np.savez_compressed(fn,**arrays)
    count=len(arrays['flat']) if 'flat' in arrays else len(arrays['rows']) if p['unit'] in ['记录','时间点'] else len(arrays['cols'])
    p.update(selection_file=rel(fn),selection_sha256=protect(fn),retained_units=count,actual_retained_fraction=count/p['original_units'])
    ss[(p['attack'],p['level'])]=p
   scopes[s]=ss
  limit=ad.receiver_limit(v);conditions=[];seen={}
  for p in planned:
   if p['载体编号']!=job['id'] or p['优先级']!='第二批':continue
   attack=p['攻击'];level=float(p['攻击强度']);sel=scopes[s][attack,level];hist=p['历史记录'];status='new';ber=None;reason=None
   if hist:
    h=rd(R/hist);protect(hist);rec=h.get('recovery')
    if rec:
     payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:v['bits']//8]
     assert score_information_bits(rec['extracted_bits'],payload)==rec
     assert h.get('attack')==attack
     hl=h.get('level',h.get('target_retained_percent',0)/100);assert float(hl)==level
     status='reused';ber=rec['ber']
     if v['name'] in ['QIM','NSHGW'] and 'rp1_robustness_20261115_v1/' in hist:status='historical_regrouping_diagnostic';reason='历史接收器按剩余数据重分组，仅作诊断'
     af=R/(h.get('saved_attacked_array') or h.get('attacked_file')) if (h.get('saved_attacked_array') or h.get('attacked_file')) else (R/hist).parent/'attacked.npy'
     ah=h.get('attacked_sha256',h.get('saved_attacked_sha256',h.get('hashes',{}).get('attacked.npy')))
     if ah:
      protect(af,ah)
      with np.load(R/sel['selection_file'],allow_pickle=False) as az:ss={k:az[k] for k in az.files}
      expected=ad.compact(v,ss);saved=np.load(af,allow_pickle=False)
      if v['route']=='k1' and saved.ndim==2 and saved.shape[1]==len(v['ix']) and saved.shape!=expected.shape:expected=expected[:,v['ix']]
      if saved.size!=expected.size or not np.array_equal(saved.ravel(),expected.ravel()):
       status='historical_subset_mismatch_no_retry';reason='历史攻击数据与本批登记子集不一致，保留历史分数但不并入当前有效BER'
     else:
      status='historical_evidence_incomplete_no_retry';reason='缺少可核验的历史攻击数据哈希，不重复执行'

    else:status='historical_unavailable_no_retry';reason=h.get('reason',h.get('status','historical non-result'))
   elif limit:status='interface_unsupported';reason=limit
   elif sel['retained_units']==0:status='empty_subset';reason='空间截取未保留登记的观测位置'
   # Equal actual subsets of the same attack are not additional trials.
   sig=(attack,sel['selection_sha256'])
   alias=None
   if status=='new' and sig in seen:status='identical_subset_reference';alias=seen[sig]
   if status in ['new','reused']:seen[sig]=p['条件编号']
   conditions.append(dict(id=p['条件编号'],**sel,status=status,source=hist or None,ber=ber,reason=reason,alias_of=alias))
  jobs.append(dict(id=job['id'],carrier=c,dataset=v['dataset'],stage=v['stage'],bits=v['bits'],scope=s,shape=list(v['x'].shape),carrier_sha256=job['carrier_sha256'],input_hashes=job['input_hashes'],conditions=conditions,receiver_limit=limit))
  print(job['id'],c['数据集'],c['算法'],dict(collections.Counter(p['status'] for p in conditions)),flush=True)
 for p in [Path(__file__),R/'scripts/rp1/robustness_structural_adapter_v1.py',R/'scripts/rp1/test_robustness_structural_v1.py',R/'scripts/rp1/robustness_six_numeric_adapter_v1.py',R/'scripts/rp1/run_six_numeric_robustness_v1.py',R/'configs/rp1/six_dataset_robustness_protocol_v1.json',R/'configs/rp1/benchmark_registry_v1.json',FIRST/'jobs.json',R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1/攻击条件清单.csv',R/'reports/rp1_tourism_training_20261116_v1/public_metadata.npz']:protect(p)
 cfg=dict(version='1.0',execution_authorized=True,authorization='用户要求本批结束核验汇总后接着完成第二批全部删除和截取攻击',workers=6,per_condition_timeout_seconds=3600,single_execution=True,automatic_retry=False,output=rel(O),predecessor=rel(FIRST),gate='batch_completed and verification passed and numeric handoff summary verified; errors retained, not retried',rules='六数据全部登记条件审查；历史结果复用；不增加原值、删前ID集合或填充值帮助提取；缺乏原生紧凑接口明确列出，不能充作已完成BER；不新增嵌入、注册、训练、预测',receiver_profile='structural-public-coordinate-v1',numeric_errors='14个SCPW主键类型异常保留，不自动修复补测')
 dump(CFG,cfg);protect(CFG);dump(O/'jobs.json',jobs);protect(O/'jobs.json');dump(O/'manifest.json',dict(files=hashes))
 counts=dict(collections.Counter(c['status'] for j in jobs for c in j['conditions']));dump(O/'preflight.json',dict(status='prepared',carriers=len(jobs),conditions=sum(counts.values()),counts=counts,source_files=len(hashes),real_extractions=0,synthetic_test='synthetic_tests.json'))
 report();print(rd(O/'preflight.json'),flush=True)

def worker(cid):
 cfg=rd(CFG);j=next(j for j in rd(O/'jobs.json') if j['id']==cid);dest=O/'conditions'/cid
 claim(dest/'worker_started.json',dict(time=time.time(),pid=os.getpid()))
 for p,h in j['input_hashes'].items():assert sha(R/p)==h,p
 v=base.load(j['carrier']);require_admission(v['impl'],v['dataset'],v['stage']);meta=ad.receiver_metadata(v)
 assert 'x' not in meta and 'rec' not in meta
 payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:j['bits']//8]
 def timeout(*a):raise TimeoutError('Registered one-hour extraction/attack limit')
 signal.signal(signal.SIGALRM,timeout)
 for c in j['conditions']:
  if c['status']!='new':continue
  folder=dest/c['id'];identity=dict(carrier_sha256=j['carrier_sha256'],receiver=v['impl'],stage=v['stage'],attack=c['attack'],subset=c['selection_sha256'])
  fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
  claim(R/'reports/rp1_execution_claims_v1/robustness_six_structural'/(fingerprint+'.json'),dict(identity=identity,destination=rel(folder)))
  claim(folder/'started.json',dict(time=time.time()));t=time.time();r=dict(**c,dataset=j['carrier']['数据集'],method=v['impl'],algorithm=j['carrier']['算法'],stage=j['stage'],region=j['carrier']['区域'],carrier_id=cid,information_bits=j['bits'],watermark_type=j['carrier']['类型'])
  signal.alarm(cfg['per_condition_timeout_seconds'])
  try:
   assert sha(R/c['selection_file'])==c['selection_sha256'];sel=load_selection(c);y=ad.compact(v,sel)
   assert np.isfinite(y).all();np.save(folder/'attacked.npy',y,allow_pickle=False);received=np.load(folder/'attacked.npy',allow_pickle=False);assert np.array_equal(received,y)
   bits=ad.receive(meta,received,sel);rec=score_information_bits(bits,payload)
   r.update(status='completed',ber=rec['ber'],recovery=rec,attacked_sha256=sha(folder/'attacked.npy'),shape=list(received.shape),receiver_profile='structural-public-coordinate-v1')
  except Exception as e:r.update(status='execution_error',reason=str(e),traceback=traceback.format_exc())
  finally:signal.alarm(0)
  r['seconds']=time.time()-t;dump(folder/'result.json',r);print(cid,c['id'],r['status'],r.get('ber'),flush=True)
 dump(dest/'worker_completed.json',dict(time=time.time()))

def report():
 result=[];failed={x['id'] for x in rd(O/'worker_outcomes.json') if x['exit_code']!=0} if (O/'worker_outcomes.json').exists() else set()
 for j in rd(O/'jobs.json'):
  for c in j['conditions']:
   r=dict(dataset=j['carrier']['数据集'],algorithm=j['carrier']['算法'],method=j['carrier']['实现版本'],stage=j['stage'],region=j['carrier']['区域'],watermark_type=j['carrier']['类型'],carrier_id=j['id'],**c)
   p=O/'conditions'/j['id']/c['id']/'result.json'
   if p.exists():r.update(rd(p));r['result_path']=rel(p)
   elif c['status']=='new':r['status']='worker_failed_no_retry' if j['id'] in failed else 'running' if (p.parent/'started.json').exists() else 'queued'
   result.append(r)
 counts=dict(collections.Counter(r['status'] for r in result));dump(O/'results_index.json',result)
 dump(O/'progress.json',dict(time=time.time(),total=len(result),counts=counts,dataset_counts={d:dict(collections.Counter(r['status'] for r in result if r['dataset']==d)) for d in dict.fromkeys(r['dataset'] for r in result)}))
 keys=['id','carrier_id','dataset','algorithm','method','stage','region','watermark_type','attack','level','unit','retained_units','original_units','actual_retained_fraction','status','ber','reason','source','result_path']
 with (O/'结果.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(result)
 return counts

def summarize(path,title):
 """Read-only aggregation, no decoding. Do not average across missing conditions."""
 data=rd(path/'results_index.json');groups=collections.defaultdict(list)
 # Numeric records use method implementation for new rows and family for reused rows;
 # normalize through carrier IDs from frozen jobs before grouping.
 jobs={j['id']:j for j in rd(path/'jobs.json')}
 for r in data:
  c=jobs[r['carrier_id']]['carrier'];r['algorithm']=c['算法'];r['watermark_type']=c['类型'];r['dataset']=c['数据集'];r['stage']=c['用途阶段'];r['region']=c['区域'];r['alpha']=c['强度α'];r['information_bits']=c['信息位数'];r['embedding_nrmse']=c['嵌入NRMSE']
  groups[(r['dataset'],r['stage'],r['region'],r['watermark_type'],r['algorithm'],r['attack'])].append(r)
 tab=[]
 for k,rs in groups.items():
  good=[r['ber'] for r in rs if r['status'] in ['completed','reused'] and r.get('ber') is not None]
  tab.append(dict(zip(['数据集','用途阶段','区域','水印类型','算法','攻击方式'],k),目标条件=len(rs),有效BER条件=len(good),状态分布=str(dict(collections.Counter(r['status'] for r in rs))),最小BER=min(good) if good else None,最大BER=max(good) if good else None,网格平均BER=sum(good)/len(good) if len(good)==len(rs) else None))
 errors=[{k:r.get(k) for k in ['id','dataset','algorithm','stage','region','attack','beta','level','status','reason','result_path']} for r in data if r['status']=='execution_error']
 dump(path/'summary.json',dict(title=title,condition_count=len(data),counts=dict(collections.Counter(r['status'] for r in data)),groups=tab,execution_errors=errors,interpretation='范围限于已测固定条件；不把单次BER称为成功概率；平均BER仅在同组网格完整时报告；异常和接口限制不赋BER；零水印单列；未重新提取'))
 from openpyxl import Workbook
 wb=Workbook();ws=wb.active;ws.title='分组汇总';ws.append(list(tab[0]));[ws.append(list(r.values())) for r in tab]
 ws=wb.create_sheet('逐条件');keys=['id','dataset','algorithm','stage','region','watermark_type','alpha','information_bits','embedding_nrmse','attack','beta','level','status','ber','reason','source','result_path'];ws.append(keys)
 for r in data:ws.append([r.get(k) for k in keys])
 wb.save(path/(title+'.xlsx'))
 def table(rs):
  if not rs:return '<p>无。</p>'
  return '<table><tr>'+''.join('<th>'+html.escape(str(k))+'</th>' for k in rs[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape('—' if v is None else str(v))+'</td>' for v in r.values())+'</tr>' for r in rs)+'</table>'
 body='<html lang="zh-CN"><meta charset="utf-8"><style>body{font:16px/1.6 sans-serif;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}h1,h2{color:black}</style><h1>'+title+'</h1><p>本表按数据集、用途阶段、区域和水印类型分别汇总。每个条件只执行一次，历史结果复用；错误与接口限制保留，不作为BER。零水印不与修改型水印混合排名；CuiXu2020的特征退化结果只作诊断。修改型水印沿用已存α=0.01条件；相同α不代表实测失真或冗余相同。消息长度和嵌入NRMSE列于Excel逐条件表。Tourism以ETS完整历史为准，两用途共用攻击结果。这里只引用攻击前用途证据，不评价攻击后的下游任务。</p><p>当前状态：'+html.escape(str(rd(path/'progress.json')['counts']))+'</p><p>有效BER条件数不等于全部计划条件均已完成。网格不完整时不计算平均BER；范围与接口限制见逐条件表。</p><p><a href="'+title+'.xlsx">下载Excel</a> · <a href="结果.csv">逐条件CSV</a> · <a href="verification.json">保存结果核验</a></p><h2>执行异常</h2>'+table(errors)+'<h2>分组结果</h2>'+table(tab)+'</html>'
 (path/(title+'.html')).write_text(body)
 dump(path/'handoff_summary.json',dict(status='written',time=time.time(),rows=len(data),errors=len(errors),report=rel(path/(title+'.html')),workbook=rel(path/(title+'.xlsx')),summary_sha256=sha(path/'summary.json')))

def verify():
 checked=0
 for j in rd(O/'jobs.json'):
  v=None
  for c in j['conditions']:
   p=O/'conditions'/j['id']/c['id']/'result.json'
   if c['status']!='new':continue
   assert p.exists(),'Unfinished '+str(p);r=rd(p)
   assert r['status'] in ['completed','execution_error']
   if r['status']!='completed':continue
   payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:j['bits']//8]
   assert score_information_bits(r['recovery']['extracted_bits'],payload)==r['recovery']
   assert sha(p.parent/'attacked.npy')==r['attacked_sha256']
   if v is None:v=base.load(j['carrier'])
   # Independently confirm saved attack is exactly the retained source subset.
   sel=load_selection(c);a=np.load(p.parent/'attacked.npy',allow_pickle=False)
   expected=v['x'].ravel()[sel['flat']] if 'flat' in sel else v['x'][sel['rows'][:,None],sel['cols'][None,:]]
   assert np.array_equal(a,expected);checked+=1
 for p,h in rd(O/'manifest.json')['files'].items():assert sha(R/p)==h,p
 dump(O/'verification.json',dict(status='passed',new_results_verified=checked,source_files_unchanged=len(rd(O/'manifest.json')['files']),repeat_extractions=0,scope='核对保存信息位、攻击子集及冻结文件；不表示所有条件均取得有效BER'))

def run():
 cfg=rd(CFG);assert cfg['execution_authorized'];assert rd(O/'synthetic_tests.json')['status']=='passed'
 assert rd(FIRST/'verification.json')['status']=='passed';assert (FIRST/'batch_completed.json').exists();assert (FIRST/'handoff_summary.json').exists()
 for p,h in rd(O/'manifest.json')['files'].items():assert sha(R/p)==h,p
 claim(O/'batch_started.json',dict(time=time.time(),pid=os.getpid(),workers=cfg['workers']))
 jobs=[j for j in rd(O/'jobs.json') if any(c['status']=='new' for c in j['conditions'])]
 # Long carriers first, with other workers consuming smaller jobs concurrently.
 jobs.sort(key=lambda j:np.prod(j['shape'])*sum(c['status']=='new' for c in j['conditions']),reverse=True)
 def launch(j):
  (O/'logs').mkdir(exist_ok=True)
  with (O/'logs'/(j['id']+'.log')).open('x') as log:p=subprocess.run([sys.executable,__file__,'worker',j['id']],cwd=R,stdout=log,stderr=subprocess.STDOUT)
  return dict(id=j['id'],exit_code=p.returncode)
 outcomes=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
  pending={pool.submit(launch,j):j['id'] for j in jobs}
  while pending:
   done,_=concurrent.futures.wait(pending,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    cid=pending.pop(f)
    try:outcomes.append(f.result())
    except Exception as e:outcomes.append(dict(id=cid,exit_code=-1,reason=str(e)))
   dump(O/'worker_outcomes.json',outcomes);report();print('structural workers',len(outcomes),'/',len(jobs),flush=True)
 counts=report();dump(O/'batch_completed.json',dict(time=time.time(),counts=counts,status='finished_with_explicit_gaps' if any(k not in ['reused','completed','identical_subset_reference'] for k in counts) else 'completed'))
 verify();summarize(O,'六数据删除与截取实验汇总')
 dump(O/'continuation_status.json',dict(status='finished',time=time.time(),counts=counts))

def chain():
 claim(O/'continuation_started.json',dict(time=time.time(),pid=os.getpid()))
 waiting_since=time.time()
 while not ((FIRST/'batch_completed.json').exists() and (FIRST/'verification.json').exists()):
  if time.time()-waiting_since>24*3600:raise TimeoutError('Numeric gate unavailable after24hours; no experiments retried')
  if (FIRST/'batch_completed.json').exists() and time.time()-(FIRST/'batch_completed.json').stat().st_mtime>1800:raise RuntimeError('Numeric run ended but verification unavailable after30minutes')
  dump(O/'continuation_status.json',dict(status='waiting_for_numeric_completion_and_verification',time=time.time(),numeric_counts=rd(FIRST/'progress.json')['counts']))
  print('waiting for numeric completion and verification',flush=True);time.sleep(30)
 assert rd(FIRST/'verification.json')['status']=='passed'
 summarize(FIRST,'六数据噪声与量化核验汇总')
 dump(O/'continuation_status.json',dict(status='numeric_summarized_starting_structural',time=time.time()))
 run()

if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'report'
 if mode=='prepare':prepare()
 elif mode=='worker':worker(sys.argv[2])
 elif mode=='chain':
  try:chain()
  except Exception as e:dump(O/'continuation_status.json',dict(status='stopped_no_retry',reason=str(e),traceback=traceback.format_exc(),time=time.time()));raise
 elif mode=='run':run()
 elif mode=='verify':verify()
 else:print(report())
