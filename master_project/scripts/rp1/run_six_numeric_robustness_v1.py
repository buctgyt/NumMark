"""Governed once-only numerical attacks; no embedding, training, or registration."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import csv,json,hashlib,sys,time,traceback,inspect,subprocess,concurrent.futures,signal,html
import numpy as np
import robustness_six_numeric_adapter_v1 as ad
from benchmark_contract_v1 import require_admission,score_information_bits
R=ad.R;CFG=R/'configs/rp1/six_numeric_robustness_execution_v1.json'
O=R/'reports/rp1_six_numeric_robustness_20261122_v1'
def rd(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rel(p):return str(Path(p).relative_to(R))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def prepare():
 assert not (O/'batch_started.json').exists();O.mkdir(exist_ok=True)
 C=rows(R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1/载体清单.csv')
 planned=rows(R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1/攻击条件清单.csv')
 first=rd(R/'reports/rp1_robustness_numeric_start_20261122_v1/results.json')
 jobs=[];audit=[];allhash={};cache={}
 def protect(p,expected=None):
  p=R/p if not Path(p).is_absolute() else Path(p);rp=rel(p)
  if rp not in cache:cache[rp]=sha(p)
  if expected:assert cache[rp]==expected,'Hash mismatch '+rp
  allhash[rp]=cache[rp];return cache[rp]
 # Snapshot historical execution references; do not use mutable current entry as evidence.
 for p in ['configs/rp1/benchmark_registry_v1.json','configs/rp1/six_dataset_robustness_protocol_v1.json','reports/rp1_six_dataset_robustness_protocol_20261122_v1/载体清单.csv','reports/rp1_six_dataset_robustness_protocol_20261122_v1/攻击条件清单.csv']:protect(p)
 for c in C:
  cid=c['载体编号'];t=time.time()
  try:
   v=ad.load(c);e=require_admission(c['实现版本'],v['dataset'],v['stage'])
   for f,h in e['approved_source_sha256'].items():protect(f,h)
   hashes={f:protect(f) for f in set(v['files'])}
   # Native saved artifacts provide output hash evidence where recorded.
   for f,h in v['rec'].get('protected_files',{}).items():
    if f in hashes:protect(f,h)
   carrier=c['已定位载体文件'].split(' | ')[0]
   for key in ['csv_sha256','carrier_sha256','watermarked_sha256']:
    expected=v['rec'].get(key,v['rec'].get('input_checks',{}).get(key))
    if expected:protect(carrier,expected)
   for n in ['artifacts.json']:
    if (R/c['产物目录']/n).exists():
     art=rd(R/c['产物目录']/n)
     for f,h in art.items():
      path=str(Path(c['产物目录'])/f)
      if path in hashes:protect(path,h)
   # Verify dispatch signatures without executing any extraction on clean data.
   orig=ad.module;calls=[]
   class Stub:
    def __init__(self,name):self.name=name
    def __getattr__(self,fn):
     real=getattr(orig(self.name),fn)
     def call(*args,**kwargs):
      inspect.signature(real).bind(*args,**kwargs);calls.append(self.name+'.'+fn)
      b=np.zeros(v['bits'],np.int8)
      if fn in ['qim_extract','li_extract','decode'] or self.name in ['task_supplement_adapter_v1','forecast_five_adapter_v1']:return b
      return {'bits':b,'paper_bits':b}
     return call
   ad.module=lambda name:Stub(name)
   try:mockbits=ad.receive(v,v['x']);assert len(mockbits)==v['bits'] and len(calls)==1
   finally:ad.module=orig
   # Existing S1/S3 attacks use the original saved shared noise field. S2 uses one scope-specific field.
   nf=R/'reports/rp1_robustness_20261115_v1/datasets'/v['dataset']/'noise.npy'
   noise_file=rel(nf) if v['stage'] in ['S1','S3'] and nf.exists() else None
   if noise_file:
    z=np.load(nf,mmap_mode='r');assert z.shape==v['x'].shape;hashes[noise_file]=protect(nf)
   scope=v['dataset']+'/'+v['stage'];seed=int.from_bytes(hashlib.sha256(f'20261112/{scope}/gaussian'.encode()).digest()[:8],'big')
   conditions=[]
   for x in planned:
    if x['载体编号']!=cid or x['攻击'] not in ['noise','quantization']:continue
    historical=x['历史记录'];state='new';beta=float(x['攻击强度']);ber=None;ref=None
    newfirst=next((q for q in first if q['source']==c['产物目录'] and q['attack']==x['攻击'] and q['beta']==beta),None)
    if newfirst:
     historical='reports/rp1_robustness_numeric_start_20261122_v1/conditions/'+newfirst['dataset']+'/'+newfirst['method']+'/'+x['攻击']+'_'+format(beta,'g')+'/result.json'
    if historical:
     h=rd(R/historical);protect(historical);rec=h.get('recovery')
     if rec:
      expected=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:v['bits']//8],np.uint8))
      assert len(rec['extracted_bits'])==v['bits'];assert int(np.count_nonzero(np.asarray(rec['extracted_bits'])!=expected))==rec['errors'];assert rec['ber']==rec['errors']/v['bits']
      assert h.get('attack')==x['攻击'] and float(h.get('level',h.get('beta')))==beta
      af=(R/historical).parent/'attacked.npy'
      if h.get('attacked_sha256'):protect(af,h['attacked_sha256'])
      state='reused';ber=rec['ber']
     else:state='historical_unavailable_no_retry'
     ref=historical
    conditions.append(dict(id=x['条件编号'],attack=x['攻击'],beta=beta,status=state,source=ref,ber=ber))
   assert len(conditions)==14
   job=dict(id=cid,carrier=c,input_hashes=hashes,shape=list(v['x'].shape),dataset=v['dataset'],stage=v['stage'],bits=v['bits'],noise_file=noise_file,noise_seed=seed,scope=scope,conditions=conditions,receiver_call=calls[0],carrier_sha256=protect(carrier))
   jobs.append(job);audit.append(dict(id=cid,dataset=c['数据集'],algorithm=c['算法'],stage=v['stage'],status='ready',receiver=calls[0],new=sum(z['status']=='new' for z in conditions),reused=sum(z['status']=='reused' for z in conditions),seconds=time.time()-t))
   print(cid,c['数据集'],c['算法'],'ready',audit[-1]['new'],flush=True)
  except Exception as ex:
   audit.append(dict(id=cid,dataset=c['数据集'],algorithm=c['算法'],stage=c['用途阶段'],status='blocked',reason=str(ex),traceback=traceback.format_exc()));print(cid,'BLOCKED',str(ex),flush=True)
  dump(O/'interface_audit.json',audit)
 for f in [Path(__file__),R/'scripts/rp1/robustness_six_numeric_adapter_v1.py']:protect(f)
 cfg=dict(version='1.0',execution_authorized=True,authorization='用户2026-11-22明确要求核对其余接口与历史结果并尽量一次性启动六数据噪声、量化实验',workers=6,per_condition_timeout_seconds=3600,single_execution=True,automatic_retry=False,levels=[.001,.002,.005,.01,.02,.05,.1],rules='固定消息密钥与既有接收端；不重新嵌入注册拟合预测；各条件一次；失败保留不自动重试；只攻击公共候选数值；原生最终位评分，擦除计错；接口缺口单列',output=rel(O))
 dump(CFG,cfg);protect(CFG);dump(O/'jobs.json',jobs);protect(O/'jobs.json');dump(O/'manifest.json',dict(files=allhash))
 dump(O/'preflight.json',dict(status='ready' if jobs else 'blocked',carriers=len(C),ready=len(jobs),blocked=len(C)-len(jobs),new=sum(t['status']=='new' for j in jobs for t in j['conditions']),reused=sum(t['status']=='reused' for j in jobs for t in j['conditions']),historical_unavailable=sum(t['status']=='historical_unavailable_no_retry' for j in jobs for t in j['conditions']),clean_extractions=0,source_files=len(allhash)))
 print(json.dumps(rd(O/'preflight.json'),ensure_ascii=False),flush=True)

def worker(cid):
 cfg=rd(CFG);job=next(j for j in rd(O/'jobs.json') if j['id']==cid);dest=O/'conditions'/cid;dest.mkdir(parents=True,exist_ok=True)
 with (dest/'worker_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),time=time.time()),f)
 for p,h in job['input_hashes'].items():assert sha(R/p)==h,p
 v=ad.load(job['carrier']);require_admission(v['impl'],v['dataset'],v['stage']);x=v['x'];mask=v['mask'];scale=np.broadcast_to(v['sd'],x.shape)
 noise=np.load(R/job['noise_file'],mmap_mode='r') if job['noise_file'] else np.random.Generator(np.random.PCG64(job['noise_seed'])).standard_normal(x.shape)
 payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:v['bits']//8]
 def timeout(*args):raise TimeoutError('Registered one-hour extraction/attack limit')
 signal.signal(signal.SIGALRM,timeout)
 for c in job['conditions']:
  if c['status']!='new':continue
  folder=dest/c['id'];folder.mkdir(exist_ok=True)
  identity=dict(carrier_sha256=job['carrier_sha256'],receiver=v['impl'],stage=v['stage'],attack=c['attack'],beta=c['beta'],scope=job['scope'])
  claim=R/'reports/rp1_execution_claims_v1/robustness_six_numeric'/ (hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()+'.json');claim.parent.mkdir(exist_ok=True)
  with claim.open('x') as f:json.dump(dict(identity=identity,destination=rel(folder)),f)
  with (folder/'started.json').open('x') as f:json.dump(dict(time=time.time()),f)
  t=time.time();r=dict(**c,dataset=job['carrier']['数据集'],method=v['impl'],stage=v['stage'],region=job['carrier']['区域'],carrier_id=cid,information_bits=v['bits'])
  signal.alarm(cfg['per_condition_timeout_seconds'])
  try:
   y=x.copy();b=c['beta']
   if c['attack']=='noise':y[mask]=x[mask]+b*scale[mask]*noise[mask]
   else:d=b*scale[mask];y[mask]=d*np.rint(x[mask]/d)
   assert np.isfinite(y).all() and np.array_equal(y[~mask],x[~mask])
   np.save(folder/'attacked.npy',y,allow_pickle=False);received=np.load(folder/'attacked.npy',allow_pickle=False);assert np.array_equal(y,received)
   bits=ad.receive(v,received);rec=score_information_bits(bits,payload)
   r.update(status='completed',ber=rec['ber'],recovery=rec,attacked_sha256=sha(folder/'attacked.npy'),attack_nrmse=float(np.sqrt(np.mean(((received[mask]-x[mask])/scale[mask])**2))),negative_cells=int((received<0).sum()))
  except Exception as e:r.update(status='execution_error',reason=str(e),traceback=traceback.format_exc())
  finally:signal.alarm(0)
  r['seconds']=time.time()-t;dump(folder/'result.json',r);print(cid,c['id'],r['status'],r.get('ber'),flush=True)
 dump(dest/'worker_completed.json',dict(time=time.time()))

def report():
 jobs=rd(O/'jobs.json');result=[]
 failed={x['id'] for x in rd(O/'worker_outcomes.json') if x['exit_code']!=0} if (O/'worker_outcomes.json').exists() else set()
 for j in jobs:
  for c in j['conditions']:
   p=O/'conditions'/j['id']/c['id']/'result.json'
   row=dict(dataset=j['carrier']['数据集'],method=j['carrier']['算法'],stage=j['carrier']['用途阶段'],region=j['carrier']['区域'],carrier_id=j['id'],**c)
   if p.exists():row.update(rd(p));row['result_path']=rel(p)
   elif c['status']=='new':row['status']='worker_failed_no_retry' if j['id'] in failed else 'running' if (p.parent/'started.json').exists() else 'queued'
   result.append(row)
 from collections import Counter
 counts=dict(Counter(x['status'] for x in result));dump(O/'progress.json',dict(time=time.time(),counts=counts,total=len(result),dataset_counts={d:dict(Counter(x['status'] for x in result if x['dataset']==d)) for d in dict.fromkeys(x['dataset'] for x in result)}))
 dump(O/'results_index.json',result)
 body='<html lang="zh-CN"><meta charset="utf-8"><title>六数据噪声与量化实验</title><style>body{font:16px/1.7 sans-serif;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}h1{color:black}</style><h1>六数据噪声与数值量化实验</h1><p>复用已保存含水印数据与原生提取流程；不重新嵌入、注册、训练或预测。每条件一次，无自动重试。运行中状态不等于已完成。</p><p>'+html.escape(str(counts))+'</p><p><a href="progress.json">分数据集进度</a> · <a href="interface_audit.json">接口核对记录</a> · <a href="结果.csv">逐条件结果</a></p><table><tr><th>数据集</th><th>状态与数量</th></tr>'
 for d,co in rd(O/'progress.json')['dataset_counts'].items():body+='<tr><td>'+html.escape(d)+'</td><td>'+html.escape(str(co))+'</td></tr>'
 body+='</table><p>零水印与修改型水印分别解释；CuiXu2020特征退化仅作诊断。高误码及非单调变化保留；异常不给出虚构BER。Tourism两种用途共用同一组完整历史攻击结果。</p></html>'
 (O/'六数据噪声与量化实验.html').write_text(body)
 with (O/'结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
  keys=['id','carrier_id','dataset','method','stage','region','attack','beta','status','ber','source'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(result)
 return counts

def run():
 cfg=rd(CFG);assert cfg['execution_authorized']
 for p,h in rd(O/'manifest.json')['files'].items():assert sha(R/p)==h,p
 with (O/'batch_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),time=time.time(),workers=cfg['workers']),f)
 jobs=[j for j in rd(O/'jobs.json') if any(c['status']=='new' for c in j['conditions'])]
 # Round-robin dataset order lets all six datasets begin in the first worker wave.
 groups={d:[j for j in jobs if j['carrier']['数据集']==d] for d in ['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温']};order=[]
 while any(groups.values()):
  for g in groups.values():
   if g:order.append(g.pop(0))
 def launch(j):
  p=O/'logs';p.mkdir(exist_ok=True)
  with (p/(j['id']+'.log')).open('x') as log:
   proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker',j['id']],cwd=R,stdout=log,stderr=subprocess.STDOUT)
  return dict(id=j['id'],exit_code=proc.returncode)
 outcomes=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
  pending={pool.submit(launch,j):j['id'] for j in order}
  while pending:
   done,_=concurrent.futures.wait(pending,timeout=20,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    cid=pending.pop(f)
    try:outcomes.append(f.result())
    except Exception as e:outcomes.append(dict(id=cid,exit_code=-1,reason=str(e)))
   dump(O/'worker_outcomes.json',outcomes);report();print('workers',len(outcomes),'/',len(order),flush=True)
 report();dump(O/'batch_completed.json',dict(time=time.time(),status='completed' if all(x['exit_code']==0 for x in outcomes) and not rd(O/'progress.json')['counts'].get('execution_error') else 'completed_with_errors',worker_outcomes=outcomes,counts=rd(O/'progress.json')['counts']))
 # Saved-bit verification does not extract again.
 verified=0
 for p in (O/'conditions').glob('*/*/result.json'):
  r=rd(p)
  if r['status']=='completed':
   expected=hashlib.sha256(b'K1-utility-20261114/message').digest()[:r['information_bits']//8]
   assert score_information_bits(r['recovery']['extracted_bits'],expected)==r['recovery'];assert sha(p.parent/'attacked.npy')==r['attacked_sha256'];verified+=1
 for p,h in rd(O/'manifest.json')['files'].items():assert sha(R/p)==h,p
 dump(O/'verification.json',dict(status='passed',new_results_verified=verified,source_files_unchanged=len(rd(O/'manifest.json')['files']),repeat_extractions=0))
if __name__=='__main__':
 a=sys.argv[1] if len(sys.argv)>1 else 'report'
 if a=='prepare':prepare()
 elif a=='worker':worker(sys.argv[2])
 elif a=='run':run()
 else:print(report())
