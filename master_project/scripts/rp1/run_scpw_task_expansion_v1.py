"""Governed SCPW task expansion, forecasts first, then five marine conditions."""
import os
for n in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[n]='1'
from pathlib import Path
import sys,json,time,hashlib,shutil,subprocess,traceback,concurrent.futures,fcntl,html,csv,multiprocessing
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'src'),str(R/'scripts/rp1')]
import scpw_task_adapter_v1 as a
from tourism_s2_runtime_v1 import dump,load,sha,verify_hashes,claim,array_hash
from tourism_s2_watermark_adapter_v1 import checks,credentials
from benchmark_contract_v1 import require_admission,claim_condition,native_information_bits,score_information_bits
from k1_utility_gate_v1 import utility_gate
O=R/'reports/rp1_scpw_task_expansion_20261117_v1';CFG=R/'configs/rp1/scpw_task_expansion_v1.json';REG=R/'configs/rp1/benchmark_registry_v1.json'
GPU='GPU-0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c'
def inputs(row):
 task=row['task'];stage=row['stage']
 if task in ['electricity','tourism']:
  c=load(R/f'configs/rp1/{task}_scpw_s2_v1.json');train=np.load(R/c['train_file']);lengths=np.load(R/c['lengths_file']) if task=='tourism' else np.full(len(train),train.shape[1])
  if stage=='S1':
   old='rp1_k2_watermark_s1_20261115_v2_gpu' if task=='electricity' else 'rp1_tourism_watermark_20261116_v1'
   with np.load(R/'reports'/old/'inputs.npz') as z:x=z['history'];sd=z['training_sd' if task=='electricity' else 'sd'];eligible=z['mask']
   offsets=lengths-x.shape[1];valid=np.ones_like(x,bool);hostlengths=np.full(len(x),x.shape[1])
  else:
   x=train;sd=np.array([v[:int(n)].std() for v,n in zip(x,lengths)]);valid=np.arange(x.shape[1])[None,:]<lengths[:,None];eligible=valid&(sd[:,None]>0)&(x>.05*sd[:,None]);offsets=np.zeros(len(x),int);hostlengths=lengths
  return x,sd,valid,eligible,offsets,hostlengths
 if task=='weekly':
  import k3_reconstruction_v1 as k
  x=np.load(k.OUT/'baseline/observations.npy').T;meta=k.metadata();sd=meta['sd'];offsets=np.full(len(x),int(meta['week_indices'][0]));valid=np.ones_like(x,bool)
 else:
  import k4_mhw_domain_v1 as k
  q=k.inputs(row['region']);x=q['original'].T;sd=q['sd'];offsets=np.full(len(x),int(q['t'][0]));valid=np.ones_like(x,bool)
 return x,sd,valid,valid.copy(),offsets,np.full(len(x),x.shape[1])
def preflight():
 p=O/'synthetic';claim(p/'started.json',dict(once=True))
 rng=np.random.default_rng(20261114);x=rng.uniform(2,20,(8,256));sd=np.full(8,3.);valid=np.ones_like(x,bool);valid[0,-3:]=False;eligible=valid.copy();off=np.arange(8);params=dict(alpha=.01,offset=0.,decimal_places=8,ga_threads=4)
 key,msg=credentials();ix,iy,ids=a.pair_indices(x.shape,valid,eligible,off);xx,yy,_=a.working(x,sd,ix,iy,0.,8);cf=a.config(params);obj=a.Objective(xx,ids,np.unpackbits(np.frombuffer(msg,np.uint8)),cf)
 a.LIB.omp_set_num_threads(4);equiv=[]
 for i in range(12):
  k=hashlib.sha256(b'parallel-equivalence/'+str(i).encode()).digest();kk=np.frombuffer(k,np.uint8)
  fast=a.LIB.scpw_fitness(obj.n,a.ptr(obj.binary),a.ptr(obj.lens),obj.width,a.ptr(obj.tokens),a.ptr(obj.tlens),obj.tw,a.ptr(kk),a.ptr(obj.message),64,3,1)
  assert fast==obj.score(k);equiv.append(fast)
 y,v,side,diag,ix=a.encode(x,sd,valid,eligible,off,params,key,msg)
 np.save(p/'synthetic.npy',y);out=a.extract(np.load(p/'synthetic.npy'),sd,valid,eligible,off,side)
 assert np.array_equal(y.ravel()[iy],x.ravel()[iy]);assert np.array_equal(y[~valid],x[~valid])
 assert len(np.unique(np.r_[ix,iy]))==len(ix)*2
 # Same physical precision roundtrip for Celsius, including negative SST.
 sea=rng.uniform(-2,30,(4,100));sv=np.ones_like(sea,bool);sx,sy,pk=a.pair_indices(sea.shape,sv,sv,np.zeros(4,int));work,_,scale=a.working(sea,np.full(4,2.),sx,sy,273.15,8);back=work*scale-273.15
 assert np.array_equal(np.round((back+273.15)/scale,8),work)
 # GAHSW keeps the current numerical pair mechanism. This is synthetic review, not new dataset coverage.
 from k1_remaining_adapters_v7 import instance
 q=np.rint(rng.normal(500,12,(4096,2)));g=instance('GAHSW-k1-v7',q,np.arange(len(q)),np.ones(2),.01)
 gy,gs,gd=g.embed(q,key,msg);gn=g.detect(gy,key,gs);gr=score_information_bits(gn['bits'],msg)
 dump(p/'gahsw_pair_review.json',dict(status='mechanism_checked',synthetic_ber=gr['ber'],paired_real_fields=True,shape_preserved=gy.shape==q.shape,max_native_change=float(np.max(abs(gy-q))),side_fields=list(gs),paper_fidelity='现有数值适配，不作原论文完整复现认证',recommendation='可进入具体时序配对配置审查；本轮未授权并启动GAHSW真实数据条件',diagnostics=gd))
 dump(p/'checks.json',dict(status='PASS',parallel_fitness_exact_12_keys=True,disjoint_pairs=True,Y_unchanged=True,padding_unchanged=True,kelvin_roundtrip=True,scp_synthetic_ber=score_information_bits(out['bits'],msg)['ber'],native_embedding_complete=diag['complete'],new_real_conditions=0))
def prepare():
 assert not CFG.exists();O.mkdir(parents=True,exist_ok=True);preflight()
 conditions=[];sources=set()
 for task in ['tourism','electricity']:
  cpath=R/f'configs/rp1/{task}_scpw_s2_v1.json';c=load(cpath);sources.add(cpath)
  for k in ['train_file','targets_file','clean_prediction','baseline_estimator','series_file','lengths_file']:
   if k in c:sources.add(R/c[k])
  old='rp1_k2_watermark_s1_20261115_v2_gpu' if task=='electricity' else 'rp1_tourism_watermark_20261116_v1';sources.add(R/'reports'/old/'inputs.npz')
  for stage in ['S1','S2']:
   conditions.append(dict(id=task+'_'+stage,task=task,stage=stage,dataset=c['dataset'],method='SCPW-'+task+'-tasks-v1',output=str((O/(task+'_S2')/'conditions'/('SCPW-'+task+'-tasks-v1')/'a0.01').relative_to(R)) if stage=='S2' else str((O/'conditions'/(task+'_'+stage)).relative_to(R)),params=dict(alpha=.01,offset=0.,decimal_places=8,ga_threads=16)))
 import k3_reconstruction_v1 as k3
 conditions.append(dict(id='weekly_S1',task='weekly',stage='S1',dataset=k3.C['dataset'],method='SCPW-weekly-tasks-v1',output=str((O/'conditions/weekly_S1').relative_to(R)),params=dict(alpha=.01,offset=273.15,decimal_places=8,ga_threads=16)))
 sources.update(k3.OUT.joinpath('baseline').glob('*.npy'));sources.update(k3.OUT.joinpath('baseline').glob('*.npz'));sources.add(k3.OUT/'inputs/evaluation.npy')
 import k4_mhw_domain_v1 as k4
 for region in k4.C['regions']:
  rid=region['id'];conditions.append(dict(id='daily_'+rid,task='daily',region=rid,stage='S3',dataset=k4.dataset(rid),method='SCPW-daily-'+rid+'-tasks-v1',output=str((O/'conditions'/('daily_'+rid)).relative_to(R)),params=dict(alpha=.01,offset=273.15,decimal_places=8,ga_threads=16)))
  sources.add(k4.OUT/'inputs'/rid/'arrays.npz');sources.update((k4.OUT/'baseline'/rid).glob('*'))
 for row in conditions:
  x,sd,valid,eligible,offsets,lengths=inputs(row);ix,iy,ids=a.pair_indices(x.shape,valid,eligible,offsets);xx,yy,scale=a.working(x,sd,ix,iy,row['params']['offset'],8)
  coeff=a.native.coefficients(xx,yy,.01/6);conv=x.copy();conv.ravel()[ix]=xx*scale-row['params']['offset']
  if row['task'] in ['electricity','tourism']:conversion_check=checks(x,conv,sd,eligible,.01,lengths)
  else:conversion_check={'status':'valid' if np.max(abs((conv-x)/sd[:,None]))<=.01 else 'invalid'}
  assert conversion_check['status']=='valid';row.update(shape=list(x.shape),pair_count=len(ix),candidate_cells=int(eligible.sum()),offsets=offsets.tolist(),coefficient_precheck=coeff,conversion_precheck=conversion_check)
  dest=R/row['output'];dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'public_mapping.npz',sd=sd,valid=valid,eligible=eligible,offsets=offsets,lengths=lengths);sources.add(dest/'public_mapping.npz')
 config=dict(authorization='用户明确优先补SCPW预测，再海温；GAHSW同步检查配对适配',conditions=conditions,alpha=.01,repeats=1,extra_ecc_crc=False,attacks=False,workers=2,ga_threads_per_worker=16,ga_population=80,ga_generations=200,sampling_limit=10000,information_bits=64,seed=20261114,no_retry=True,carrier_rule='每实体绝对偶数时刻Y、下一时刻X；仅X符合既定候选掩码时纳入；X/Y不重叠，Y不修改，不跨实体或越过填充。全部符合配对条件的记录参与，无载体抽样上限。',numeric_rule='预测为原值/原训练SD；海温为(摄氏温度+273.15)/原训练或气候SD；X保留8位小数。归一化后运行原生统计构造，最终按原物理尺度检查预算。不将归一化域统计保持等同于每条序列原始统计量严格保持。',ga_acceleration='整数计数OpenMP归约，与串行同12把密钥目标逐位相同；不减少种群、代数或样本',utility_gate='完整原生嵌入、无攻击BER=0、字段及预算通过；转换计入预算；未通过不做用途或转换对照',gpu_uuid=GPU,output=str(O.relative_to(R)))
 dump(CFG,config);sources.add(CFG)
 for folder in [R/'scripts/rp1',R/'src/watermark',R/'SciWaterBench/shehab_v083']:
  sources.update(folder.rglob('*.py'))
 for name in ['scpw_fast_tasks_v1.c','scpw_fast_tasks_v1.so','scpw_fast_v8.so']:sources.add(R/'scripts/rp1'/name)
 sources.update([R/'configs/rp1/k3_reconstruction_v1.json',R/'configs/rp1/k4_mhw_domain_v1.json',O/'synthetic/checks.json'])
 files={str(p.relative_to(R)):sha(p) for p in sources if p.is_file()}
 dump(O/'run_manifest.json',dict(files=files,conditions=9,created=time.time()))
 reg=load(REG);dump(O/'before/benchmark_registry_v1.json',reg);existing={r['id'] for r in reg['methods']};entries=[]
 for row in conditions:
  if row['method'] in {r['id'] for r in entries}:continue
  assert row['method'] not in existing
  entry=dict(id=row['method'],family='SCPW',aliases=[],status='admitted',datasets=[row['dataset']],stages=['S1','S2'] if row['task'] in ['electricity','tourism'] else [row['stage']],information_bits=64,native_output=dict(field='bits',reviewed=True),approved_source_sha256={p:h for p,h in files.items() if p in [str(CFG.relative_to(R)),'scripts/rp1/scpw_task_adapter_v1.py','scripts/rp1/run_scpw_task_expansion_v1.py','scripts/rp1/scpw_fast_tasks_v1.so','scripts/rp1/scpw_fast_tasks_v1.c','scripts/rp1/k1_scpw_adapter_v8.py','src/watermark/benchmark/scpw_paper_v1.py','src/watermark/benchmark/paper_ga_v1.py']},source='scripts/rp1/scpw_task_adapter_v1.py',reason='原生SCPW任务数值适配；合成等价检查通过，完整嵌入及预算逐条件判定')
  entries.append(entry);reg['methods'].append(entry)
 reg.setdefault('task_execution',{})['scpw_tasks_v1']={'config':str(CFG.relative_to(R)),'entrypoint':str(Path(__file__).relative_to(R))};dump(REG,reg);dump(O/'admission_snapshot.json',entries)
 for task in ['electricity','tourism']:
  co=load(R/f'configs/rp1/{task}_scpw_s2_v1.json');base=R/co['output'];dump(base/'run_manifest.json',{'files':files,'no_automatic_retry':True})
 dump(R/'configs/rp1/scpw_task_expansion_current.json',{'status':'prepared','config':str(CFG.relative_to(R)),'output':str(O.relative_to(R)),'entrypoint':str(Path(__file__).relative_to(R))})
 print('PREPARED 9 SCPW conditions; GAHSW synthetic review only',flush=True)
def protect(row):
 verify_hashes(load(O/'run_manifest.json')['files']);require_admission(row['method'],row['dataset'],row['stage']);p=R/row['output'];claim_condition(row['dataset'],row['method'],.01,row['stage']);claim(p/'started.json',{'time':time.time(),'condition':row['id']})
 try:
  x,sd,valid,eligible,offsets,lengths=inputs(row);key,msg=credentials();start=time.monotonic()
  y,conv,side,diag,ix=a.encode(x,sd,valid,eligible,offsets,row['params'],key,msg,ga_saved=lambda r:dump(p/'ga_result.json',r),progress=lambda r:dump(p/'ga_progress.json',r))
  dump(p/'side.json',side);dump(p/'diagnostics.json',diag);host=p/('train.npy' if row['stage']=='S2' else 'history.npy');np.save(host,y);np.save(p/'conversion.npy',conv);elapsed=time.monotonic()-start
  saved=np.load(host);start=time.monotonic();native=a.extract(saved,sd,valid,eligible,offsets,load(p/'side.json'));dump(p/'native_extraction.json',native);bits=native_information_bits(row['method'],native,64)
  if row['task'] in ['electricity','tourism']:check=checks(x,saved,sd,eligible,.01,lengths);cc=checks(x,conv,sd,eligible,.01,lengths)
  else:
   if row['task']=='weekly':import k3_reconstruction_v1 as k
   else:import k4_mhw_domain_v1 as k
   check=k.checks(x.T,saved.T,sd,.01);cc=k.checks(x.T,conv.T,sd,.01)
  rec=dict(method=row['method'],label='SCPW',condition=row['id'],dataset=row['dataset'],stage=row['stage'],alpha=.01,recovery=score_information_bits(bits,msg),input_checks=check,conversion_checks=cc,native_embedding_complete=diag['complete'],incomplete_records=len(diag['failed_primary_keys']),embedding_seconds=elapsed,extraction_seconds=time.monotonic()-start,auxiliary_bytes=(p/'side.json').stat().st_size,utility=None)
  if not diag['complete'] or cc['status']!='valid':rec['input_checks']['status']='invalid'
  rec['gate']=utility_gate(rec)
  if not diag['complete']:rec['gate']=dict(eligible=False,reason='native_embedding_incomplete')
  rec['protected_files']={str(f.relative_to(R)):sha(f) for f in [host,p/'conversion.npy',p/'side.json',p/'diagnostics.json',p/'native_extraction.json',p/'public_mapping.npz',p/'ga_result.json']};dump(p/'protection.json',rec)
  print('PROTECTION',row['id'],rec['recovery']['ber'],rec['gate'],flush=True);return rec
 except Exception:dump(p/'failed.json',{'error':traceback.format_exc(),'no_retry':True});raise
def gpu_launch(command,folder):
 folder.mkdir(parents=True,exist_ok=True);lockdir=O/'gpu_slots';lockdir.mkdir(exist_ok=True);held=None
 while held is None:
  for i in range(2):
   f=(lockdir/str(i)).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held=f;break
   except BlockingIOError:f.close()
  if held is None:time.sleep(2)
 try:
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,LD_LIBRARY_PATH=str(R/'.env-rp1-k2-deepar-gpu/lib'),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED='20261114',TZ='UTC')
  claim(folder/'launch.json',{'command':command,'time':time.time()})
  with (folder/'run.log').open('w') as log:subprocess.run(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 finally:fcntl.flock(held,fcntl.LOCK_UN);held.close()
def forecast_utility(row):
 p=R/row['output'];rec=load(p/'protection.json')
 if not rec['gate']['eligible']:dump(p/'result.json',rec);return
 if row['stage']=='S2':
  import importlib
  module=importlib.import_module('run_'+row['task']+'_scpw_s2_v1');module.launch=lambda cmd,folder,timeout:gpu_launch(cmd,folder);module.run()
  rec=load(p/'protection.json');rec['utility']=load(p/'utility.json');dump(p/'result.json',rec);return
 tc=load(R/f"configs/rp1/{row['task']}_scpw_s2_v1.json");x,*_=inputs(row);refs={}
 for role,filename in [('conversion','conversion.npy'),('watermark','history.npy')]:
  values=np.load(p/filename)
  if np.array_equal(x,values):refs[role]={'path':tc['clean_prediction'],'reuse':'original'};continue
  dest=p/(role+'_prediction');script='predict_k2_watermark_v2_gpu.py' if row['task']=='electricity' else 'predict_tourism_watermark_v2.py'
  gpu_launch([str(R/'.env-rp1-k2-deepar-gpu/bin/python'),str(R/'scripts/rp1'/script),str(p/filename),str(dest)],dest);refs[role]={'path':str((dest/'predictions.npy').relative_to(R)),'reuse':'new_inference'}
 truth=np.load(R/tc['targets_file']);clean=np.load(R/tc['clean_prediction']);pred=np.load(R/refs['watermark']['path']);cp=np.load(R/refs['conversion']['path']);score=lambda z:float(np.sqrt(np.mean((z-truth)**2,axis=1)).mean())
 rec['utility']=dict(mean_series_rmse=score(pred),clean_mean_series_rmse=score(clean),conversion_mean_rmse=score(cp),rmse_relative_increase_percent=100*(score(pred)/score(clean)-1),prediction_output_rmse=float(np.sqrt(np.mean((pred-clean)**2,axis=1)).mean()),references=refs);dump(p/'result.json',rec)
def marine_utility(row):
 p=R/row['output'];rec=load(p/'protection.json')
 if rec['gate']['eligible']:
  x,*_=inputs(row);y=np.load(p/'history.npy').T;v=np.load(p/'conversion.npy').T
  if row['task']=='weekly':
   import k3_reconstruction_v1 as k
   rec['utility']=k.evaluate(y,p/'utility');rec['conversion_utility']=k.load(k.OUT/'baseline/result.json')['reconstruction'] if np.array_equal(v,x.T) else k.evaluate(v,p/'conversion_utility')
  else:
   import k4_mhw_domain_v1 as k
   rec['utility']=k.calculate(row['region'],y,p/'utility');rec['conversion_utility']=k.load(k.OUT/'baseline'/row['region']/'result.json') if np.array_equal(v,x.T) else k.calculate(row['region'],v,p/'conversion_utility')
 dump(p/'result.json',rec)
def report(final=False):
 rows=[]
 for c in load(CFG)['conditions']:
  p=R/c['output'];r=load(p/'result.json') if (p/'result.json').exists() else load(p/'protection.json') if (p/'protection.json').exists() else {'condition':c['id'],'status':'error' if (p/'failed.json').exists() else 'pending'}
  rows.append(r)
 result={'status':'completed' if final and all((R/c['output']/'result.json').exists() for c in load(CFG)['conditions']) else 'running_or_errors','conditions':rows,'protected':sum('recovery' in r for r in rows),'utility_completed':sum(r.get('utility') is not None for r in rows),'single_run':True}
 dump(O/'run_summary.json',result)
 text='<meta charset="utf-8"><style>body{font-family:sans-serif;max-width:1100px;margin:35px auto;line-height:1.7}td,th{border:1px solid #ccc;padding:9px}table{border-collapse:collapse}</style><h1>SCPW任务覆盖扩展</h1><p>先预测、后海温，共9个固定条件；α=0.01、64位消息。原生GA80个体×200代，完整配对载体；无攻击BER=0、预算与字段通过、原生嵌入完成后才计算用途。GAHSW本轮只做配对合成审查。</p><table><tr><th>条件</th><th>BER</th><th>原生未完成记录</th><th>用途状态</th></tr>'
 for r in rows:text+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r.get('condition'),r.get('recovery',{}).get('ber','待完成'),r.get('incomplete_records','待完成'),'已完成' if r.get('utility') else r.get('gate',{}).get('reason','运行中')])+'</tr>'
 text+='</table><p>海温以开尔文表示进入固定标准差归一化，输出还原摄氏度；转换误差计入预算。仅使用既定观测，Y属性保持不变。未通过条件保留，不调整参数重跑。</p><p><a href="run_summary.json">逐条件结果</a> · <a href="synthetic/gahsw_pair_review.json">GAHSW配对审查</a></p>'
 (O/'SCPW任务扩展进度与结果.html').write_text(text)
 dump(R/'configs/rp1/scpw_task_expansion_current.json',dict(status=result['status'],config=str(CFG.relative_to(R)),output=str(O.relative_to(R)),report=str((O/'SCPW任务扩展进度与结果.html').relative_to(R)),entrypoint=str(Path(__file__).relative_to(R))))
def run():
 verify_hashes(load(O/'run_manifest.json')['files']);claim(O/'batch_started.json',{'time':time.time(),'conditions':9,'no_retry':True});errors=[]
 c=load(CFG)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as utility_pool:
  utility_jobs=[]
  for tasks in [['electricity','tourism'],['weekly','daily']]:
   batch=[r for r in c['conditions'] if r['task'] in tasks]
   with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
    futures={pool.submit(protect,r):r for r in batch}
    for f in concurrent.futures.as_completed(futures):
     row=futures[f]
     try:f.result();utility_jobs.append(utility_pool.submit(forecast_utility if row['task'] in ['electricity','tourism'] else marine_utility,row))
     except Exception:errors.append({'condition':row['id'],'traceback':traceback.format_exc()});dump(O/'errors.json',errors)
     report()
  for f in concurrent.futures.as_completed(utility_jobs):
   try:f.result()
   except Exception:errors.append({'utility_error':traceback.format_exc()});dump(O/'errors.json',errors)
   report()
 verify_hashes(load(O/'run_manifest.json')['files']);report(final=True);dump(O/'supervisor_completed.json',{'errors':errors,'finished':time.time(),'no_retry':True})
if __name__=='__main__':
 action=sys.argv[1] if len(sys.argv)>1 else 'validate'
 if action=='prepare':prepare()
 elif action=='run':run()
 elif action=='report':report()
 elif action=='validate':verify_hashes(load(O/'run_manifest.json')['files']);print('VALID; no experiments')
 else:raise ValueError(action)
