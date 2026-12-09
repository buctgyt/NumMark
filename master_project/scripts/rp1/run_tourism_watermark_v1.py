"""Single-run Tourism S1: save, native decode, gate, fixed-model prediction."""
from pathlib import Path
import json,hashlib,os,sys,subprocess,time,shutil,traceback,datetime,html
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from tourism_watermark_adapter_v1 import credentials,encode,decode,to_working,restore,checks
from benchmark_contract_v1 import require_admission,claim_condition,score_information_bits
from k1_utility_gate_v1 import utility_gate
R=Path(__file__).resolve().parents[2];CFG=R/'configs/rp1/tourism_watermark_s1_v1.json'
C=json.loads(CFG.read_text());O=R/C['output'];BASE=R/C['baseline_output'];REG=R/'configs/rp1/benchmark_registry_v1.json'
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_files():
 for p,h in load(O/'run_manifest.json')['files'].items():assert sha(R/p)==h,p
 for s in C['methods']:require_admission(s['id'],C['dataset'],'S1')
def prepare():
 assert not (O/'run_manifest.json').exists(),'Already prepared'
 assert load(BASE/'run_exit.json')['code']==0 and load(BASE/'observed/completed.json')['status']=='completed'
 assert load(O/'synthetic_interface_tests.json')['status']=='PASS'
 # Verify original saved scoring, native medians and data independently.
 lines=(BASE/'tsf_data/tourism_monthly_dataset.tsf').read_text(encoding='cp1252').splitlines()
 meta=[];train=[];truth=[]
 for l in lines:
  if not l or l.startswith(('#','@')):continue
  name,start,values=l.split(':');v=np.array([float(x) for x in values.split(',')],np.float64)
  train.append(v[:-24]);truth.append(v[-24:]);meta.append({'name':name,'start':start,'train_length':len(v)-24})
 truth=np.stack(truth);saved=np.load(BASE/'observed/scores_and_predictions.npz');samples=np.load(BASE/'observed/samples.npy')
 assert truth.shape==(366,24) and np.array_equal(truth,saved['targets'])
 assert np.array_equal(saved['predictions'].astype(np.float32),np.sort(samples,axis=1)[:,50,:])
 per=np.sqrt(np.mean((saved['predictions']-truth)**2,axis=1))
 assert np.array_equal(per,saved['rmse'])
 assert np.isclose(per.mean(),load(BASE/'observed/completed.json')['mean_series_rmse'],rtol=1e-13)
 assert load(BASE/'observed/input_checks_validate.json')['history_length']==52
 dump(O/'baseline_verification.json',{'status':'PASS','mean_series_rmse':float(per.mean()),'seasonal12_mean_rmse':float(saved['seasonal12_rmse'].mean()),'worse_than_seasonal_percent':float(100*(per.mean()/saved['seasonal12_rmse'].mean()-1)),'decision':'fixed-model impact study allowed; no claim of application fitness','saved_predictions_verified':True,'new_fits':0})
 offsets=np.r_[0,np.cumsum([len(x) for x in train])];h=np.stack([x[-52:] for x in train]);sd=np.array([x.std(ddof=0) for x in train]);mask=(sd[:,None]>0)&(h>.05*sd[:,None]);coords=np.argwhere(mask)
 ids=[meta[int(i)]['name']+'/t'+str(meta[int(i)]['train_length']-52+int(j)) for i,j in coords]
 np.savez_compressed(O/'training_inputs.npz',values=np.concatenate(train),offsets=offsets)
 np.savez_compressed(O/'inputs.npz',history=h,sd=sd,mask=mask)
 np.savez_compressed(O/'public_metadata.npz',sd=sd,mask=mask)
 np.save(O/'targets.npy',truth);dump(O/'series.json',meta);dump(O/'ids.json',ids)
 dump(O/'carrier_summary.json',{'shape':list(h.shape),'eligible_cells':int(mask.sum()),'total_cells':int(h.size),'original_values_in_public_metadata':False})
 registry=load(REG)
 # Parent sources verified directly; dataset scopes remain independent.
 byid={m['id']:m for m in registry['methods']};dependencies={}
 for s in C['methods']:
  parent=byid[s['parent']];assert parent['status']=='admitted'
  assert parent['native_output']['field']==s['native_field']
  for p,hx in parent['approved_source_sha256'].items():assert sha(R/p)==hx,p
  dependencies.update(parent['approved_source_sha256'])
 local=['run_tourism_watermark_v1.py','predict_tourism_watermark_v1.py','tourism_watermark_adapter_v1.py','test_tourism_watermark_v1.py','benchmark_contract_v1.py','k1_utility_gate_v1.py']
 sources=[CFG]+[R/'scripts/rp1'/x for x in local]
 files=dict(dependencies)
 for p in sources:files[str(p.relative_to(R))]=sha(p)
 for p in list((BASE/'observed/model').glob('*'))+[BASE/'observed/scores_and_predictions.npz',BASE/'observed/completed.json',BASE/'tsf_data/tourism_monthly_dataset.tsf']:
  if p.is_file():files[str(p.relative_to(R))]=sha(p)
 for n in ['training_inputs.npz','inputs.npz','public_metadata.npz','targets.npy','series.json','ids.json','synthetic_interface_tests.json','baseline_verification.json']:
  files[str((O/n).relative_to(R))]=sha(O/n)
 for p in (R/'.env-rp1-k2-deepar-gpu/lib/python3.7/site-packages/gluonts').rglob('*.py'):files[str(p.relative_to(R))]=sha(p)
 approved={str(p.relative_to(R)):sha(p) for p in sources};approved.update(dependencies)
 before=O/'before';before.mkdir();shutil.copy2(REG,before/REG.name)
 new=[]
 for s in C['methods']:
  assert s['id'] not in byid
  row={'id':s['id'],'aliases':[],'status':'admitted','reason':'Tourism52月载体及固定预算登记，原生接口合成验证通过；实际BER逐条件检查','datasets':[C['dataset']],'stages':['S1'],'information_bits':64,'native_output':byid[s['parent']]['native_output'],'approved_source_sha256':approved,'parent_implementation':s['parent'],'source':'scripts/rp1/tourism_watermark_adapter_v1.py','runner':'scripts/rp1/run_tourism_watermark_v1.py','config':str(CFG.relative_to(R))}
  registry['methods'].append(row);new.append(row)
 registry.setdefault('task_execution',{})['tourism_monthly_v3/S1']={'entrypoint':'scripts/rp1/run_tourism_watermark_v1.py','config':str(CFG.relative_to(R)),'methods':[s['id'] for s in C['methods']]}
 dump(REG,registry);dump(O/'admission_snapshot.json',new)
 dump(O/'run_manifest.json',{'files':files,'conditions':24,'fits':0,'original_registry_snapshot':'before/benchmark_registry_v1.json'})
 verify_files();print('PREPARED',flush=True)
def predict(history,folder):
 verify_files();folder.mkdir(parents=True,exist_ok=True)
 assert not (folder/'prediction_started.json').exists()
 env=dict(os.environ,LD_LIBRARY_PATH=str(R/'.env-rp1-k2-deepar-gpu/lib'),CUDA_VISIBLE_DEVICES=C['prediction']['gpu_uuid'],OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED=str(C['seed']),TZ='UTC')
 with (folder/'run.log').open('w') as log:
  p=subprocess.Popen([str(R/'.env-rp1-k2-deepar-gpu/bin/python'),str(R/'scripts/rp1/predict_tourism_watermark_v1.py'),str(history),str(folder)],env=env,stdout=log,stderr=subprocess.STDOUT)
  start=time.monotonic()
  while p.poll() is None:
   dump(O/'heartbeat.json',{'stage':'prediction','folder':str(folder),'pid':p.pid,'elapsed_seconds':time.monotonic()-start})
   if time.monotonic()-start>7200:
    p.terminate()
    try:p.wait(15)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    raise TimeoutError(str(folder))
   time.sleep(2)
 assert p.returncode==0,'Prediction failed: '+str(folder)
 return np.load(folder/'predictions.npy')
def run():
 verify_files()
 with (O/'batch_started.json').open('x') as f:json.dump({'conditions':24,'fits':0},f)
 a=np.load(O/'inputs.npz');h,sd,mask=a['history'],a['sd'],a['mask'];coords=np.argwhere(mask);ids=load(O/'ids.json');key,payload=credentials();results=[]
 for spec in C['methods']:
  for alpha in C['alphas']:
   require_admission(spec['id'],C['dataset'],'S1');p=O/'conditions'/spec['id']/('a'+format(alpha,'g'));p.mkdir(parents=True)
   claim_condition(C['dataset'],spec['id'],alpha,'S1');dump(p/'started.json',{'alpha':alpha})
   try:
    start=time.monotonic();y,conv,side,diag=encode(spec,to_working(h,sd,coords),ids,alpha,key,payload);es=time.monotonic()-start
    np.save(p/'history.npy',restore(h,sd,coords,y));np.save(p/'conversion.npy',restore(h,sd,coords,conv));dump(p/'side.json',side);dump(p/'diagnostics.json',diag)
    received=np.load(p/'history.npy');start=time.monotonic();bits=decode(spec,to_working(received,sd,coords),ids,alpha,key,load(p/'side.json'));ds=time.monotonic()-start
    result={'method':spec['id'],'label':spec['label'],'alpha':alpha,'recovery':score_information_bits(bits,payload),'input_checks':checks(h,received,sd,mask,alpha),'embedding_seconds':es,'extraction_seconds':ds,'auxiliary_bytes':(p/'side.json').stat().st_size,'utility':None,'folder':str(p.relative_to(R))}
    result['gate']=utility_gate(result);dump(p/'result.json',result);results.append(result)
    print('PROTECTION',spec['label'],alpha,result['recovery']['ber'],result['gate']['eligible'],flush=True)
   except Exception:
    dump(p/'failed.json',{'error':traceback.format_exc(),'retry':False});raise
 eligible=[r for r in results if r['gate']['eligible']]
 digest=lambda x:hashlib.sha256(np.asarray(x,np.float32).tobytes()).hexdigest()
 truth=np.load(O/'targets.npy');rmse=lambda x:np.sqrt(np.mean((x-truth)**2,axis=1))
 if eligible:
  clean=predict('clean',O/'clean_control');cleanmean=float(rmse(clean).mean());assert cleanmean>0
  cache={digest(h):(clean,str((O/'clean_control').relative_to(R)))}
  dump(O/'clean_control/scores.json',{'mean_series_rmse':cleanmean,'source_baseline_retained':True})
  for result in eligible:
   p=R/result['folder'];require_admission(result['method'],C['dataset'],'S1');assert utility_gate(load(p/'result.json'))['eligible']
   predictions=[];paths=[]
   for name in ['conversion','history']:
    data=np.load(p/(name+'.npy'));d=digest(data)
    if d not in cache:
     folder=O/'predictions'/d;pred=predict(p/(name+'.npy'),folder);cache[d]=(pred,str(folder.relative_to(R)))
    predictions.append(cache[d][0]);paths.append(cache[d][1])
   conv,pred=predictions;mean=float(rmse(pred).mean())
   result['utility']={'mean_series_rmse':mean,'clean_control_mean_rmse':cleanmean,'rmse_relative_increase_percent':100*(mean/cleanmean-1),'prediction_output_rmse':float(np.sqrt(np.mean((pred-clean)**2,axis=1)).mean()),'conversion_mean_rmse':float(rmse(conv).mean()),'conversion_prediction':paths[0],'prediction_path':paths[1]}
   dump(p/'result.json',result);print('UTILITY',result['label'],result['alpha'],mean,flush=True)
 verify_files()
 summary={'status':'completed','conditions':results,'protection_completed':len(results),'utility_eligible':len(eligible),'utility_completed':sum(r['utility'] is not None for r in results),'model_fits':0,'attacks':0}
 dump(O/'run_summary.json',summary)
 # Independently re-read saved predictions to check every published utility score.
 for r in results:
  if r['utility']:
   pred=np.load(R/r['utility']['prediction_path']/'predictions.npy');assert np.isclose(rmse(pred).mean(),r['utility']['mean_series_rmse'],rtol=1e-13)
 dump(O/'verification.json',{'status':'PASS','saved_prediction_scores_checked':len(eligible),'frozen_inputs_unchanged':True,'rerun_extraction':False})
 rows=''.join('<tr><td>'+html.escape(r['label'])+'</td><td>'+str(r['alpha'])+'</td><td>'+str(r['recovery']['ber'])+'</td><td>'+('%.6f%%'%r['utility']['rmse_relative_increase_percent'] if r['utility'] else '不进入：'+r['gate']['reason'])+'</td></tr>' for r in results)
 page='<meta charset="utf-8"><title>Tourism水印用途结果</title><style>body{font-family:sans-serif;max-width:1000px;margin:40px auto;line-height:1.8}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}</style><h1>Tourism模型输入用途结果</h1><p>固定已训练DeepAR，仅修改最后52个月历史输入；未来24个月目标不变。24个保护条件，'+str(len(eligible))+'个进入用途评分；新增训练0次。</p><p>原模型RMSE高于季节参照，本结果解释固定模型受水印的影响，不作为满足应用要求的证明。用途比较使用固定推理随机数的干净输入对照。</p><table><tr><th>方法</th><th>强度</th><th>无攻击BER</th><th>RMSE相对增加</th></tr>'+rows+'</table><p><a href="run_summary.json">逐条件结果</a> · <a href="verification.json">核验</a></p>'
 (O/'Tourism_模型输入用途结果.html').write_text(page)
 print('BATCH_COMPLETED',flush=True)
if __name__=='__main__':
 action=sys.argv[1] if len(sys.argv)>1 else 'validate'
 if action=='prepare':prepare()
 elif action=='run':run()
 elif action=='validate':verify_files()
 else:raise ValueError(action)
