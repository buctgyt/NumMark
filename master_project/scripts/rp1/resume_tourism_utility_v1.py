"""Continue saved carriers after date parser failed before first model batch."""
from run_tourism_watermark_v1 import *
original_verify=verify_files
def verify_files():
 original_verify()
 for p,h in load(O/'continuation_manifest.json')['files'].items():assert sha(R/p)==h,p
def predict(history,folder):
 verify_files();folder.mkdir(parents=True,exist_ok=True)
 assert not (folder/'prediction_started.json').exists()
 env=dict(os.environ,LD_LIBRARY_PATH=str(R/'.env-rp1-k2-deepar-gpu/lib'),CUDA_VISIBLE_DEVICES=C['prediction']['gpu_uuid'],OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED=str(C['seed']),TZ='UTC')
 with (folder/'run.log').open('w') as log:
  p=subprocess.Popen([str(R/'.env-rp1-k2-deepar-gpu/bin/python'),str(R/'scripts/rp1/predict_tourism_watermark_v2.py'),str(history),str(folder)],env=env,stdout=log,stderr=subprocess.STDOUT)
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
def resume():
 verify_files()
 with (O/'continuation_started.json').open('x') as f:json.dump({'embedding':0,'extraction':0,'fits':0},f)
 a=np.load(O/'inputs.npz');h=a['history']
 results=[load(O/'conditions'/s['id']/('a'+format(alpha,'g'))/'result.json') for s in C['methods'] for alpha in C['alphas']]
 assert len(results)==24 and all(r['utility'] is None for r in results)
 eligible=[r for r in results if r['gate']['eligible']]
 digest=lambda x:hashlib.sha256(np.asarray(x,np.float32).tobytes()).hexdigest()
 truth=np.load(O/'targets.npy');rmse=lambda x:np.sqrt(np.mean((x-truth)**2,axis=1))
 if eligible:
  clean=predict('clean',O/'clean_control_v2');cleanmean=float(rmse(clean).mean());assert cleanmean>0
  cache={digest(h):(clean,str((O/'clean_control_v2').relative_to(R)))}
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

if __name__=='__main__':resume()
