"""Execute registered saved carriers only. Default validate; explicit authorization required."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,concurrent.futures
import numpy as np
R=Path(__file__).resolve().parents[2]
CONFIG=R/'configs/rp1/tourism_ets_utility_v1.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
 c=json.loads(CONFIG.read_text())
 for name,h in c['source_hashes'].items():assert sha(R/name)==h,name
 for name,h in c['implementation_hashes'].items():assert sha(R/name)==h,name
 jobs=[(m,s) for m in c['methods'] if m['eligible'] for s in m['stages']]
 print(f'Validated {len(jobs)} planned conditions',flush=True)
 if not args.run:return
 assert c['execution_authorized'] is True,'Execution not authorized in fixed config'
 out=R/c['output'];out.mkdir(exist_ok=True)
 with (out/'started.json').open('x') as f:json.dump({'config_sha256':sha(CONFIG)},f)
 save(out/'fixed_config.json',c)
 baseline=R/c['baseline'];records=json.loads((baseline/'training_inputs.json').read_text())
 reference=np.load(baseline/'scores_and_predictions.npz');targets=reference['targets'];original=reference['predictions']
 base_rmse=float(np.sqrt(np.mean((original-targets)**2,axis=1)).mean())
 clean=np.load(R/c['source_train']);cache={};requests=[]
 for method,stage in jobs:
  for kind in ('carrier','conversion'):
   path=R/method[kind];key=stage+'_'+sha(path)
   if key in cache:continue
   values=np.load(path)
   if np.array_equal(values,clean):cache[key]={'reused_original':True,'mean_rmse':base_rmse,'relative_increase_percent':0.0,'output_rmse':0.0};continue
   d=out/key;d.mkdir(); request={'stage':stage,'baseline':c['baseline'],'output':str(d),
    'series':[dict(id=r['id'],start=r['start'],clean=r['values'],values=values[i,:r['n_train']].tolist()) for i,r in enumerate(records)]}
   save(d/'request.json',request);requests.append((key,d));cache[key]=None
 def work(item):
  key,d=item;env=os.environ.copy();env.update(R_LIBS_USER=str(R/'.env-rp1-tourism-ets-library'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  with (d/'worker.log').open('w') as log:
   process=subprocess.run([str(R/'.env-rp1-k2-author/bin/Rscript'),str(R/'scripts/rp1/tourism_ets_utility_worker_v1.R'),str(R),str(d/'request.json')],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
  if process.returncode:return key,{'status':'worker_error','returncode':process.returncode}
  results=[json.loads((d/r['id']/'result.json').read_text()) for r in records]
  if any(x['status']!='completed' for x in results):return key,{'status':'series_error','errors':[x for x in results if x['status']!='completed']}
  pred=np.array([x['prediction'] for x in results]);assert pred.shape==targets.shape and np.isfinite(pred).all()
  np.save(d/'predictions.npy',pred);score=float(np.sqrt(np.mean((pred-targets)**2,axis=1)).mean())
  metrics={'status':'completed','mean_rmse':score,'relative_increase_percent':100*(score/base_rmse-1),'output_rmse':float(np.sqrt(np.mean((pred-original)**2,axis=1)).mean()),'prediction_file':str((d/'predictions.npy').relative_to(R))}
  save(d/'metrics.json',metrics);return key,metrics
 with concurrent.futures.ThreadPoolExecutor(max_workers=c['cpu_workers']) as pool:
  for key,value in pool.map(work,requests):cache[key]=value;print(key,value.get('status'),flush=True)
 rows=[]
 for method,stage in jobs:
  rows.append(dict(method=method['method'],stage=stage,protection=method['protection'],**{kind:cache[stage+'_'+sha(R/method[kind])] for kind in ('carrier','conversion')}))
 save(out/'results.json',rows)
 save(out/'completed.json',{'conditions':len(rows),'all_successful':all(v.get('status')=='completed' or v.get('reused_original') for v in cache.values())})
if __name__=='__main__':main()
