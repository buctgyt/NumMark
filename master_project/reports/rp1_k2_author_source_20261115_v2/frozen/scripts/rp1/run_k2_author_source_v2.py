"""Run the pinned author R entry unchanged; never restart real conditions."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,shutil,subprocess,time
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/rp1/k2_author_source_v2.json'
RWRAP=ROOT/'scripts/rp1/run_k2_author_source_v2.R'
def load(p):return json.loads(Path(p).read_text())
C=load(CONFIG);OUT=ROOT/C['output_dir'];SRC=ROOT/C['source_root'];RSCRIPT=ROOT/C['r_environment']/'bin/Rscript'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def workspace(path,mode):
 path.mkdir(parents=True,exist_ok=True)
 for name in ('models','utils','experiments'):
  p=path/name
  if not p.exists():p.symlink_to(SRC/name,target_is_directory=True)
 data=path/'tsf_data';data.mkdir(exist_ok=True)
 if mode=='real':
  p=data/'electricity_hourly_dataset.tsf'
  if not p.exists():p.symlink_to(ROOT/C['data_file'])
 else:
  import numpy as np
  g=np.random.default_rng(20261115)
  lines=['@attribute series_name string','@attribute start_timestamp date','@frequency hourly','@missing false','@equallength true','@data']
  for i in range(4):
   x=10+g.normal(0,1,96)+np.sin(np.arange(96)/4)
   lines.append('T'+str(i+1)+':2012-01-01 00-00-01:'+','.join(format(v,'.17g') for v in x))
  (data/'synthetic_preflight.tsf').write_text('\n'.join(lines)+'\n')
 return path
def launch(method,mode):
 path=workspace(OUT/('preflight' if mode=='preflight' else 'conditions')/method,mode)
 startfile=path/'started.json'
 if startfile.exists():raise RuntimeError('Previously started: '+str(startfile))
 with startfile.open('x') as f:json.dump({'time':now(),'method':method,'mode':mode},f)
 cpus=sorted(os.sched_getaffinity(0))[:C['resources']['cpu_affinity_count']]
 env=dict(os.environ,OPENBLAS_NUM_THREADS=str(C['resources']['blas_threads']),OMP_NUM_THREADS='16',TZ='UTC',LC_ALL='C.UTF-8')
 env['PATH']=str(RSCRIPT.parent)+os.pathsep+env['PATH']
 command=[str(RSCRIPT),'--vanilla',str(RWRAP),str(path),method,mode]
 dump(path/'invocation.json',{'command':command,'cpu_affinity':cpus,'environment':{k:env[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','TZ','LC_ALL')}})
 started=time.monotonic()
 with (path/'run.log').open('w') as log:
  proc=subprocess.Popen(command,cwd=path,env=env,stdout=log,stderr=subprocess.STDOUT,preexec_fn=lambda:os.sched_setaffinity(0,cpus))
  print('Started',mode,method,'pid',proc.pid,flush=True)
  limit=300 if mode=='preflight' else C['resources']['worker_timeout_seconds']
  while proc.poll() is None:
   if time.monotonic()-started>limit:
    proc.terminate()
    try:proc.wait(15)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    dump(path/'timeout.json',{'seconds':limit,'automatic_retry':False});break
   time.sleep(5)
 code=proc.returncode
 dump(path/'exit.json',{'exit_code':code,'elapsed_seconds':time.monotonic()-started,'completed_at':now(),'automatic_retry':False})
 print('Finished',mode,method,code,flush=True)
 return code
def preflight():
 assert RSCRIPT.exists()
 if (OUT/'preflight_checks.json').exists():print('Preflight already complete');return
 states={m:launch(m,'preflight') for m in C['methods']}
 assert not any(states.values()),states
 import numpy as np
 checks=[]
 for method in C['methods']:
  p=OUT/'preflight'/method
  raw=np.loadtxt(p/'observed/raw_forecasts.csv',delimiter=',')
  published=np.loadtxt(p/f'results/fixed_horizon_forecasts/synthetic_preflight_{method}_lag_30.txt',delimiter=',',dtype=str)
  y=np.loadtxt(p/'observed/targets.csv',delimiter=',')
  pred=published[:,1:].astype(float)
  assert raw.shape==pred.shape==y.shape==(4,8)
  assert np.array_equal(np.rint(raw),pred)
  rmse=np.sqrt(((pred-y)**2).mean(axis=1))
  saved=np.loadtxt(p/f'results/fixed_horizon_errors/synthetic_preflight_{method}_lag_30_rmse.txt')
  assert np.allclose(rmse,saved,rtol=1e-12)
  entry=load(p/'observed/completed.json');assert entry['native_fit_calls']==entry['native_forecast_calls']==1
  checks.append({'method':method,'native_pipeline':'completed','raw_and_rounded_forecasts':'consistent','independent_RMSE':'passed','synthetic_fits':1})
 dump(OUT/'preflight_checks.json',{'status':'PASS','checks':checks,'real_data_fits':0})
def freeze():
 assert load(OUT/'preflight_checks.json')['status']=='PASS'
 if (OUT/'run_manifest.json').exists():validate();return
 for name,sub in [('fixed_horizon.R','experiments'),('fixed_horizon_functions.R','experiments'),('global_models.R','models'),('global_model_helper.R','utils')]:
  old=ROOT/'reports/rp1_k2_baselines_20261115/evidence'/name
  assert sha(old)==sha(SRC/sub/name),'Author revision mismatch: '+name
 files=[CONFIG,RWRAP,Path(__file__),ROOT/C['historical_data_manifest']]+[p for p in SRC.rglob('*') if p.is_file()]
 files+=[OUT/'preflight_checks.json',OUT/'preflight/catboost/observed/packages.csv',OUT/'preflight/catboost/observed/sessionInfo.txt']
 files+=list((ROOT/C['r_environment']/'conda-meta').glob('*.json'))
 manifests={str(p.relative_to(ROOT)):sha(p) for p in files}
 protected={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/C['historical_results']).rglob('*') if p.is_file()}
 prior=load(ROOT/'reports/rp1_three_tables_20261115_v5/source_manifest.json')['files']
 protected.update({p:h for p,h in prior.items() if p.startswith('reports/rp1_k1') or p.startswith('configs/rp1/k1_') or p=='configs/rp1/benchmark_registry_v1.json'})
 dump(OUT/'historical_protected.json',protected)
 dump(OUT/'run_manifest.json',{'frozen_at':now(),'frozen_inputs':manifests,'data_sha256':sha(ROOT/C['data_file']),'author_source_modified':False,'real_fit_conditions':2,'repeats':1,'source_sha256':sha(SRC.parent/'source.tar.gz'),'catboost_R_archive_sha256':sha(SRC.parent/'catboost-R-linux-x86_64-1.2.8.tgz')})
 frozen=OUT/'frozen'
 for p in [CONFIG,RWRAP,Path(__file__)]:
  dest=frozen/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 print('Frozen native author experiment',flush=True)
def validate():
 manifest=load(OUT/'run_manifest.json')
 assert all(sha(ROOT/p)==h for p,h in manifest['frozen_inputs'].items())
 assert sha(ROOT/C['data_file'])==manifest['data_sha256']
 print('VALIDATE PASS',flush=True)
def run():
 validate()
 if (OUT/'run_summary.json').exists():print('Completed native batch reused');return
 with (OUT/'batch_started.json').open('x') as f:json.dump({'started_at':now()},f)
 states={}
 for m in C['methods']:
  validate();states[m]=launch(m,'real')
 dump(OUT/'run_summary.json',{'states':states,'status':'completed' if not any(states.values()) else 'failed','finished_at':now(),'watermark_experiments':False})
 assert not any(states.values()),states
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['preflight','freeze','validate','run'],default='validate',nargs='?');args=parser.parse_args();globals()[args.action]()
