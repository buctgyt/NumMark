"""Pinned author DeepAR experiment with exclusive launch and frozen provenance."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, shutil, subprocess, time
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/rp1/k2_deepar_v4_gpu.json'
C=json.loads(CONFIG.read_text()); OUT=ROOT/C['output_dir']; SRC=ROOT/C['source_root']
WORKER=ROOT/'scripts/rp1/k2_deepar_worker_v4_gpu.py'
PYTHON=ROOT/C['python_environment']/'bin/python'
def load(p): return json.loads(p.read_text())
def dump(p,d): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def workspace(mode):
 p=OUT/('condition' if mode=='real' else 'preflight');p.mkdir(parents=True,exist_ok=True)
 for name in ['utils','models','experiments']:
  if not (p/name).exists(): (p/name).symlink_to(SRC/name,target_is_directory=True)
 data=p/'tsf_data';data.mkdir(exist_ok=True)
 if mode=='real':
  if not (data/'electricity_hourly_dataset.tsf').exists(): (data/'electricity_hourly_dataset.tsf').symlink_to(ROOT/C['data_file'])
 else:
  import math
  lines=['@attribute series_name string','@attribute start_timestamp date','@frequency hourly','@missing false','@equallength true','@data']
  for i in range(3): lines.append('S'+str(i)+':2012-01-01 00-00-01:'+','.join(str(30+i+5*math.sin(t/12)+0.01*t) for t in range(256)))
  (data/'synthetic_preflight.tsf').write_text('\n'.join(lines)+'\n')
 return p

def launch(mode):
 work=workspace(mode)
 with (work/'started.json').open('x') as f: json.dump({'at':now(),'mode':mode,'automatic_retry':False},f)
 env=dict(os.environ,PYTHONHASHSEED=str(C['protocol']['seed']),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MXNET_CPU_WORKER_NTHREADS='8',MXNET_CPU_WORKER_NTHREADS_PROCESS='8',TZ='UTC',PYTHONUNBUFFERED='1')
 env['CUDA_VISIBLE_DEVICES']=C['resources']['gpu_uuid']
 env['LD_LIBRARY_PATH']=str(ROOT/C['python_environment']/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
 env['PATH']=str(ROOT/C['r_environment']/'bin')+os.pathsep+env['PATH']
 cpus=sorted(os.sched_getaffinity(0))[:C['resources']['cpu_affinity_count']]
 cmd=[str(PYTHON),str(WORKER),str(work),mode]
 dump(work/'invocation.json',{'command':cmd,'cpu_affinity':cpus,'environment':{k:env[k] for k in ['PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MXNET_CPU_WORKER_NTHREADS','TZ','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH']}})
 started=time.monotonic()
 with (work/'run.log').open('w') as log:
  process=subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,preexec_fn=lambda:os.sched_setaffinity(0,cpus))
  dump(work/'process.json',{'pid':process.pid,'started_at':now()});print('STARTED',mode,process.pid,flush=True)
  limit=600 if mode=='preflight' else C['resources']['timeout_seconds']
  while process.poll() is None:
   elapsed=time.monotonic()-started
   dump(work/'heartbeat.json',{'pid':process.pid,'alive':True,'elapsed_seconds':elapsed,'at':now()})
   if elapsed>limit:
    print('Hard timeout reached; terminating worker.',flush=True);process.terminate()
    try: process.wait(15)
    except subprocess.TimeoutExpired: process.kill();process.wait()
    dump(work/'timeout.json',{'timeout_seconds':limit,'automatic_retry':False});break
   time.sleep(5)
 code=process.returncode
 dump(work/'exit.json',{'exit_code':code,'elapsed_seconds':time.monotonic()-started,'finished_at':now()})
 dump(work/'heartbeat.json',{'pid':process.pid,'alive':False,'exit_code':code,'at':now()})
 assert code==0, 'Worker failed; retained without automatic retry: '+str(work/'run.log')
 print('COMPLETED',mode,flush=True)

def preflight():
 if (OUT/'preflight/started.json').exists():
  assert (OUT/'preflight/observed/completed.json').exists(),'Preflight previously started; inspect before proceeding'
 else: launch('preflight')
 import numpy as np
 p=OUT/'preflight';obs=p/'observed'
 x=load(obs/'completed.json');assert x['fit_calls']==x['predict_calls']==1
 pred=np.load(obs/'predictions.npy');y=np.load(obs/'targets.npy')
 native=np.loadtxt(p/'results/fixed_horizon_errors/synthetic_preflight_deepar_lag_3_rmse.txt')
 assert np.allclose(np.sqrt(((pred-y)**2).mean(axis=1)),native,rtol=1e-12)
 samples=np.load(obs/'native_samples.npy');assert samples.shape==(3,100,8)
 assert np.isfinite(samples).all()
 dump(OUT/'preflight_checks.json',{'status':'PASS','synthetic_fits':1,'real_fits':0,'checks':['native author TSF loader and function','native fit and prediction once','held-out targets excluded from predictor','100 native paths saved','native rounded median and R RMSE independently checked','serialized model saved']})

def freeze():
 assert load(OUT/'preflight_checks.json')['status']=='PASS'
 if (OUT/'run_manifest.json').exists(): validate(); return
 files=[CONFIG,Path(__file__),WORKER,ROOT/C['data_file'],ROOT/C['data_manifest'],OUT/'preflight_checks.json',OUT/'preflight/observed/pip_freeze.txt']
 files += [p for p in SRC.rglob('*') if p.is_file()]
 files += list((OUT/'evidence').glob('*'))
 files += [ROOT/'scripts/rp1'/name for name in ['verify_k2_deepar_v4_gpu.py','finalize_k2_deepar_v4_gpu.py','build_k2_deepar_report_v4_gpu.py','sync_k2_deepar_documents_v4_gpu.py','run_k2_gpu_recovery_pipeline_v1.py','start_k2_gpu_recovery_v1.sh']]
 files += [OUT/'interruption_diagnosis.json',OUT/'cuda_dependency_sources.json']
 # Hash installed code/dependencies so a package update cannot silently change the real run.
 env=ROOT/C['python_environment']
 files += [p for p in (env/'lib/python3.7/site-packages').rglob('*') if p.is_file() and p.suffix in ('.py','.so')]
 files += [p for p in (env/'lib').glob('*.so*') if p.is_file()]
 files += list((env/'conda-meta').glob('*.json'))
 files += [p for p in (env/'bin').glob('python*') if p.is_file()]
 protected=load(ROOT/'reports/rp1_k2_author_source_20261115_v2/historical_protected.json')
 prior='reports/rp1_k2_author_source_20261115_v2'
 protected.update({prior+'/'+p:h for p,h in load(ROOT/prior/'delivery_manifest.json')['files'].items()})
 prior_cpu=ROOT/'reports/rp1_k2_deepar_20261115_v3'
 protected.update({str(p.relative_to(ROOT)):sha(p) for p in prior_cpu.rglob('*') if p.is_file() and not p.is_symlink() and not any(q.is_symlink() for q in p.parents)})
 dump(OUT/'historical_protected.json',protected)
 dump(OUT/'run_manifest.json',{'frozen_at':now(),'frozen_inputs':{str(p.relative_to(ROOT)):sha(p) for p in files},'real_model_fits':1,'watermark':False,'retries':False})
 for p in [CONFIG,Path(__file__),WORKER]:
  dest=OUT/'frozen'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 print('FROZEN',flush=True)

def validate():
 d=load(OUT/'run_manifest.json')
 for p,h in d['frozen_inputs'].items(): assert sha(ROOT/p)==h, p
 print('VALIDATE PASS',flush=True)

def run():
 validate()
 if (OUT/'condition/observed/completed.json').exists():print('Existing result reused');return
 launch('real')
 dump(OUT/'run_summary.json',{'status':'completed','fit_calls':1,'prediction_calls':1,'model':'DeepAR','watermark':False,'attack':False,'finished_at':now()})

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['preflight','freeze','validate','run'],nargs='?',default='validate')
 globals()[parser.parse_args().action]()
