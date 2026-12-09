"""Eight authorized S2 conditions; shared GPU slots and single-input fit locks."""
from pathlib import Path
import concurrent.futures,threading,subprocess,os,time,fcntl,json,traceback
import run_electricity_four_s2_v1 as electricity
import run_tourism_four_s2_v1 as tourism
R=electricity.R;O=R/'reports/rp1_forecast_four_20261117_v1'
from forecast_four_gpu_v1 import gpu_slot
status_lock=threading.Lock();statuses={};gpu_slots={b.C['dataset']:threading.Semaphore(3) for b in (electricity,tourism)}
def note(folder,obj):
 with status_lock:
  statuses[str(folder.relative_to(R))]=obj;electricity.dump(O/'S2_progress.json',{'workers':statuses,'updated_unix':time.time()})
def install(b):
 def launch(command,folder,timeout):
  is_training=Path(command[1]).name.startswith('train_')
  sem=gpu_slots[b.C['dataset']] if is_training else threading.Semaphore(1)
  note(folder,{'status':'queued','training':is_training})
  with sem, (gpu_slot(b.C['gpu_uuid']) if is_training else __import__('contextlib').nullcontext()):
   env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED=str(b.C['seed']),TZ='UTC',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES=b.C['gpu_uuid'],LD_LIBRARY_PATH=str(R/b.C['environment']/'lib'))
   folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
   with (folder/'run.log').open('w') as log:
    proc=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT);note(folder,{'status':'running','pid':proc.pid,'training':is_training,'started_unix':time.time()})
    try:code=proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
     proc.terminate()
     try:proc.wait(15)
     except subprocess.TimeoutExpired:proc.kill();proc.wait()
     code=proc.returncode
   b.dump(folder/'process_exit.json',{'exit_code':code,'elapsed_seconds':time.monotonic()-start});note(folder,{'status':'completed' if code==0 else 'error','elapsed_seconds':time.monotonic()-start,'training':is_training})
   if code:raise RuntimeError('Worker failed, no retry: '+str(folder))
 b.launch=launch;base=b.ensure_job
 locks=b.O/'job_locks';locks.mkdir(parents=True,exist_ok=True)
 def ensure(condition,role,clean_hash):
  if not b.utility_gate(b.load(condition/'protection.json'))['eligible']:raise PermissionError('Gate closed')
  inp=condition/('train.npy' if role=='watermark' else 'conversion.npy');digest=b.array_hash(b.np.load(inp,mmap_mode='r'))
  with (locks/digest).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);return base(condition,role,clean_hash)
 b.ensure_job=ensure
 return launch

def run():
 with (O/'S2_batch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  electricity.claim(O/'S2_batch_started.json',{'conditions':8,'gpu_workers':6,'retry':False})
  jobs=[]
  for b in (tourism,electricity):
   b.validate_frozen();launch=install(b);b.claim(b.O/'batch_started.json',{'conditions':4,'automatic_retry':False})
   clean_hash=b.array_hash(b.np.load(R/b.C['train_file'],mmap_mode='r'))
   for spec in b.C['methods']:jobs.append((b,launch,spec,clean_hash))
  def condition(args):
   b,launch,spec,clean_hash=args;p=b.condition_dir(spec,.01)
   launch([str(R/'.venv-rp1-k1/bin/python'),str(R/b.C['batch_entrypoint']),'protect','--method',spec['id'],'--alpha','0.01'],p,28800)
   rec=b.load(p/'protection.json');b.verify_hashes(rec['protected_files'])
   if b.utility_gate(rec)['eligible']:
    # Fits can run concurrently across conditions; identical conversions share a lock.
    b.ensure_job(p,'watermark',clean_hash);b.ensure_job(p,'conversion',clean_hash)
   note(p,{'status':'ready_for_scoring','ber':rec['recovery']['ber'],'eligible':rec['gate']['eligible']})
  errors=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
   for f in concurrent.futures.as_completed([pool.submit(condition,j) for j in jobs]):
    try:f.result()
    except Exception:errors.append(traceback.format_exc())
  if errors:electricity.dump(O/'S2_batch_errors.json',errors);raise RuntimeError('Batch errors, no automatic retry')
  for b in (tourism,electricity):b.run(resume=True)
  summaries={k:electricity.load(O/(k+'_S2')/'run_summary.json') for k in ('electricity','tourism')}
  electricity.dump(O/'S2_summary.json',{'status':'completed','datasets':summaries,'conditions':8,'new_fits':sum(s['new_fits'] for s in summaries.values())})
  print('ALL_EIGHT_S2_CONDITIONS_COMPLETED',flush=True)
if __name__=='__main__':run()
