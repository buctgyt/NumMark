"""Three GPU0 workers; per-input locks prevent duplicate conversion/model fits."""
import os,time,subprocess,fcntl,threading,concurrent.futures
import run_tourism_training_v1 as b
status_lock=threading.Lock();statuses={}
def note(path,obj):
 with status_lock:
  statuses[str(path.relative_to(b.R))]=obj;b.dump(b.O/'parallel_progress.json',{'workers':statuses,'updated_unix':time.time()})
def launch(command,folder,timeout):
 folder.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED=str(b.C['seed']),TZ='UTC',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES=b.C['gpu_uuid'],LD_LIBRARY_PATH=str(b.R/b.C['environment']/'lib'))
 start=time.monotonic()
 with (folder/'run.log').open('w') as log:
  proc=subprocess.Popen(command,cwd=b.R,env=env,stdout=log,stderr=subprocess.STDOUT);note(folder,{'status':'running','pid':proc.pid})
  try:code=proc.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   proc.terminate()
   try:proc.wait(15)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
   code=proc.returncode
 b.dump(folder/'process_exit.json',{'exit_code':code,'elapsed_seconds':time.monotonic()-start});note(folder,{'status':'completed' if code==0 else 'error','elapsed_seconds':time.monotonic()-start})
 if code:raise RuntimeError('Worker failed; no retry: '+str(folder))
b.launch=launch;base_ensure=b.ensure_job
locks=b.O/'job_locks';locks.mkdir(exist_ok=True)
def ensure(condition,role,clean_hash):
 if not b.utility_gate(b.load(condition/'protection.json'))['eligible']:raise PermissionError('Gate closed')
 inp=condition/('train.npy' if role=='watermark' else 'conversion.npy');digest=b.array_hash(b.np.load(inp,mmap_mode='r'))
 with (locks/digest).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);return base_ensure(condition,role,clean_hash)
b.ensure_job=ensure
if __name__=='__main__':
 b.validate_frozen();b.claim(b.O/'batch_started.json',{'conditions':24,'workers':b.C['training_policy']['GPU_workers'],'automatic_retry':False})
 clean_hash=b.array_hash(b.np.load(b.R/b.C['train_file'],mmap_mode='r'))
 def condition(spec,alpha):
  p=b.condition_dir(spec,alpha)
  launch([str(b.R/'.venv-rp1-k1/bin/python'),str(b.R/'scripts/rp1/run_tourism_training_v1.py'),'protect','--method',spec['id'],'--alpha',str(alpha)],p,28800)
  rec=b.load(p/'protection.json');b.verify_hashes(rec['protected_files'])
  if b.utility_gate(rec)['eligible']:ensure(p,'conversion',clean_hash);ensure(p,'watermark',clean_hash)
  note(p,{'status':'ready_for_final_scoring','eligible':rec['gate']['eligible']})
 with (b.O/'parallel.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with concurrent.futures.ThreadPoolExecutor(max_workers=b.C['training_policy']['GPU_workers']) as pool:
   fs=[pool.submit(condition,s,a) for s in b.C['methods'] for a in b.C['alphas']];errors=[]
   for f in fs:
    try:f.result()
    except Exception as e:errors.append(repr(e))
  if errors:b.dump(b.O/'batch_errors.json',errors);raise RuntimeError('Conditions failed; no retry')
 b.run(resume=True)
