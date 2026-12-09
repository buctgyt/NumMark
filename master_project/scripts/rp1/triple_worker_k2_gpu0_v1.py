"""Three GPU0 condition workers, preserving in-flight jobs and exact-input reuse."""
import os,time,subprocess,fcntl,concurrent.futures,datetime,threading
import run_k2_training_v1 as b
P=b.load(b.O/'gpu0_triple_plan.json');b.C['gpu_uuid']=P['gpu_uuid']
status_lock=threading.Lock();states={}
def state(pid):
 try:return (b.Path('/proc')/str(pid)/'stat').read_text().split(') ')[1].split()[0]
 except FileNotFoundError:return 'gone'
def note(key,value):
 with status_lock:
  states[key]=value;b.dump(b.O/'gpu0_triple_status.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':states})
def await_existing(job,pid):
 while state(pid) not in ('Z','gone'):time.sleep(2)
 if not (job/'completed.json').exists():raise RuntimeError('Existing training incomplete; no retry: '+str(job))
 b.completed_job(job)
def launch(command,folder,timeout):
 folder.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MXNET_CPU_WORKER_NTHREADS='8',PYTHONHASHSEED=str(b.C['seed']),TZ='UTC',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES=P['gpu_uuid'],LD_LIBRARY_PATH=str(b.R/b.C['environment']/'lib'))
 start=time.monotonic()
 with (folder/'run.log').open('w') as log:
  proc=subprocess.Popen(command,cwd=b.R,env=env,stdout=log,stderr=subprocess.STDOUT)
  note(str(folder.relative_to(b.R)),{'pid':proc.pid,'status':'running','gpu':0})
  try:code=proc.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   proc.terminate()
   try:proc.wait(15)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
   code=proc.returncode
 b.dump(folder/'process_exit.json',{'exit_code':code,'elapsed_seconds':time.monotonic()-start})
 note(str(folder.relative_to(b.R)),{'pid':proc.pid,'status':'completed' if code==0 else 'error'})
 if code:raise RuntimeError('Worker failed; no retry: '+str(folder))
b.launch=launch
base_ensure=b.ensure_job
locks=b.O/'gpu0_triple_job_locks';locks.mkdir(exist_ok=True)
def ensure(condition,role,clean_hash):
 inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')
 digest=b.array_hash(b.np.load(inp,mmap_mode='r'));job=b.O/'jobs'/digest
 with (locks/digest).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if digest in P['existing_jobs']:await_existing(job,P['existing_jobs'][digest])
  return base_ensure(condition,role,clean_hash)
b.ensure_job=ensure
b.validate_frozen();clean_hash=b.array_hash(b.np.load(b.R/b.C['train_file'],mmap_mode='r'))
def condition(spec,alpha):
 p=b.condition_dir(spec,alpha)
 if not (p/'protection.json').exists():
  if (p/'started.json').exists():raise RuntimeError('Incomplete protection; no retry')
  launch([str(b.R/'.venv-rp1-k1/bin/python'),str(b.R/'scripts/rp1/run_k2_training_v1.py'),'protect','--method',spec['id'],'--alpha',str(alpha)],p,28800)
 rec=b.load(p/'protection.json');b.verify_hashes(rec['protected_files'])
 if b.utility_gate(rec)['eligible']:
  ensure(p,'conversion',clean_hash);ensure(p,'watermark',clean_hash)
 note('condition:'+str(p.relative_to(b.R)),'ready_for_final_scoring')
# The first two workers wait for existing GPU0 jobs, occupying two slots.
# The third starts a new independent condition; paused schedulers cannot race.
queue=[]
for spec in b.C['methods']:
 for alpha in b.C['alphas']:
  p=b.condition_dir(spec,alpha)
  if (p/'utility.json').exists() or str(p.relative_to(b.R))==P['gpu1_condition']:continue
  queue.append((spec,alpha))
assert str(b.condition_dir(*queue[0]).relative_to(b.R))==P['gpu0_condition']
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 futures=[pool.submit(condition,*args) for args in queue]
 errors=[]
 for f in futures:
  try:f.result()
  except Exception as e:errors.append(repr(e))
if errors:
 note('errors',errors);raise RuntimeError('Conditions failed; saved outputs preserved, no retries')
for digest,pid in P['existing_jobs'].items():await_existing(b.O/'jobs'/digest,pid)
for service in P['paused_services']:
 subprocess.run(['systemctl','--user','kill','--kill-who=main','--signal=KILL',service],check=True)
 subprocess.run(['systemctl','--user','stop',service],check=True)
b.run(resume=True)
note('batch','completed')
