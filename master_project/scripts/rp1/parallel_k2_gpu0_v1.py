"""Prefetch pending conditions on GPU0 while the existing GPU1 job finishes."""
import os,time,signal,subprocess,datetime
import run_k2_training_v1 as b
plan=b.load(b.O/'gpu0_handoff.json')
active=b.R/plan['current_job']; oldpid=plan['worker_pid']
def state():
 try:return (b.Path('/proc')/str(oldpid)/'stat').read_text().split(') ')[1].split()[0]
 except FileNotFoundError:return 'gone'
def note(status,**kw):
 b.dump(b.O/'gpu0_parallel_status.json',{'status':status,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw})
base_launch=b.launch
def launch(command,folder,timeout):
 old=b.C['gpu_uuid'];b.C['gpu_uuid']=plan['gpu_uuid']
 try:return base_launch(command,folder,timeout)
 finally:b.C['gpu_uuid']=old
b.launch=launch
base_ensure=b.ensure_job
def ensure(condition,role,clean_hash):
 # A byte-identical input must reuse the existing GPU1 job, never refit it.
 inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')
 digest=b.array_hash(b.np.load(inp,mmap_mode='r'))
 if digest==active.name:
  while state() not in ('Z','gone'):time.sleep(2)
  if not (active/'completed.json').exists():raise RuntimeError('GPU1 job failed; no retry')
 return base_ensure(condition,role,clean_hash)
b.ensure_job=ensure
b.validate_frozen()
clean_hash=b.array_hash(b.np.load(b.R/b.C['train_file'],mmap_mode='r'))
active_condition=b.load(active/'request.json')['condition']
note('gpu0_processing_pending_gpu1_continues',gpu0=plan['gpu_uuid'],gpu1_job=str(active.relative_to(b.R)))
for spec in b.C['methods']:
 for alpha in b.C['alphas']:
  p=b.condition_dir(spec,alpha)
  if str(p.relative_to(b.R))==active_condition or (p/'utility.json').exists():continue
  if not (p/'protection.json').exists():
   if (p/'started.json').exists():raise RuntimeError('Incomplete protection; no retry')
   launch([str(b.R/'.venv-rp1-k1/bin/python'),str(b.R/'scripts/rp1/run_k2_training_v1.py'),'protect','--method',spec['id'],'--alpha',str(alpha)],p,28800)
  record=b.load(p/'protection.json');b.verify_hashes(record['protected_files'])
  if b.utility_gate(record)['eligible']:
   ensure(p,'conversion',clean_hash);ensure(p,'watermark',clean_hash)
  if state() in ('Z','gone'):break
 else:continue
 break
while state() not in ('Z','gone'):time.sleep(2)
if not (active/'completed.json').exists():
 os.kill(plan['supervisor_pid'],signal.SIGCONT)
 raise RuntimeError('GPU1 incomplete; old supervisor resumed to record failure')
b.completed_job(active)
# GPU1 child has exited. Release the old scheduler's lock without restarting it.
subprocess.run(['systemctl','--user','kill','--kill-who=main','--signal=KILL',plan['old_service']],check=True)
subprocess.run(['systemctl','--user','stop',plan['old_service']],check=True)
note('gpu1_completed_resuming_remaining_on_gpu0')
b.run(resume=True)
note('batch_completed')
