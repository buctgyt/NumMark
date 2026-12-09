"""Finish current immutable job, then resume pending work on authorized GPU0."""
from pathlib import Path
import json,time,subprocess,os,signal,sys,datetime
R=Path('/home/gaoyutao/OISSTv2'); O=R/'reports/rp1_k2_training_20261116_v1'
plan=json.loads((O/'gpu0_handoff.json').read_text())
def save(name,data):
 (O/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
job=R/plan['current_job']; pid=plan['worker_pid']; supervisor=plan['supervisor_pid']
while True:
 try:
  state=Path('/proc/%d/stat'%pid).read_text().split(') ')[1].split()[0]
 except FileNotFoundError:state='gone'
 if state in ('Z','gone'):break
 time.sleep(2)
if not (job/'completed.json').exists():
 os.kill(supervisor,signal.SIGCONT)
 save('gpu0_handoff_status.json',{'status':'blocked_current_job_incomplete','old_supervisor_resumed':True})
 raise SystemExit('Current job incomplete; no retry, old supervisor resumed')
import run_k2_training_v1 as batch
batch.completed_job(job)
# Old supervisor is paused at its subprocess wait; no next condition can start.
subprocess.run(['systemctl','--user','stop',plan['old_service']],check=True)
save('gpu0_handoff_status.json',{'status':'resuming_on_gpu0','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'completed_job':str(job.relative_to(R))})
original_launch=batch.launch
def gpu0_launch(command,folder,timeout):
 previous=batch.C['gpu_uuid'];batch.C['gpu_uuid']=plan['gpu_uuid']
 try:return original_launch(command,folder,timeout)
 finally:batch.C['gpu_uuid']=previous
batch.launch=gpu0_launch
batch.run(resume=True)
save('gpu0_handoff_status.json',{'status':'batch_completed','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
