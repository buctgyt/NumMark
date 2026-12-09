"""Host-service supervisor for the user-authorized recovery; no automatic retries."""
from pathlib import Path
import datetime, json, os, signal, subprocess, sys, time, traceback
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu'
PY=ROOT/'.venv-rp1-k2/bin/python'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(name,x):
 p=OUT/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def stage(name,script,*args):
 cmd=[str(PY),str(ROOT/'scripts/rp1'/script),*args]
 print('STAGE',name,cmd,flush=True)
 p=subprocess.Popen(cmd,cwd=ROOT,start_new_session=True)
 dump('supervisor_stage.json',{'stage':name,'pid':p.pid,'command':cmd,'at':now()})
 start=time.monotonic()
 while p.poll() is None:
  dump('supervisor_heartbeat.json',{'stage':name,'pid':p.pid,'alive':True,'at':now(),'stage_elapsed_seconds':time.monotonic()-start})
  if time.monotonic()-start>43200:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(15)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
   raise TimeoutError('12 hour supervisor stage limit: '+name)
  time.sleep(5)
 dump('supervisor_'+name+'_exit.json',{'exit_code':p.returncode,'at':now()})
 if p.returncode:raise RuntimeError(name+' failed with code '+str(p.returncode))

try:
 with (OUT/'supervisor_started.json').open('x') as f:json.dump({'at':now(),'pid':os.getpid(),'ppid':os.getppid(),'cgroup':Path('/proc/self/cgroup').read_text(),'authorization':'explicit user approval to rerun interrupted baseline on GPU and persistent host service','automatic_retry':False},f)
 stage('baseline','run_k2_deepar_v4_gpu.py','run')
 stage('baseline_publication','finalize_k2_deepar_v4_gpu.py')
 stage('watermark','pipeline_k2_watermark_s1_v2_gpu.py')
 dump('supervisor_completed.json',{'at':now(),'status':'completed'})
 dump('supervisor_heartbeat.json',{'at':now(),'stage':'completed','alive':False})
except BaseException as e:
 dump('supervisor_failed.json',{'at':now(),'error':repr(e),'traceback':traceback.format_exc(),'automatic_retry':False})
 raise
