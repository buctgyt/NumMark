"""Complete the authorized batch after the already-running baseline, without refits."""
from pathlib import Path
import datetime,hashlib,json,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_watermark_s1_20261115_v2_gpu';BASE=ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu';PY=ROOT/'.venv-rp1-k1/bin/python'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def command(script,*args):
 print('EXECUTE',script,*args,flush=True)
 subprocess.run([str(PY),str(ROOT/'scripts/rp1'/script),*args],cwd=ROOT,check=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
try:
 with (OUT/'pipeline_started.json').open('x') as f:json.dump({'at':now(),'authorization':'K2 S1 batch after baseline; no repeats'},f)
 start=time.monotonic()
 while not (BASE/'pipeline_completed.json').exists():
  if (BASE/'pipeline_failed.json').exists():raise RuntimeError('Original baseline pipeline failed; watermark batch not started')
  if time.monotonic()-start>21600:raise TimeoutError('Original baseline not verified within six hours; no watermark condition launched')
  dump(OUT/'pipeline_heartbeat.json',{'at':now(),'stage':'waiting_for_verified_original_baseline','waiting_seconds':time.monotonic()-start})
  time.sleep(10)
 command('run_k2_watermark_s1_v2_gpu.py','prepare')
 dump(OUT/'pipeline_heartbeat.json',{'at':now(),'stage':'running_watermark_batch'})
 command('run_k2_watermark_s1_v2_gpu.py','run')
 command('verify_k2_watermark_s1_v2_gpu.py')
 command('build_k2_watermark_s1_v2_gpu.py')
 command('sync_k2_watermark_s1_v2_gpu.py')
 command('build_research_three_tables_v5.py')
 # Synchronization only changes registry bookkeeping, not any admitted implementation.
 command('run_k2_watermark_s1_v2_gpu.py','validate')
 files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['pipeline.log','pipeline_heartbeat.json','pipeline_completed.json','delivery_manifest.json']}
 dump(OUT/'delivery_manifest.json',{'status':'PASS','files':files})
 result=json.loads((OUT/'run_summary.json').read_text())
 dump(OUT/'pipeline_completed.json',{'status':result['status'],'at':now(),'protection_conditions':result['protection_completed'],'utility_scores':result['utility_completed'],'new_model_fits':0,'verification':'PASS','tables':'synchronized'})
 dump(OUT/'pipeline_heartbeat.json',{'at':now(),'stage':'completed'})
 print('K2_WATERMARK_PIPELINE_COMPLETED',flush=True)
except Exception as exc:
 dump(OUT/'pipeline_failed.json',{'at':now(),'error':repr(exc),'traceback':traceback.format_exc(),'automatic_retry':False})
 try:command('build_k2_watermark_s1_v2_gpu.py')
 except Exception as secondary:print('Report error:',repr(secondary),flush=True)
 raise
