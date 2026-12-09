"""Wait for the already-started condition, verify once, then publish its result."""
from pathlib import Path
import datetime, hashlib, json, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu'
PYTHON=ROOT/'.venv-rp1-k2/bin/python'; DOC_PYTHON=ROOT/'.venv-rp1-k1/bin/python'
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(script,python=PYTHON):
 command=[str(python),str(ROOT/'scripts/rp1'/script)]
 print('EXECUTE',script,flush=True);subprocess.run(command,cwd=ROOT,check=True)
def publish():
 run('build_k2_deepar_report_v4_gpu.py');run('sync_k2_deepar_documents_v4_gpu.py');run('build_research_three_tables_v5.py',DOC_PYTHON)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
try:
 with (OUT/'finalizer_started.json').open('x') as f:json.dump({'at':now(),'operation':'observe existing run; no fits or predictions'},f)
 started=time.monotonic()
 while not (OUT/'condition/exit.json').exists():
  if time.monotonic()-started>22500:raise TimeoutError('No terminal execution record after configured training limit; inspect worker')
  dump(OUT/'finalizer_heartbeat.json',{'at':now(),'state':'waiting_for_existing_training','seconds':time.monotonic()-started})
  time.sleep(10)
 exit_record=json.loads((OUT/'condition/exit.json').read_text())
 if exit_record['exit_code']!=0:raise RuntimeError('Native condition failed; no automatic retry')
 run('verify_k2_deepar_v4_gpu.py')
 publish()
 # Assert the current tables expose the new model, without changing old experiment counts.
 current=json.loads((ROOT/'configs/rp1/k2_current_execution.json').read_text())
 assert current['status']=='raw_baseline_completed' and current['selected_model']=='DeepAR'
 tables=json.loads((ROOT/'reports/rp1_three_tables_20261115_v5/verification.json').read_text())
 assert tables['status']=='PASS' and tables['formal_scores']==576 and tables['protection_conditions']==276
 for filename in ['数据集与任务表.html','实验结果汇总表.html']:
  content=(ROOT/'reports/rp1_three_tables_20261115_v5'/filename).read_text()
  assert 'DeepAR原始基线完成' in content and '训练中' not in content
 # Freeze delivery files, excluding changing supervisor heartbeats.
 files={}
 for p in OUT.rglob('*'):
  if p.is_file() and not p.name.startswith('supervisor') and not any(parent.is_symlink() for parent in p.parents) and p.name not in ['delivery_manifest.json','finalizer.log','finalizer_heartbeat.json','pipeline_completed.json']:
   files[str(p.relative_to(OUT))]=sha(p)
 dump(OUT/'delivery_manifest.json',{'status':'PASS','files':files})
 dump(OUT/'pipeline_completed.json',{'status':'completed','at':now(),'verification':'PASS','documents':'synchronized','new_watermark_experiments':0})
 print('PIPELINE_COMPLETED',flush=True)
except Exception as exc:
 dump(OUT/'pipeline_failed.json',{'status':'failed','at':now(),'error':repr(exc),'automatic_retry':False})
 try:publish()
 except Exception as secondary:print('Status publication failed:',repr(secondary),flush=True)
 raise
