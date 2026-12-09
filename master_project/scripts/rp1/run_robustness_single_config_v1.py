"""Persistent batch orchestration; workers are never retried."""
import argparse, concurrent.futures, subprocess, sys, time
from robustness_single_config_v1 import *

def launch_one(source_id):
 p=OUT/'logs'/f'{source_id}.log';p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:
  r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--source',source_id],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 return dict(source_id=source_id,exit_code=r.returncode,finished_at=now())

def run():
 from build_robustness_single_config_v1 import build
 checked=validate()
 with (OUT/'batch_started.json').open('x') as f:json.dump(dict(at=now(),frozen_files_checked=checked),f)
 sources=[r for r in load(OUT/'sources.json') if r['eligible']]
 # Each source gets one worker invocation. Failed processes remain failed.
 outcomes=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=C['workers']) as pool:
  pending={pool.submit(launch_one,r['id']):r['id'] for r in sources}
  while pending:
   done,_=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    sid=pending.pop(f)
    try:outcomes.append(f.result())
    except Exception as e:outcomes.append(dict(source_id=sid,exit_code=-1,error=str(e)))
   dump(OUT/'worker_outcomes.json',outcomes);build('running')
   print(now(),'finished sources',len(outcomes),'/',len(sources),flush=True)
 dump(OUT/'batch_finished.json',dict(at=now(),workers=outcomes))
 build('verifying')
 from verify_robustness_single_config_v1 import verify
 result=verify();build('completed' if result['passed'] else 'completed_with_issues')
 dump(OUT/'pipeline_completed.json',dict(at=now(),verification_passed=result['passed']))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','validate','run','worker','status']);p.add_argument('--source');a=p.parse_args()
 if a.action=='freeze':freeze()
 elif a.action=='validate':print(validate())
 elif a.action=='worker':worker(a.source)
 elif a.action=='run':run()
 else:
  from build_robustness_single_config_v1 import build
  build('running' if (OUT/'batch_started.json').exists() and not (OUT/'batch_finished.json').exists() else 'prepared')
