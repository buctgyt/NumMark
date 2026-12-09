#!/usr/bin/env python3
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store,sha
from watermark.system.console_api.utility_storage import UtilityStore
from watermark.system.console_api.utility_schemas import UtilityTaskSpec,UtilityRunSpec
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api import utility
OUT=ROOT/'reports/system_maintenance/console_joint_v5/full_energy';store=Store(ROOT/'results/system_console_joint_v5');us=UtilityStore(store);rs=RobustnessStore(store)
d=next(d for d in store.datasets() if d['name']=='energy_full_system_case.csv');p=store.plan(store.plans(d['id'])[0]['id'])
protocol=ROOT/'configs/system/console_joint_v5_energy_ridge.json'
locked=dict(protocol=json.loads(protocol.read_text()),protocol_sha256=sha(protocol.read_bytes()),sources=utility.sources(),plan_id=p['id'])
lock=OUT/'ridge_preregistration.json'
if lock.exists():assert json.loads(lock.read_text())==locked
else:lock.write_text(json.dumps(locked,ensure_ascii=False,indent=2)+'\n')
t,reused=utility.prepare_task(store,us,UtilityTaskSpec(plan_id=p['id'],model='ridge'))
if not reused:utility.train(store,us,t['id'])
t=us.run(t['id']);print(json.dumps(t['metrics'],ensure_ascii=False),flush=True)
report=dict(task=t,admission_only=True,protocol=locked)
full=OUT/'energy_full_results.json'
if full.exists() and t['status']=='completed':
    r=json.loads(full.read_text());ids=[x['execution_id'] for x in r['all_conditions']['rows'] if x['execution_id'] and store.execution(x['execution_id'])['status']=='completed']
    for v in utility.prepare_runs(store,us,p['id'],t['id'],UtilityRunSpec(execution_ids=ids)):
        if not v['reused']:utility.evaluate(store,us,v['record']['id'])
    report['scopes']={name:utility.joint(store,us,rs,p['id'],t['id'],scope['joint']['attack_plan_id']) for name,scope in r['scopes'].items()};report['admission_only']=False
(OUT/'ridge_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
