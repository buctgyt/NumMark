#!/usr/bin/env python3
"""Explicit, once-only real-data case evaluation. Immutable pre-registration first."""
import csv
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store,sha,canonical
from watermark.system.console_api.schemas import PlanSpec,ExecutionSpec
from watermark.system.console_api.planning import make_plan
from watermark.system.console_api.execution import prepare_execution,execute,sources
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.robustness_schemas import RobustnessPlanSpec,RobustnessRunSpec
from watermark.system.console_api.utility_storage import UtilityStore
from watermark.system.console_api.utility_schemas import UtilityTaskSpec,UtilityRunSpec
from watermark.system.console_api import utility,robustness

OUT=ROOT/'reports/system_maintenance/console_joint_v5'
STORE=ROOT/'results/system_console_joint_v5'


def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    global OUT
    config_path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'configs/system/console_joint_v5.json'
    if len(sys.argv)>2:OUT=Path(sys.argv[2])
    config=json.loads(config_path.read_text());OUT.mkdir(parents=True,exist_ok=True)
    store=Store(STORE);us=UtilityStore(store);rs=RobustnessStore(store)
    manifest=dict(protocol=config,protocol_sha256=sha(canonical(config).encode()),execution_sources=sources(),utility_sources=utility.sources(),robustness_sources=robustness.sources(),inputs=[])
    prepared=[]
    for case in config['cases']:
        source=Path(case['source']);source=source if source.is_absolute() else ROOT/source
        raw=source.read_bytes();rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))));subset=io.StringIO();w=csv.writer(subset,lineterminator='\n');w.writerows(rows[:case['rows']+1]);data=subset.getvalue().encode()
        if len(rows)-1<case['rows']:raise ValueError('Insufficient source rows')
        manifest['inputs'].append(dict(case=case['id'],source=str(source),source_sha256=sha(raw),input_sha256=sha(data),rows=case['rows'],columns=len(rows[0])))
        prepared.append((case,data))
    lock=OUT/'preregistration.json'
    if lock.exists():
        if json.loads(lock.read_text())!=manifest:raise RuntimeError('Frozen sources/protocol changed; no automatic rerun')
    else:write(lock,manifest)
    allresults=[]
    for case,data in prepared:
        start=time.perf_counter();d,_=store.register(data,case['id']+'_system_case.csv')
        spec=PlanSpec.model_validate(dict(dataset_id=d['id'],name=case['id']+' 系统联合评价（预登记条件）',
            fields=[dict(name=f['name'],permission='allow' if f['name']==case['carrier'] else 'protect',role='id' if f['name']==case['id_field'] else 'target' if f['name']==case['target'] else 'attribute',preserve_integer=False,max_abs_change=case['budget'] if f['name']==case['carrier'] else None) for f in d['fields']],
            methods=[dict(method=m,parameters=case['parameters']) for m in ('QIM','Shehab')]+[dict(method='LSB',parameters=[1])],
            protection=dict(message_bits=len(config['message']),attacks=config['attacks']),
            utility=dict(downstream_task='regression',target_column=case['target'],feature_columns=case['features'],task_reference='ExtraTrees fixed v5',task_loss_max=case['task_loss_max'])))
        # Save one plan per case, resume it rather than creating extra versions.
        existing=store.plans(d['id']);plan=store.plan(existing[0]['id']) if existing else store.save_plan(make_plan(d,spec))
        task,reused=utility.prepare_task(store,us,UtilityTaskSpec(plan_id=plan['id'],model=config['model'],train_fraction=config['train_fraction']))
        if not reused:utility.train(store,us,task['id'])
        task=us.run(task['id']);print(case['id'],'model',task['status'],task.get('metrics'),flush=True)
        if task['status']!='completed':raise RuntimeError(task['error'])
        ids=[]
        for c in plan['candidates']:
            if c['status']!='pending_trial':continue
            record,reused=prepare_execution(store,ExecutionSpec(plan_id=plan['id'],candidate_id=c['id'],message=config['message'],key=config['key']))
            if not reused:execute(store,record['id'])
            record=store.execution(record['id']);print(case['id'],c['method'],c['parameters'],record['status'],record['metrics']['recovery'] if record['metrics'] else record['error'],flush=True)
            if record['status']=='completed':ids.append(record['id'])
        ap,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=plan['id'],requirements=config['attacks']))
        runs,skipped=robustness.prepare_runs(store,rs,ap['id'],RobustnessRunSpec(execution_ids=ids))
        for r in runs:
            if not r['reused']:robustness.execute_attack(store,rs,r['record']['id'])
        ur=utility.prepare_runs(store,us,plan['id'],task['id'],UtilityRunSpec(execution_ids=ids))
        for r in ur:
            if not r['reused']:utility.evaluate(store,us,r['record']['id'])
        scopes={}
        for name,reqs in [('zero_10',[q for q in config['attacks'] if q['attack']=='zero' and q['intensity_percent']==10]),('zero_10_50',[q for q in config['attacks'] if q['attack']=='zero']),('delete_10_50',[q for q in config['attacks'] if q['attack']=='delete'])]:
            a,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=plan['id'],requirements=reqs))
            scopes[name]=dict(protection=robustness.assessment(store,rs,a['id']),joint=utility.joint(store,us,rs,plan['id'],task['id'],a['id']))
        report=dict(case=case,plan=plan,task=task,scopes=scopes,all_conditions=utility.joint(store,us,rs,plan['id'],task['id'],ap['id']),
            elapsed_seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            overhead_scope='single case observed wall time; process lifetime peak RSS; no repeated estimates',store=str(STORE))
        path=OUT/(case['id']+'_results.json')
        if not path.exists():write(path,report)
        allresults.append(dict(case=case['id'],plan_id=plan['id'],task_id=task['id'],report=str(path)))
        print('DONE',case['id'],flush=True)
    write(OUT/'case_index.json',allresults)

if __name__=='__main__':main()
