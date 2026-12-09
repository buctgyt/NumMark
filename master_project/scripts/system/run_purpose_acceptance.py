#!/usr/bin/env python3
"""Execute the two predeclared real cases once through the deployed HTTP API.

A checkpoint retains submitted IDs across interruptions; no automatic resubmission
or outcome-based parameter tuning. Run the verifier separately to recheck results.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web.service import read_json,write_json,now
from watermark.system.web.csv_data import file_hash


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base-url',default='http://127.0.0.1:8765')
    ap.add_argument('--storage',type=Path,default=ROOT/'results/system_web_v1')
    ap.add_argument('--output',type=Path,default=ROOT/'reports/system_maintenance/web_purpose_v11/real_cases.json')
    args=ap.parse_args()
    def api(path,body=None):
        request=urllib.request.Request(args.base_url+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=120) as f:return json.load(f)
    record=read_json(args.output) if args.output.exists() else {'created_at':now(),'scope':'First executions of predeclared new-data cases; all outcomes retained','cases':[]}
    for name in ('spambase','abalone'):
        entry=next((c for c in record['cases'] if c['name']==name),None)
        if not entry:
            manifest=ROOT/'data/derived/purpose_independent_v1'/name/'manifest.json'
            imported=api('/api/purpose/examples/'+name+'/import',{});info=imported['dataset']
            while info['status'] in ('queued','importing','parsing'):
                time.sleep(.5);info=api('/api/datasets/'+info['id'])
            if info['status']!='ready':raise RuntimeError(info)
            request=imported['preset'];request['configuration']['dataset_id']=info['id']
            checked=api('/api/purpose/preview',request)
            entry={'name':name,'dataset_id':info['id'],'prepared_manifest_sha256':file_hash(manifest),'preview_sha256':checked['preview_sha256'],'request':request}
            # Persist exact checked plan and declaration before submission/outcomes.
            write_json(args.output.parent/(name+'_pre_execution.json'),{'saved_at':now(),'manifest_sha256':file_hash(manifest),**checked})
            job=api('/api/purpose',{'request':request,'preview_sha256':checked['preview_sha256']});entry['run_id']=job['id']
            record['cases'].append(entry);write_json(args.output,record)
            print(name,'submitted',job['id'],flush=True)
        job=api('/api/purpose/'+entry['run_id'])
        while job['status'] in ('queued','running'):
            time.sleep(1);job=api('/api/purpose/'+entry['run_id'])
        entry['status']=job['status']
        if job['status'] not in ('completed','partial'):
            entry['error']=job.get('error');write_json(args.output,record);raise RuntimeError(job)
        report=api('/api/purpose/'+entry['run_id']+'/report')
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        verification=args.output.parent/(name+'_deep_verification.json')
        subprocess.run([sys.executable,str(ROOT/'scripts/system/verify_watermark_purpose.py'),entry['run_id'],'--storage',str(args.storage),'--deep','--output',str(verification)],env=env,check=True)
        entry.update(comparison=report['comparison'],split=report['plan']['split'],resources=report['resources'],
            completed_evaluations=sum(c['status']=='completed' for ts in report['trials'].values() for t in ts for c in t['conditions']),
            failed_trials=sum(t['status']!='completed' for ts in report['trials'].values() for t in ts),deep_verification=read_json(verification),
            selected_ids_differ_between_ber_and_purpose=report['comparison'][0]['selected_ids']!=report['comparison'][2]['selected_ids'],
            task_constraint_changes_distortion_strategy=report['comparison'][1]['selected_ids']!=report['comparison'][2]['selected_ids'])
        write_json(args.output,record)
        print(name,entry['status'],entry['completed_evaluations'],'evaluations',report['comparison'],flush=True)
    record['completed_at']=now();write_json(args.output,record)

if __name__=='__main__':main()
