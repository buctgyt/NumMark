"""Four once-only PhiMark registrations; no classifier fit/predict operations."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/rp1')]
from src.watermark.benchmark import phimark_source_v1 as phi
from k1_phimark_adapter_v1 import register, extract, keys
from k1_data_adapter import sha, write_json, check_input
from benchmark_contract_v1 import require_admission, native_information_bits, score_information_bits, verify_files, CLAIMS
from k1_utility_gate_v1 import utility_gate

METHOD='PhiMark-k1-v9'
CFG=ROOT/'configs/rp1/k1_phimark_v9.json'
ADMISSION=ROOT/'configs/rp1/k1_phimark_admission_v9.json'
read=lambda p:json.loads(Path(p).read_text())
now=lambda:datetime.now(timezone.utc).isoformat()
rel=lambda p:str(Path(p).relative_to(ROOT))


def validate():
    c=read(CFG)
    assert c['method']==METHOD and c['implementation_profile']==phi.METHOD
    assert c['source_commit']==phi.SOURCE_COMMIT
    assert c['repeats']==1 and c['extra_ecc_crc'] is False and c['attack']=='none'
    assert c['information_bits']==32 and c['zero_watermark'] is True
    assert c['alpha_grid'] is None and c['distortion_budget']==0
    assert c['stages']==['S1','S2'] and set(c['datasets'])=={'dry_bean','htru2'}
    prep=read(ROOT/'configs/rp1/phimark_preparation_v1.json')
    assert c['datasets']==prep['k1_prepared_profile']['datasets'] and c['ga']==prep['ga']
    assert c['input']==prep['input'] and c['native_rules']==prep['native_rules']
    assert c['message']==prep['k1_prepared_profile']['message'] and c['key']==prep['k1_prepared_profile']['root_key']
    for d in c['datasets']:
        for stage in c['stages']:assert require_admission(METHOD,d,stage)==read(ADMISSION)[METHOD]
    for p,h in read(ROOT/c['output']/'historical_protected.json').items():assert sha(ROOT/p)==h,p
    return c


def freeze(c):
    out=ROOT/c['output'];path=out/'run_manifest.json'
    if path.exists():m=read(path);verify_files(m);return m
    paths=set(ROOT/p for p in require_admission(METHOD,'dry_bean','S1')['approved_source_sha256'])
    paths.update([CFG,ADMISSION,Path(__file__),out/'historical_protected.json',
        ROOT/'scripts/rp1/benchmark_contract_v1.py',ROOT/'scripts/rp1/k1_data_adapter.py',
        ROOT/'scripts/rp1/audit_supplemental_classification_files.py',ROOT/'scripts/rp1/k1_utility_gate_v1.py'])
    for d,spec in c['datasets'].items():
        base=ROOT/c['original_results']/d;task=ROOT/spec['config'];prep=read(base/'data/preparation.json')
        assert sha(task)==prep['config_sha256'] and sha(ROOT/prep['source'])==prep['source_sha256']
        for p,h in prep['artifacts'].items():assert sha(base/'data'/p)==h,p
        paths.update([task,base/'data/preparation.json',base/'data/train.npz',base/'data/test.npz',
            base/'data/split_manifest.csv',base/'selected_models.json',base/'raw_predictions.csv',base/'raw_quality.json',ROOT/prep['source']])
        for model in read(base/'selected_models.json')['selected'].values():
            p=base/'candidates'/model['id']/'model.joblib';assert sha(p)==model['model_sha256'];paths.add(p)
    m=dict(started_at=now(),protocol=rel(CFG),status='frozen_before_parameter_search',
        input_sha256={rel(p):sha(p) for p in sorted(paths)},conditions=[f'{d}/{METHOD}/registration/{s}' for d in c['datasets'] for s in c['stages']],
        condition_count=4,repeats_per_condition=1,information_bits=32,attack='none',
        classification_fits=0,prediction_calls=0,source_basis=c['implementation_basis'],
        python=sys.version,java=subprocess.run(['java','-version'],capture_output=True,text=True,check=True).stderr,
        workers=4,ga_threads_per_worker=1)
    for p in [CFG,ADMISSION,Path(__file__)]:
        dst=out/'frozen'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_json(path,m);return m


def claim(d,s):
    identity=dict(dataset=d,method=METHOD,stage=s,operation='zero_registration',credentials='K1-utility-20261114',attack='none')
    name=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    CLAIMS.mkdir(exist_ok=True,parents=True)
    with (CLAIMS/(name+'.json')).open('x') as f:json.dump(dict(identity,started_at=now()),f)


def worker(d,s):
    c=validate();out=ROOT/c['output'];verify_files(read(out/'run_manifest.json'))
    assert d in c['datasets'] and s in c['stages']
    require_admission(METHOD,d,s)
    identity=f'{d}/{METHOD}/registration/{s}';dest=out/identity;dest.mkdir(parents=True,exist_ok=True)
    claim(d,s)
    with (dest/'started.json').open('x') as f:json.dump(dict(started_at=now(),condition=identity),f)
    record=dict(dataset=d,method=METHOD,stage=s,condition=identity,zero_watermark=True,
                original_information_bits=32,watermark_results=[],classification_fits=0,prediction_calls=0)
    try:
        spec=c['datasets'][d];task=read(ROOT/spec['config']);base=ROOT/c['original_results']/d
        host=base/'data'/('test.npz' if s=='S1' else 'train.npz')
        source=dict(np.load(host,allow_pickle=False));x=source['x'];indices=spec['mutable_indices']
        columns=[task['data']['features'][j] for j in indices];candidate=x[:,indices]
        root_key=hashlib.sha256(b'K1-utility-20261114/key').digest()
        payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:4]
        write_json(dest/'scorer_reference.json',dict(payload_hex=payload.hex(),information_bits=32))
        k1,k2=keys(root_key);write_json(dest/'private_credentials.json',dict(key1=k1,key2=k2))
        t=time.perf_counter();parameters,search=phi.select_parameters(candidate,columns,32,c['seed'])
        record['parameter_search_seconds']=time.perf_counter()-t
        write_json(dest/'parameter_search.json',dict(parameters=parameters,columns=search))
        if not parameters:raise ValueError('原生GA未选出适用字段；不更换参数或重跑')
        t=time.perf_counter();marked,side,diag=register(candidate,columns,root_key,payload,parameters)
        record['register_seconds']=time.perf_counter()-t
        if not np.array_equal(marked,candidate):raise ValueError('Zero-watermark adapter changed numerical values')
        write_json(dest/'receiver_certificate.json',side);write_json(dest/'registration_diagnostics.json',diag)
        shutil.copyfile(host,dest/'carrier.npz')
        saved=dict(np.load(dest/'carrier.npz',allow_pickle=False))
        t=time.perf_counter();native=extract(saved['x'][:,indices],columns,root_key,read(dest/'receiver_certificate.json'))
        record['extract_seconds']=time.perf_counter()-t;write_json(dest/'native_extraction.json',native)
        bits=native_information_bits(METHOD,native,32)
        record['recovery']=score_information_bits(bits,payload)
        same={name:bool(np.array_equal(value,saved[name])) for name,value in source.items()}
        numerical=bool(np.array_equal(saved['x'],x));field_checks=check_input(d,saved['x'])
        checks=dict(status='valid' if all(same.values()) and field_checks['passed'] else 'invalid',
                    budget_pass=numerical,constraints_pass=field_checks['passed'],unchanged_arrays=same,
                    modified_cells=int(np.count_nonzero(saved['x']!=x)),total_cells=int(x.size),
                    candidate_cells=int(candidate.size),rows=len(x),all_features=x.shape[1],candidate_features=len(indices),
                    nrmse=0.0 if numerical else None,distortion_budget=0,source_artifact=rel(host),
                    carrier_sha256=sha(dest/'carrier.npz'),source_sha256=sha(host))
        record.update(input_checks=checks,utility_gate=utility_gate(dict(recovery=record['recovery'],input_checks=checks)),
            selected_columns=[p['column'] for p in parameters],rejected_columns=[r['column'] for r in search if not r['eligible']],
            partition_count=sum(p['m'] for p in parameters),empty_partitions=sum(v['empty_partitions'] for v in diag['attributes']),
            auxiliary=dict(net_code_bytes=diag['net_code_bytes'],certificate_bytes=(dest/'receiver_certificate.json').stat().st_size,
                credentials_bytes=(dest/'private_credentials.json').stat().st_size,contains_original_values=False,
                original_message_field=False,empty_partition_message_disclosure=any(v['empty_partitions'] for v in diag['attributes'])))
        write_json(dest/'protection_record.json',record)
        if record['utility_gate']['eligible']:
            models=read(base/'selected_models.json')['selected'];scores=read(base/'raw_quality.json')['results']
            references=[]
            for row in scores:
                family=row['family'];model=models[family]
                assert row['candidate_id']==model['id']
                references.append(dict(family=family,candidate_id=model['id'],source_metrics=row['metrics'],
                    macro_f1_drop=0.0,accuracy_drop=0.0,prediction_change_fraction=0.0,
                    model_path=rel(base/'candidates'/model['id']/'model.joblib'),model_sha256=model['model_sha256'],
                    scores_path=rel(base/'raw_quality.json'),predictions_path=rel(base/'raw_predictions.csv'),
                    evidence='Exact carrier identity; original artifacts reused; no fit or predict'))
            record.update(status='completed_zero_registration',utility_identity_preserved=True,utility_references=references)
        else:record.update(status='utility_skipped',utility_references=[])
    except Exception:record.update(status='failed',error=traceback.format_exc(),utility_references=[])
    record['finished_at']=now();write_json(dest/'result.json',record)
    write_json(dest/'artifacts.json',{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='artifacts.json'})
    print(identity,record['status'],record.get('recovery',{}).get('ber'),flush=True)


def run():
    c=validate();out=ROOT/c['output'];m=freeze(c)
    with (out/'batch_started.json').open('x') as f:json.dump(dict(started_at=now(),conditions=m['conditions']),f)
    def launch(pair):
        d,s=pair;logs=out/'logs';logs.mkdir(exist_ok=True)
        with (logs/f'{d}_{s}.log').open('x') as f:
            p=subprocess.run([sys.executable,__file__,'worker','--dataset',d,'--stage',s],stdout=f,stderr=subprocess.STDOUT,timeout=1200)
        print(d,s,'worker exited',p.returncode,flush=True)
    with ThreadPoolExecutor(max_workers=c['workers']) as pool:list(pool.map(launch,[(d,s) for d in c['datasets'] for s in c['stages']]))
    records=[]
    for condition in m['conditions']:
        p=out/condition/'result.json';records.append(read(p) if p.exists() else dict(condition=condition,status='not_completed'))
    verify_files(m)
    write_json(out/'run_summary.json',dict(finished_at=now(),conditions=records,condition_count=4,
        completed=sum(r['status']=='completed_zero_registration' for r in records),
        classification_fits=0,prediction_calls=0,repeats=1))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',nargs='?',default='validate',choices=['validate','freeze','run','worker'])
    parser.add_argument('--dataset');parser.add_argument('--stage');a=parser.parse_args()
    if a.action=='worker':worker(a.dataset,a.stage)
    elif a.action=='run':run()
    elif a.action=='freeze':freeze(validate());print('Frozen; no experiments run')
    else:validate();print('PhiMark K1 four-condition plan valid; no experiments run')
