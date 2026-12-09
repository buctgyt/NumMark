#!/usr/bin/env python3
"""Once-only joint comparison; frozen protocol, historical split, no result tuning."""
import csv
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from watermark.system.console_api.storage import Store, sha, canonical, now
from watermark.system.console_api.schemas import PlanSpec, ExecutionSpec
from watermark.system.console_api.planning import make_plan
from watermark.system.console_api.execution import prepare_execution, execute, sources
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.robustness_schemas import RobustnessPlanSpec, RobustnessRunSpec
from watermark.system.console_api.utility_storage import UtilityStore
from watermark.system.console_api.utility_schemas import UtilityTaskSpec, UtilityRunSpec
from watermark.system.console_api import utility, robustness

OUT = ROOT / 'reports/system_maintenance/console_joint_v6'
STORE = ROOT / 'results/system_console_joint_v6'
CONFIG = ROOT / 'configs/system/console_joint_v6_wine.json'


def freeze(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != encoded:
            raise RuntimeError(f'Immutable registration differs: {path}')
    else:
        with path.open('x') as f:
            f.write(encoded)


def input_data():
    historical = np.load(ROOT / 'data/derived/legacy_uniform_v4/D08/prepared.npz', allow_pickle=False)
    old_predictions = np.load(ROOT / 'data/derived/legacy_uniform_v4/D08/baseline_predictions.npz', allow_pickle=False)
    rows = []
    colors = []
    for color in ('red', 'white'):
        with (ROOT / f'data/raw/wine_quality_186/winequality-{color}.csv').open() as f:
            reader = csv.reader(f, delimiter=';')
            headers = next(reader)
            part = list(reader)
        rows.extend(part)
        colors.extend([color] * len(part))
    assert len(rows) == 6497
    assert headers[:-1] == historical['field_names'].tolist()
    assert np.array_equal(np.array([r[:-1] for r in rows], float), historical['values'])
    assert np.array_equal(np.array([r[-1] for r in rows], float), historical['target'])
    tr = old_predictions['train_row_indices'].tolist()
    te = old_predictions['validation_row_indices'].tolist()
    assert len(tr) == 2620 and len(te) == 1286 and not set(tr) & set(te)
    assert not set(historical['group_ids'][tr]) & set(historical['group_ids'][te])
    assert not {tuple(rows[i][:-1]) + (colors[i],) for i in tr} & {tuple(rows[i][:-1]) + (colors[i],) for i in te}
    indices = tr + te
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['row_id'] + headers + ['wine_type_white'])
    for i in indices:
        writer.writerow([historical['row_ids'][i]] + rows[i] + [int(colors[i] == 'white')])
    manifest = dict(source_rows=6497, selected_rows=len(indices), training_rows=len(tr), evaluation_rows=len(te),
                    source_indices=indices, input_training_rows=list(range(len(tr))),
                    input_evaluation_rows=list(range(len(tr), len(indices))),
                    model_features=headers[:-1] + ['wine_type_white'], carrier='alcohol',
                    preserved_numeric_cells=len(indices)*12, duplicate_predictor_groups_cross_split=0,
                    transformations=['semicolon-to-comma CSV serialization; original numeric cell text unchanged',
                                     'reuse historical train then validation row membership/order',
                                     'append protected original row IDs and protected white-wine indicator'],
                    excluded_phases=['development', 'calibration'],
                    historical_test_exposure='Previously evaluated benchmark split; no claim of an untouched external test set')
    return stream.getvalue().encode(), manifest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    raw, selection = input_data()
    files = [CONFIG, Path(__file__), ROOT/'data/derived/legacy_uniform_v4/D08/prepared.npz',
             ROOT/'data/derived/legacy_uniform_v4/D08/baseline_predictions.npz',
             ROOT/'data/derived/legacy_uniform_v4/D08/metadata.json',
             *[ROOT/f'data/raw/wine_quality_186/winequality-{c}.csv' for c in ('red','white')]]
    registration = dict(config=config, source_hashes={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in files},
                        input_sha256=sha(raw), selection=selection, execution_sources=sources(),
                        utility_sources=utility.sources(), robustness_sources=robustness.sources())
    freeze(OUT/'preregistration.json', registration)
    (OUT/'wine_original.csv').write_bytes(raw)
    store=Store(STORE); us=UtilityStore(store); rs=RobustnessStore(store)
    d,_=store.register(raw,'wine_historical_train_validation_original.csv')
    base=dict(dataset_id=d['id'], name='Wine Quality：固定任务联合比较 v6',
        fields=[dict(name=f['name'],permission='allow' if f['name']==config['carrier'] else 'protect',
                     role='id' if f['name']=='row_id' else 'target' if f['name']=='quality' else 'attribute',
                     preserve_integer=False,max_abs_change=config['budget'] if f['name']==config['carrier'] else None) for f in d['fields']],
        methods=[dict(method=m,parameters=config['parameters']) for m in ('QIM','Shehab')]+[dict(method='LSB',parameters=[1])],
        protection=dict(message_bits=len(config['message']),attacks=config['attacks']),
        utility=dict(downstream_task='regression',target_column='quality',feature_columns=selection['model_features'],
                     task_reference='One ExtraTrees profile, original historical training rows, fixed validation rows',task_loss_max=None))
    # Store permits immutable versions; a small ID ledger makes interrupted resumes explicit.
    ledger_path=OUT/'run_ids.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    if not ledger:
        p=store.save_plan(make_plan(d,PlanSpec.model_validate(base)))
        ledger['admission_plan_id']=p['id']; ledger_path.write_text(json.dumps(ledger,indent=2))
    admission_plan=store.plan(ledger['admission_plan_id'])
    fraction=(selection['training_rows']+.25)/selection['selected_rows']
    task,reused=utility.prepare_task(store,us,UtilityTaskSpec(plan_id=admission_plan['id'],model=config['model'],train_fraction=fraction))
    if not reused: utility.train(store,us,task['id'])
    task=us.run(task['id'])
    if task['status']!='completed': raise RuntimeError('Task failed or interrupted; no retry: '+str(task['error']))
    assert task['condition']['parameters'] == {k:v for k,v in config['model_parameters'].items() if k!='random_state'}
    assert task['condition']['seed']==config['model_parameters']['random_state']
    model=json.loads(us.artifact(task['id'],'model.json'))
    assert model['training_rows']==selection['input_training_rows'] and model['evaluation_rows']==selection['input_evaluation_rows']
    m=task['metrics']; ratio=1-m['original']['rmse']/m['constant_baseline']['rmse']
    admitted=m['original']['r2']>=config['model_admission']['r2_min'] and ratio>=config['model_admission']['rmse_reduction_vs_training_mean_min']
    absolute_limit=m['original']['rmse']*config['utility_relative_rmse_increase_max']
    admission=dict(task=task, rmse_reduction_vs_training_mean=ratio, admitted=admitted,
                   utility_absolute_rmse_increase_max=absolute_limit, relative_limit=config['utility_relative_rmse_increase_max'])
    freeze(OUT/'task_admission.json',admission)
    print('BASELINE',json.dumps(admission,ensure_ascii=False),flush=True)
    if not admitted:
        print('Model admission failed; stop before watermarks. No automatic model search.',flush=True);return
    base['utility']['task_loss_max']=absolute_limit
    if 'comparison_plan_id' not in ledger:
        p=store.save_plan(make_plan(d,PlanSpec.model_validate(base)))
        ledger['comparison_plan_id']=p['id']; ledger_path.write_text(json.dumps(ledger,indent=2))
    plan=store.plan(ledger['comparison_plan_id'])
    linked,reused=utility.prepare_task(store,us,UtilityTaskSpec(plan_id=plan['id'],model=config['model'],train_fraction=fraction))
    assert reused and linked['id']==task['id']
    freeze(OUT/'pre_embedding_registration.json',dict(plan=plan,task_id=task['id'],task_sha256=task['record_sha256'],
            model_sha256=sha(us.artifact(task['id'],'model.json')),absolute_limit=absolute_limit,
            preregistration_sha256=sha((OUT/'preregistration.json').read_bytes()),frozen_before_embedding=True))
    start=time.perf_counter(); ids=[]
    for c in plan['candidates']:
        if c['status']!='pending_trial':
            print('PREFLIGHT',c['method'],c['parameters'],c['status'],flush=True);continue
        r,reused=prepare_execution(store,ExecutionSpec(plan_id=plan['id'],candidate_id=c['id'],message=config['message'],key=config['key']))
        if not reused: execute(store,r['id'])
        r=store.execution(r['id'])
        print('EMBED',c['method'],c['parameters'],r['status'],r['metrics']['recovery'] if r['metrics'] else r['error'],flush=True)
        if r['status']=='completed': ids.append(r['id'])
    ap,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=plan['id'],requirements=config['attacks']))
    runs,skipped=robustness.prepare_runs(store,rs,ap['id'],RobustnessRunSpec(execution_ids=ids))
    for item in runs:
        r=item['record']
        if not item['reused']: robustness.execute_attack(store,rs,r['id'])
        final=rs.run(r['id']);print('ATTACK',r['condition']['attack'],r['condition']['intensity_percent'],final['status'],flush=True)
    runs=utility.prepare_runs(store,us,plan['id'],task['id'],UtilityRunSpec(execution_ids=ids))
    for item in runs:
        if not item['reused']: utility.evaluate(store,us,item['record']['id'])
    scopes={}
    for name,requirements in [('zero_10',[config['attacks'][0]]),('zero_10_50',config['attacks'][:2]),('delete_10_50',config['attacks'][2:]),('all_four',config['attacks'])]:
        a,_=robustness.prepare_plan(store,rs,RobustnessPlanSpec(plan_id=plan['id'],requirements=requirements))
        scopes[name]=dict(protection=robustness.assessment(store,rs,a['id']),joint=utility.joint(store,us,rs,plan['id'],task['id'],a['id']))
    result=dict(protocol=config,plan=plan,task=task,admission=admission,selection=selection,scopes=scopes,
                all_conditions=utility.joint(store,us,rs,plan['id'],task['id'],ap['id']),skipped_attacks=skipped,
                source_store=str(STORE),elapsed_seconds_after_model=time.perf_counter()-start,
                created_at=now(),pid=os.getpid())
    if not (OUT/'wine_results.json').exists():freeze(OUT/'wine_results.json',result)
    print('COMPLETED',flush=True)


if __name__=='__main__':main()
