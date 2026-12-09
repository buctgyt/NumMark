#!/usr/bin/env python3
"""Independent arithmetic checks from saved CSV/bits, not production metric helpers."""
import csv,io,json,math,sys
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from watermark.system.console_api.storage import Store
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.utility_storage import UtilityStore
OUT=ROOT/'reports/system_maintenance/console_joint_v5'
store=Store(ROOT/'results/system_console_joint_v5');rs=RobustnessStore(store);us=UtilityStore(store)

def table(raw):
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))));return rows[0],[r for r in rows[1:] if r]

def close(a,b):assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),(a,b)

def ber(truth,bits):return sum(i>=len(bits) or bits[i] is None or int(t)!=bits[i] for i,t in enumerate(truth))/len(truth)

checks=[];allrows=[];totals=dict(embeddings=0,attacks=0,utility=0)
for report_path in sorted(OUT.glob('*_results.json'))+list((OUT/'full_energy').glob('energy_full_results.json')):
    report=json.loads(report_path.read_text());plan=report['plan'];task=us.run(report['task']['id']);model=json.loads(us.artifact(task['id'],'model.json'))
    tr,te=model['training_rows'],model['evaluation_rows'];assert not set(tr)&set(te)
    h,raw=table(store.raw_dataset(plan['dataset']['id']));target=h.index(report['case']['target'])
    mean=sum(float(raw[i][target]) for i in tr)/len(tr)
    constant=math.sqrt(sum((float(raw[i][target])-mean)**2 for i in te)/len(te));close(constant,task['metrics']['constant_baseline']['rmse'])
    for row in report['all_conditions']['rows']:
        if not row['execution_id']:continue
        execution=store.execution(row['execution_id'])
        if execution['status']!='completed':
            assert row['clean_ber'] is None and row['status']!='met'
            continue
        truth=store.execution_private(execution['id'])['message']
        bits=json.loads(store.artifact(execution['id'],'extracted_bits.json'))['bits'];close(ber(truth,bits),row['clean_ber'])
        wh,marked=table(store.artifact(execution['id'],'watermarked.csv'));assert h==wh and len(raw)==len(marked)
        col=h.index(execution['field']);deltas=[abs(Decimal(b[col])-Decimal(a[col])) for a,b in zip(raw,marked)]
        assert max(deltas)<=Decimal(str(report['case']['budget']))
        for a,b in zip(raw,marked):assert all(a[j]==b[j] for j in range(len(h)) if j!=col)
        measured=next(m for m in execution['metrics']['distortion']['per_column'] if m['field']==execution['field'])
        close(sum(float(d*d) for d in deltas)/len(deltas),measured['mse']);totals['embeddings']+=1
        for cell in row['conditions']:
            if not cell['record']:continue
            record=cell['record'];assert record['status']=='completed',record
            attackbits=json.loads(rs.artifact(record['id'],'extracted_bits.json'))['bits'];close(ber(truth,attackbits),cell['ber'])
            selection=json.loads(rs.artifact(record['id'],'attack_selection.json'));ah,ar=table(rs.artifact(record['id'],'attacked.csv'))
            if cell['attack']=='delete':
                removed=set(selection['deleted']);assert ar==[r for i,r in enumerate(marked) if i not in removed]
            elif cell['attack']=='zero':
                selected=set(selection['zeroed'])
                for i,(before,after) in enumerate(zip(marked,ar)):
                    assert after[col]==('0' if i in selected else before[col])
                    assert all(before[j]==after[j] for j in range(len(h)) if j!=col)
            totals['attacks']+=1
        u=row['utility'];assert u['status']=='completed',u
        _,pred=table(us.artifact(u['id'],'predictions.csv'));assert [int(r[0]) for r in pred]==te
        for r in pred:close(float(r[1]),float(raw[int(r[0])][target]))
        def rmse(j):return math.sqrt(sum((float(r[j])-float(r[1]))**2 for r in pred)/len(pred))
        m=u['metrics'];close(rmse(2),m['original']['rmse']);close(rmse(3),m['watermarked']['rmse']);close(rmse(3)-rmse(2),m['rmse_increase']);totals['utility']+=1
        for name,scope in report['scopes'].items():
            selected=next(x for x in scope['joint']['rows'] if x['execution_id']==execution['id'])
            protection=next(x for x in scope['protection']['rows'] if x['execution_id']==execution['id'])
            violation=row['clean_ber']!=0 or any(c['ber'] is not None and c['ber']>c['ber_max'] for c in protection['conditions']) or m['rmse_increase']>report['case']['task_loss_max']
            missing=not task['metrics']['baseline_qualified'] or any(c['ber'] is None for c in protection['conditions'])
            expected='not_met' if violation else 'not_evaluated' if missing else 'met';assert selected['status']==expected,(name,selected,expected)
        allrows.append(dict(case=report['case']['id'],method=execution['method'],field=execution['field'],parameter=execution['parameters']['strength'],clean_ber=row['clean_ber'],
            mse=measured['mse'],original_rmse=m['original']['rmse'],watermarked_rmse=m['watermarked']['rmse'],rmse_increase=m['rmse_increase'],baseline_qualified=task['metrics']['baseline_qualified'],
            zero10=next(c['ber'] for c in row['conditions'] if c['attack']=='zero' and c['intensity_percent']==10),zero50=next(c['ber'] for c in row['conditions'] if c['attack']=='zero' and c['intensity_percent']==50),
            delete10=next(c['ber'] for c in row['conditions'] if c['attack']=='delete' and c['intensity_percent']==10),delete50=next(c['ber'] for c in row['conditions'] if c['attack']=='delete' and c['intensity_percent']==50),
            embed_seconds=execution['timings_seconds']['total'],utility_seconds=u['timings_seconds']['total']))
    checks.append(dict(case=report['case']['id'],status='verified',checks=['disjoint train/evaluation rows','constant baseline from training labels','clean and attack BER with erasures','attack transformation from saved selection','field preservation and decimal budget','MSE from original to saved data','paired prediction metrics','independent joint threshold decision']))
ridge_path=OUT/'full_energy/ridge_results.json'
if ridge_path.exists():
    supplemental=json.loads(ridge_path.read_text())
    if not supplemental['admission_only']:
        for row in supplemental['scopes']['zero_10_50']['rows']:
            if not row['utility'] or row['utility']['status']!='completed':continue
            u=row['utility'];_,pred=table(us.artifact(u['id'],'predictions.csv'))
            def error(j):return math.sqrt(sum((float(r[j])-float(r[1]))**2 for r in pred)/len(pred))
            close(error(3)-error(2),u['metrics']['rmse_increase']);close(error(2),supplemental['task']['metrics']['original']['rmse'])
            totals['utility']+=1
        checks.append(dict(case='energy_full_ridge',status='verified',checks=['paired prediction metrics, no new embedding or attacks']))
with (OUT/'measured_results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
(OUT/'independent_verification.json').write_text(json.dumps(dict(status='verified',totals=totals,cases=checks,scope='No re-embedding, re-attacking or re-training; arithmetic and artifact checks only'),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(totals))
