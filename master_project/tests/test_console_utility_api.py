"""Software validation; fixture labels are never paper experiments."""
import csv
import io
import json
import copy
import numpy as np
import pytest
from fastapi.testclient import TestClient
from watermark.system.console_api.app import create_app, PREFIX
from watermark.system.console_api import utility, shehab_codec
from watermark.system.console_api.storage import InputError

H={'X-DataMark-Client':'console-v1'}

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path/'store',frontend=tmp_path/'none')) as c:yield c


def setup(c):
    s=io.StringIO();w=csv.writer(s);w.writerow(['id','x','unused','y'])
    for i in range(180):w.writerow([i,(i%30)/10,(i%11)/10,2*(i%30)/10+1])
    d=c.post(PREFIX+'/datasets?filename=fixture.csv',content=s.getvalue().encode(),headers={**H,'Content-Type':'text/csv'}).json()['dataset']
    spec=dict(dataset_id=d['id'],fields=[dict(name=f['name'],permission='allow' if f['name'] in ('x','unused') else 'protect',role='id' if f['name']=='id' else 'target' if f['name']=='y' else 'attribute',max_abs_change=1 if f['name'] in ('x','unused') else None) for f in d['fields']],methods=[dict(method='QIM',parameters=[.5])],protection=dict(message_bits=64,attacks=[]),utility=dict(downstream_task='regression',target_column='y',feature_columns=['x'],task_reference='fixture-ridge',task_loss_max=0))
    p=c.post(PREFIX+'/plans',json=spec,headers=H).json()
    t=c.post(PREFIX+'/utility-tasks',json=dict(plan_id=p['id'],model='ridge'),headers=H)
    assert t.status_code==202,t.text
    task=t.json()['record']['id']
    ids=[]
    for candidate in p['candidates']:
        r=c.post(PREFIX+'/executions',json=dict(plan_id=p['id'],candidate_id=candidate['id'],message='10'*32,key='fixed-software-key'),headers=H)
        assert r.status_code==202,r.text
        ids.append(r.json()['record']['id'])
    return p,task,ids


def joint(c,p,task):return c.get(PREFIX+f"/plans/{p['id']}/joint-assessment",params=dict(task_id=task)).json()


def test_task_evaluation_and_exclusion_are_recomputed_from_saved_predictions(client):
    p,t,ids=setup(client)
    pre=joint(client,p,t)
    assert all(x['status']=='not_evaluated' for x in pre['rows'])
    r=client.post(PREFIX+f"/plans/{p['id']}/utility-tasks/{t}/run",json=dict(execution_ids=ids),headers=H)
    assert r.status_code==202,r.text
    result=joint(client,p,t)
    assert result['task']['metrics']['baseline_qualified']
    used=next(x for x in result['rows'] if x['candidate']['field']=='x')
    unused=next(x for x in result['rows'] if x['candidate']['field']=='unused')
    assert used['status']=='not_met' and unused['status']=='met'
    assert unused['utility']['metrics']['changed_task_input_rows']==0
    assert '不能归因' in unused['utility']['metrics']['interpretation']
    for row in result['rows']:
        u=row['utility'];m=u['metrics']
        raw=client.get(PREFIX+f"/utility-records/{u['id']}/artifacts/predictions.csv").text
        a=np.genfromtxt(io.StringIO(raw),delimiter=',',skip_header=1)
        rmse=lambda col:float(np.sqrt(np.mean((a[:,col]-a[:,1])**2)))
        assert m['rmse_increase']==pytest.approx(rmse(3)-rmse(2))
        assert len(a)==m['evaluation_rows']
    again=client.post(PREFIX+f"/plans/{p['id']}/utility-tasks/{t}/run",json=dict(execution_ids=ids),headers=H).json()
    assert all(x['reused'] for x in again['submitted'])
    assert joint(client,p,t)==result


def test_model_and_threshold_changes_do_not_reembed(client):
    p,t,ids=setup(client)
    spec=copy.deepcopy(p['spec']);spec['utility']['task_loss_max']=100
    p2=client.post(PREFIX+'/plans',json=spec,headers=H).json()
    other=client.post(PREFIX+'/utility-tasks',json=dict(plan_id=p2['id'],model='ridge'),headers=H).json()
    assert other['reused'] and other['record']['id']==t
    bad=client.post(PREFIX+f"/plans/{p2['id']}/utility-tasks/{t}/run",json=dict(execution_ids=ids),headers=H)
    assert bad.status_code==422  # execution must be linked to this saved plan
    with client.app.state.store.connect() as db:assert db.execute('SELECT count(*) FROM executions').fetchone()[0]==2


def test_missing_attacks_and_nrmse_never_pass(client):
    p,t,ids=setup(client)
    spec=copy.deepcopy(p['spec']);spec['protection']['attacks']=[dict(attack='zero',intensity_percent=10,ber_max=.1)];spec['utility']['nrmse_max']=1
    p2=client.post(PREFIX+'/plans',json=spec,headers=H).json()
    client.post(PREFIX+'/utility-tasks',json=dict(plan_id=p2['id'],model='ridge'),headers=H)
    result=joint(client,p2,t)
    assert all(x['status']!='met' for x in result['rows'])
    assert all(any(ch['item']=='NRMSE（未接入）' for ch in x['checks']) for x in result['rows'])


def test_task_rejects_unsupported_type_and_invalid_time(client):
    p,t,ids=setup(client)
    r=client.post(PREFIX+'/utility-tasks',json=dict(plan_id=p['id'],model='ridge',split='time_order',time_column='x'),headers=H)
    assert r.status_code==422
    r=client.post(PREFIX+'/utility-tasks',json=dict(plan_id=p['id'],model='ridge',train_fraction=True),headers=H)
    assert r.status_code==422
    r=client.post(PREFIX+f"/plans/{p['id']}/utility-tasks/{t}/run",json=dict(execution_ids=[ids[0],ids[0]]),headers=H)
    assert r.status_code==422


def test_equal_timestamps_do_not_cross_split():
    raw=b't,x,y\n'+b''.join(f'2026-01-{i//3+1:02d},1,2\n'.encode() for i in range(60))
    tr,te=utility.split_rows(raw,dict(split='time_order',time_column='t',train_fraction=.71))
    assert max(tr)<min(te) and len(tr)%3==0


def test_shehab_is_full_pipeline_with_stable_id_extraction_and_no_truth():
    s=io.StringIO();w=csv.writer(s);w.writerow(['id','v'])
    rng=np.random.default_rng(8)
    for i,v in enumerate(rng.normal(size=1536)):w.writerow([f'fixture-{i}',v])
    raw=s.getvalue().encode()
    marked,context=shehab_codec.encode(raw,field='v',strength=1,message='1010',key='fixture-key',id_field='id')
    bits=shehab_codec.extract(marked,context,'fixture-key')
    assert len(bits)==4 and context['sidecar']['payload_length']==4
    rows=list(csv.reader(io.StringIO(marked.decode())))
    # Reordering preserves stable IDs; deletion requires neither original positions nor truth.
    rev=io.StringIO();cw=csv.writer(rev);cw.writerow(rows[0]);cw.writerows(reversed(rows[1:]))
    assert shehab_codec.extract(rev.getvalue().encode(),context,'fixture-key')==bits
    removed=io.StringIO();cw=csv.writer(removed);cw.writerow(rows[0]);cw.writerows(rows[1::2])
    assert len(shehab_codec.extract(removed.getvalue().encode(),context,'fixture-key'))==4
    assert shehab_codec.extract(b'id,v\n',context,'fixture-key')==[None]*4
    with pytest.raises(InputError):shehab_codec.encode(raw,field='v',strength=1,message='1111',key='fixture-key',id_field='id')


def test_failed_baseline_is_not_a_pass_even_when_task_output_is_unchanged(client,monkeypatch):
    # An intentionally poor fixed predictor is a software fixture, not a trained research model.
    original=utility.predict
    monkeypatch.setattr(utility,'predict',original)
    p,t,ids=setup(client)
    store=client.app.state.store
    # Verify truthful baseline guard with a clean target shift in held-out records,
    # using a separate dataset/task, not tampering with signed results.
    raw='id,x,y\n'+''.join(f'{i},{i%10},{i%10 if i<70 else -(i%10)}\n' for i in range(100))
    d=client.post(PREFIX+'/datasets?filename=poor_baseline.csv',content=raw.encode(),headers={**H,'Content-Type':'text/csv'}).json()['dataset']
    spec=copy.deepcopy(p['spec']);spec['dataset_id']=d['id'];spec['fields']=[f for f in spec['fields'] if f['name']!='unused']
    q=client.post(PREFIX+'/plans',json=spec,headers=H).json()
    r=client.post(PREFIX+'/utility-tasks',json=dict(plan_id=q['id'],model='ridge'),headers=H).json()
    rec=client.get(PREFIX+f"/plans/{q['id']}/utility-records").json()['records'][0]
    assert rec['status']=='completed' and not rec['metrics']['baseline_qualified']
    e=client.post(PREFIX+'/executions',json=dict(plan_id=q['id'],candidate_id=q['candidates'][0]['id'],message='10'*32,key='poor-model-fixture'),headers=H).json()['record']['id']
    client.post(PREFIX+f"/plans/{q['id']}/utility-tasks/{rec['id']}/run",json=dict(execution_ids=[e]),headers=H)
    j=joint(client,q,rec['id'])
    assert all(x['status']!='met' for x in j['rows'])
