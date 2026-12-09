"""API and persistence checks on small synthetic CSVs; no watermark experiments."""
import copy
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from watermark.system.console_api.app import create_app, PREFIX
from watermark.system.console_api.storage import Store, profile_csv, InputError

HEADERS={'X-DataMark-Client':'console-v1'}
RAW=b'id,a,b,target\n1,1.25,2,0\n2,1.75,4,1\n3,2.25,6,0\n4,2.75,8,1\n'

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path/'store',frontend=tmp_path/'no-front')) as c:
        yield c


def register(c,raw=RAW):
    r=c.post(PREFIX+'/datasets?filename=table.csv',content=raw,headers={**HEADERS,'Content-Type':'text/csv'})
    assert r.status_code==200,r.text
    return r.json()['dataset']


def spec(d):
    return dict(dataset_id=d['id'],name='前置检查测试方案',fields=[dict(name=f['name'],permission='allow' if f['name']=='b' else 'protect',role='id' if f['name']=='id' else 'target' if f['name']=='target' else 'attribute',preserve_integer=f['kind']=='integer',max_abs_change=2 if f['name']=='b' else None) for f in d['fields']],methods=[dict(method='QIM',parameters=[1,2,5]),dict(method='LSB',parameters=[1])],protection=dict(task='message',message_bits=4,clean_ber_max=0,attacks=[dict(attack='update',intensity_percent=50,ber_max=.01)]),utility=dict(nrmse_max=.01,downstream_task='none',target_column=None,feature_columns=[],task_reference='',task_loss_max=None),parent_plan_id=None)


def save(c,s):
    r=c.post(PREFIX+'/plans',json=s,headers=HEADERS)
    assert r.status_code==201,r.text
    return r.json()


def test_registration_preserves_bytes_version_and_deduplicates(client):
    d=register(client);d2=register(client)
    assert d['id']==d2['id']
    assert d['sha256']==hashlib.sha256(RAW).hexdigest()
    assert d['transformations']==[]
    assert d['row_count']==4 and d['fields'][1]['kind']=='numeric'
    with client.app.state.store.connect() as db:
        assert db.execute('SELECT raw FROM datasets').fetchone()[0]==RAW
    changed=register(client,RAW.replace(b'1.25',b'1.26'))
    assert changed['id']!=d['id'] and changed['sha256']!=d['sha256']


def test_candidates_are_pending_never_measured(client):
    p=save(client,spec(register(client)))
    status={(c['method'],c['parameters']['strength']):c['status'] for c in p['candidates']}
    assert status=={('QIM',1):'pending_trial',('QIM',2):'pending_trial',('QIM',5):'blocked',('LSB',1):'pending_trial'}
    assert {c['field'] for c in p['candidates']}=={'b'}
    assert p['metrics'] is None and p['experiments_run']==0 and p['execution_enabled']
    assert all(c['metrics'] is None and not c['execution_ready'] for c in p['candidates'])
    assert all(c['capacity']['effective_capacity_bits'] is None for c in p['candidates'])
    assert client.get(PREFIX+'/plans/'+p['id']).json()==p


def test_unknown_permissions_are_not_auto_approved(client):
    s=spec(register(client));s['fields'][0]['permission']='unknown'
    p=save(client,s)
    assert not any(c['status']=='pending_trial' for c in p['candidates'])
    assert any(c['status']=='needs_information' for c in p['candidates'])


def test_role_conflicts_block_even_direct_api_calls(client):
    s=spec(register(client));s['fields'][0].update(permission='allow',max_abs_change=1)
    p=save(client,s)
    assert all(c['status']=='blocked' for c in p['candidates'])
    assert any(c['code']=='protected_role' for c in p['global_checks'])


def test_capacity_is_only_necessary_count_and_short_data_blocks(client):
    s=spec(register(client));s['protection']['message_bits']=64
    p=save(client,s)
    assert all(c['status']=='blocked' for c in p['candidates'])
    assert all(c['capacity']['available_cells']==4 for c in p['candidates'])
    assert all(c['capacity']['effective_capacity_bits'] is None for c in p['candidates'])


def test_missing_budget_requires_information(client):
    s=spec(register(client));s['fields'][2]['max_abs_change']=None
    p=save(client,s)
    assert all(c['status']=='needs_information' for c in p['candidates'])


def test_decimal_carrier_rejects_lsb_without_rounding(client):
    s=spec(register(client));s['fields'][2]['permission']='protect';s['fields'][1].update(permission='allow',max_abs_change=2)
    p=save(client,s)
    assert next(c for c in p['candidates'] if c['method']=='LSB')['status']=='blocked'
    assert any(c['method']=='QIM' and c['status']=='pending_trial' for c in p['candidates'])


def test_invalid_parameter_points_retained_with_reasons(client):
    s=spec(register(client));s['methods']=[dict(method='QIM',parameters=[-1,0,.5,1]),dict(method='LSB',parameters=[1,2])]
    p=save(client,s)
    assert len(p['candidates'])==6
    assert sum(c['status']=='pending_trial' for c in p['candidates'])==2


def test_missing_and_nonfinite_fields_do_not_become_zero(client):
    raw=b'id,a,b,target\n1,,2,0\n2,NaN,4,1\n3,x,6,0\n4,2.75,8,1\n'
    d=register(client,raw);f=d['fields'][1]
    assert (f['missing'],f['nonfinite'],f['non_numeric'])==(1,1,1)
    s=spec(d);s['fields'][2]['permission']='protect';s['fields'][1].update(permission='allow',max_abs_change=2)
    assert all(c['status']=='blocked' for c in save(client,s)['candidates'])


def test_unintegrated_method_not_called_incompatible(client):
    s=spec(register(client));s['methods']=[dict(method='HGW',parameters=[1])]
    p=save(client,s)
    assert p['candidates'][0]['status']=='not_integrated'
    assert p['candidates'][0]['parameters']=={}
    assert p['candidates'][0]['capacity'] is None


def test_other_protection_tasks_do_not_receive_ber_evaluation(client):
    s=spec(register(client));s['protection']['task']='presence'
    p=save(client,s)
    assert not any(c['status']=='pending_trial' for c in p['candidates'])
    assert p['metrics'] is None


def test_task_target_and_feature_leakage_checked(client):
    s=spec(register(client));s['utility'].update(downstream_task='classification',target_column='target',feature_columns=['a','target'],task_reference='fixed-model-v1',task_loss_max=1)
    p=save(client,s)
    assert any(c['code']=='target_leakage' for c in p['global_checks'])
    assert all(c['status']=='blocked' for c in p['candidates'])


def test_task_missing_reference_recorded_without_execution(client):
    s=spec(register(client));s['utility'].update(downstream_task='regression',target_column='target',feature_columns=['a'])
    p=save(client,s)
    assert any(c['code']=='task_reference' for c in p['global_checks'])
    assert not any(c['status']=='pending_trial' for c in p['candidates'])


def test_saved_versions_are_immutable_and_survive_restart(client,tmp_path):
    s=spec(register(client));p1=save(client,s)
    s['parent_plan_id']=p1['id'];s['fields'][2]['max_abs_change']=1;p2=save(client,s)
    assert (p1['revision'],p2['revision'])==(1,2)
    assert p1['record_sha256']!=p2['record_sha256']
    assert client.get(PREFIX+'/plans/'+p1['id']).json()==p1
    with TestClient(create_app(client.app.state.store.root,frontend=tmp_path/'none')) as restarted:
        assert restarted.get(PREFIX+'/plans/'+p2['id']).json()==p2
        assert restarted.get(PREFIX+'/plans/'+p2['id']+'/export').json()==p2


def test_cross_dataset_parent_rejected(client):
    p=save(client,spec(register(client)))
    s=spec(register(client,RAW.replace(b'1.25',b'1.26')));s['parent_plan_id']=p['id']
    assert client.post(PREFIX+'/plans',json=s,headers=HEADERS).status_code==422


@pytest.mark.parametrize('mutation', ['unknown_field','missing_field','duplicate_field','unknown_method','repeat_parameter','repeat_attack','repeat_seed','crc','boolean_parameter','negative_ber'])
def test_forged_specs_rejected(client,mutation):
    s=spec(register(client))
    if mutation=='unknown_field':s['fields'][0]['name']='not-a-column'
    if mutation=='missing_field':s['fields'].pop()
    if mutation=='duplicate_field':s['fields'].append(copy.deepcopy(s['fields'][0]))
    if mutation=='unknown_method':s['methods'][0]['method']='unregistered'
    if mutation=='repeat_parameter':s['methods'][0]['parameters']=[1,1]
    if mutation=='repeat_attack':s['protection']['attacks']*=2
    if mutation=='repeat_seed':s['repeats']=3
    if mutation=='crc':s['crc']=True
    if mutation=='boolean_parameter':s['methods'][0]['parameters']=[True]
    if mutation=='negative_ber':s['protection']['attacks'][0]['ber_max']=-.1
    assert client.post(PREFIX+'/plans',json=s,headers=HEADERS).status_code==422


@pytest.mark.parametrize('raw',[b'',b'a,a\n1,2\n',b'a,b\n1\n',b'a\n"unterminated',b'a,b\n\xff,2',b'a\n1\x00'])
def test_invalid_csv_never_registered(client,raw):
    r=client.post(PREFIX+'/datasets?filename=bad.csv',content=raw,headers={**HEADERS,'Content-Type':'text/csv'})
    assert r.status_code in (413,422)
    assert client.get(PREFIX+'/datasets').json()['datasets']==[]


def test_local_origin_and_client_header_required(client):
    assert client.post(PREFIX+'/datasets?filename=a.csv',content=RAW).status_code==403
    assert client.post(PREFIX+'/datasets?filename=a.csv',content=RAW,headers={**HEADERS,'Origin':'https://unrelated.example','Content-Type':'text/csv'}).status_code==403


def test_execution_capability_does_not_import_legacy_codecs(client):
    import sys
    assert client.post(PREFIX+'/run',json={},headers=HEADERS).status_code==404
    assert client.get(PREFIX+'/health').json()['execution_enabled'] is True
    assert 'watermark.system.web.qim_text' not in sys.modules
    assert 'watermark.system.web.lsb_text' not in sys.modules


def test_stored_record_tampering_detected(client):
    p=save(client,spec(register(client)))
    with client.app.state.store.connect() as db:
        p['spec']['name']='changed'
        db.execute('UPDATE plans SET payload=? WHERE id=?',(json.dumps(p),p['id']))
    assert client.get(PREFIX+'/plans/'+p['id']).status_code==409
