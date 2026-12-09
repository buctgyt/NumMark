"""Software fixtures only: no benchmark data, attack experiments or repeated estimates."""
import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from watermark.system.console_api.app import create_app, PREFIX
from watermark.system.console_api import codec, execution
from watermark.system.console_api.measurement import score_bits, measure
from watermark.system.console_api.schemas import ExecutionSpec
from watermark.system.console_api.storage import InputError

HEADERS={'X-DataMark-Client':'console-v1'}
RAW=b'\xef\xbb\xbfid,value,label,note\r\n1,-3,0,"x,y"\r\n2,-2,1," hello "\r\n\r\n3,0,0,z\r\n4,4,1,end\r\n'


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path/'store',frontend=tmp_path/'none')) as c:
        yield c


def plan(client, raw=RAW, method='QIM', strength=1, integer=True, budget=2):
    d=client.post(PREFIX+'/datasets?filename=软件测试.csv',content=raw,
        headers={**HEADERS,'Content-Type':'text/csv'}).json()['dataset']
    spec=dict(dataset_id=d['id'],name='软件执行验证（非研究数据）',fields=[
        dict(name=f['name'],permission='allow' if f['name']=='value' else 'protect',
             role='id' if f['name']=='id' else 'target' if f['name']=='label' else 'attribute',
             preserve_integer=integer if f['name']=='value' else False,max_abs_change=budget if f['name']=='value' else None)
        for f in d['fields']],methods=[dict(method=method,parameters=[strength])],
        protection=dict(task='message',message_bits=4,clean_ber_max=0,attacks=[dict(attack='delete',intensity_percent=50,ber_max=.01)]),
        utility=dict(nrmse_max=.001,downstream_task='classification',target_column='label',
                     feature_columns=['value'],task_reference='software-fixture-only',task_loss_max=.5))
    response=client.post(PREFIX+'/plans',json=spec,headers=HEADERS)
    assert response.status_code==201,response.text
    return response.json()


def request(p, **kwargs):
    return dict(plan_id=p['id'],candidate_id=p['candidates'][0]['id'],message='1010',key='software-key-v3',**kwargs)


def run(client,p,payload=None):
    response=client.post(PREFIX+'/executions',json=payload or request(p),headers=HEADERS)
    assert response.status_code==202,response.text
    initial=response.json()
    final=client.get(PREFIX+'/executions/'+initial['record']['id'])
    assert final.status_code==200,final.text
    return final.json(),initial['reused']


@pytest.mark.parametrize('method,strength',[('QIM',1),('QIM',2),('LSB',1)])
def test_saved_artifact_recovery_and_independent_measurements(client,method,strength):
    p=plan(client,method=method,strength=strength);original=copy.deepcopy(p)
    r,reused=run(client,p)
    assert not reused and r['status']=='completed' and r['basic_checks_passed']
    assert r['metrics']['recovery']==dict(ber=0,error_bits=0,erasure_bits=0,message_bits=4,
        definition='mismatches including erasures / original information bits',clean=True)
    assert r['overall_requirements']=='not_evaluated'
    assert r['attack_evaluation']['status']==r['downstream_evaluation']['status']=='not_evaluated'
    assert r['nrmse_evaluation']['status']=='not_evaluated'
    artifact=client.get(PREFIX+f"/executions/{r['id']}/artifacts/watermarked.csv")
    assert artifact.status_code==200
    assert artifact.content.startswith(b'\xef\xbb\xbf')
    h,b,bi=codec.parse_csv(RAW);h2,a,ai=codec.parse_csv(artifact.content)
    assert h==h2 and len(b)==len(a)  # Preserve empty physical lines too.
    changes=[]
    for x,y in zip(bi,ai):
        assert b[x][0]==a[y][0] and b[x][2:]==a[y][2:]
        changes.append(abs(Decimal(a[y][1])-Decimal(b[x][1])))
        assert Decimal(a[y][1])==Decimal(a[y][1]).to_integral_value()
    c=next(c for c in r['metrics']['distortion']['per_column'] if c['field']=='value')
    assert c['max_abs_change']==float(max(changes))<=strength
    assert c['mse']==float(sum(x*x for x in changes)/4)
    assert c['changed_ratio']==sum(x!=0 for x in changes)/4
    assert all(c['textual_cells_changed']==0 for c in r['metrics']['distortion']['per_column'] if c['field']!='value')
    assert hashlib.sha256(artifact.content).hexdigest()==r['artifacts'][0]['sha256']
    extracted=client.get(PREFIX+f"/executions/{r['id']}/artifacts/extracted_bits.json").json()
    assert extracted['bits']==[1,0,1,0]
    assert client.get(PREFIX+f"/plans/{p['id']}").json()==original
    public=json.dumps(r)
    assert 'software-key-v3' not in public and '"message":' not in public
    assert client.get(PREFIX+f"/executions/{r['id']}/export").json()==r
    assert r['timings_seconds']['total']>0


def test_decimal_qim_no_rounding_of_other_fields(client):
    raw=b'id,value,label,note\n1,1.234567890123456789,0,hello\n2,-0.031,1,world\n3,0.00000000001,0,x\n4,0.1,1,z\n'
    p=plan(client,raw,strength=.01,integer=False,budget=.01);r,_=run(client,p)
    assert r['status']=='completed' and r['metrics']['recovery']['ber']==0
    values=r['metrics']['distortion']['per_column'][1]
    assert values['max_abs_change']<=.01 and values['mse']>0


def test_message_erasures_are_errors_and_never_shrink_denominator():
    score=score_bits('1010',[1,None,0,0])
    assert score['ber']==.5 and score['message_bits']==4 and score['error_bits']==2 and score['erasure_bits']==1


def test_decoder_has_no_truth_dependency_and_lsb_negative_parity():
    context=dict(protocol=codec.PROTOCOL,method='LSB',field='value',strength='1',headers=['value'],row_count=4,message_length=4)
    raw=b'value\n-3\n-2\n5\n6\n'
    order=codec.carrier_order(4,4,'decoder-test-key')
    assert codec.extract(raw,context,'decoder-test-key')==[[1,0,1,0][i] for i in order]
    context['method']='QIM'
    result=codec.extract(b'value\n0.5\n1.5\n2\n3\n',context,'decoder-test-key')
    assert result==[[None,None,0,1][i] for i in order]
    with pytest.raises(InputError):codec.extract(b'value\n1\n',context,'decoder-test-key')


def test_post_execution_constraints_detect_unauthorized_changes_and_budget():
    rules=[dict(name='id',permission='protect',max_abs_change=None,preserve_integer=True,role='id'),
        dict(name='value',permission='allow',max_abs_change=1,preserve_integer=True,role='attribute')]
    m=measure(b'id,value\n1,2\n',b'id,value\n9,4.5\n',rules,'value')
    assert not m['constraints_passed'] and not m['unchanged_other_fields']
    assert {x['code'] for x in m['violations']}=={'field_preservation','actual_budget','integer_preservation'}


def test_repeated_post_and_new_requirement_version_reuse_once(client,monkeypatch):
    original=codec.encode;calls=[]
    def count(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(codec,'encode',count)
    p=plan(client);r,_=run(client,p);again,reused=run(client,p)
    assert reused and again==r and len(calls)==1
    spec=p['spec'];spec['parent_plan_id']=p['id'];spec['utility']['nrmse_max']=.1
    spec['methods'][0]['parameters']=[1,2]
    newer=client.post(PREFIX+'/plans',json=spec,headers=HEADERS).json()
    third,reused=run(client,newer)
    assert reused and third['id']==r['id'] and len(calls)==1
    links=client.get(PREFIX+f"/plans/{newer['id']}/executions").json()['executions']
    assert links[0]['record']['id']==r['id']
    # Changing budgets changes the assessment, not the embedding condition.
    spec['fields'][1]['max_abs_change']=1
    strict=client.post(PREFIX+'/plans',json=spec,headers=HEADERS).json()
    fourth,reused=run(client,strict)
    assert reused and fourth['id']==r['id'] and len(calls)==1
    assessed=client.get(PREFIX+f"/plans/{strict['id']}/executions/{r['id']}/assessment").json()
    assert assessed['basic_checks_passed']
    assert assessed['distortion']['per_column'][1]['budget']==1
    assert r['metrics']['distortion']['per_column'][1]['budget']==2


def test_reservation_is_atomic_under_duplicate_requests(client):
    p=plan(client);s=ExecutionSpec.model_validate(request(p));store=client.app.state.store
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda _:execution.prepare_execution(store,s),range(4)))
    assert len({r[0]['id'] for r in results})==1
    assert sum(not r[1] for r in results)==1
    execution.execute(store,results[0][0]['id'])


def test_database_reload_really_precedes_extraction(client,monkeypatch):
    store=client.app.state.store;read=store.artifact;seen=[]
    def artifact(identity,name):
        seen.append(name)
        if name=='watermarked.csv':raise InputError('软件测试：模拟保存回读失败')
        return read(identity,name)
    monkeypatch.setattr(store,'artifact',artifact)
    p=plan(client);r,_=run(client,p)
    assert seen==['watermarked.csv'] and r['status']=='failed' and r['phase']=='saving'
    assert r['metrics'] is None and r['error']=='软件测试：模拟保存回读失败'
    assert r['artifacts'][0]['name']=='watermarked.csv'
    r2,reused=run(client,p)
    assert reused and r2==r and len(seen)==1


def test_interrupted_job_is_not_reexecuted_on_restart(client,tmp_path):
    p=plan(client);store=client.app.state.store
    r,_=execution.prepare_execution(store,ExecutionSpec.model_validate(request(p)))
    with TestClient(create_app(store.root,frontend=tmp_path/'none')) as c:
        interrupted=c.get(PREFIX+'/executions/'+r['id']).json()
        assert interrupted['status']=='interrupted' and interrupted['metrics'] is None
        r2,reused=run(c,p)
        assert reused and r2==interrupted


@pytest.mark.parametrize('case',['blocked','unintegrated','unknown_candidate','wrong_length','key_short','extra_crc','extra_repeats','other_plan'])
def test_invalid_execution_requests_do_not_create_jobs(client,case):
    p=plan(client,strength=5 if case=='blocked' else 1,method='HGW' if case=='unintegrated' else 'QIM')
    data=request(p)
    if case=='unknown_candidate':data['candidate_id']='c_'+'0'*16
    if case=='wrong_length':data['message']='01'
    if case=='key_short':data['key']='short'
    if case=='extra_crc':data['crc']=True
    if case=='extra_repeats':data['repeats']=3
    if case=='other_plan':data['plan_id']='p_'+'0'*32
    response=client.post(PREFIX+'/executions',json=data,headers=HEADERS)
    assert response.status_code in (422,404),response.text
    with client.app.state.store.connect() as db:assert db.execute('SELECT count(*) FROM executions').fetchone()[0]==0


def test_low_parameter_executor_failure_retains_null_metrics(client):
    p=plan(client,strength=1e-13,integer=False)
    r,_=run(client,p)
    assert r['status']=='failed' and '1e-12' in r['error'] and r['metrics'] is None


def test_file_and_record_integrity_and_download_boundaries(client):
    p=plan(client);r,_=run(client,p);store=client.app.state.store
    assert client.get(PREFIX+f"/executions/{r['id']}/artifacts/private.json").status_code==404
    assert client.post(PREFIX+'/executions',json=request(p)).status_code==403
    with store.connect() as db:
        db.execute('UPDATE execution_artifacts SET data=? WHERE execution_id=? AND name=?',(b'bad',r['id'],'watermarked.csv'))
    assert client.get(PREFIX+f"/executions/{r['id']}/artifacts/watermarked.csv").status_code==409
    with store.connect() as db:
        changed=dict(r);changed['basic_checks_passed']=False
        db.execute('UPDATE executions SET payload=? WHERE id=?',(json.dumps(changed),r['id']))
    assert client.get(PREFIX+f"/executions/{r['id']}").status_code==409


def test_integer_qim_boundary_stays_extractable(client):
    raw=b'id,value,label,note\n1,1000000000000,0,x\n2,-1000000000000,1,x\n3,1,0,x\n4,2,1,x\n'
    p=plan(client,raw,strength=1000000,budget=1000000)
    r,_=run(client,p)
    assert r['status']=='completed' and r['basic_checks_passed']


def test_private_inputs_must_match_registered_fingerprints(client):
    p=plan(client);store=client.app.state.store
    r,_=execution.prepare_execution(store,ExecutionSpec.model_validate(request(p)))
    with store.connect() as db:
        db.execute('UPDATE executions SET private_json=? WHERE id=?',
            (json.dumps(dict(message='0000',key='software-key-v3')),r['id']))
    execution.execute(store,r['id'])
    saved=store.execution(r['id'])
    assert saved['status']=='failed' and saved['metrics'] is None
    assert '指纹不一致' in saved['error']
