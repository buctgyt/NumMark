"""Synthetic software checks. No research dataset experiments or seed repeats."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
import pytest
from test_console_execution_api import client, plan, run, HEADERS
from watermark.system.console_api.app import PREFIX, create_app
from watermark.system.console_api import attacks, codec, robustness
from watermark.system.console_api.robustness_storage import RobustnessStore
from watermark.system.console_api.robustness_schemas import RobustnessPlanSpec
from watermark.system.console_api.storage import InputError, sha
from fastapi.testclient import TestClient

RAW=('id,value,label,note\n'+''.join(f'{i},{i-10},{i%2},kept-{i}\n' for i in range(20))).encode()
DONOR=('id,value,label,note\n'+''.join(f'{100+i},{100+2*i},{(i+1)%2},donor-{i}\n' for i in range(25))).encode()


def setup(client, method='QIM', strength=1):
    p=plan(client,RAW,method=method,strength=strength);r,_=run(client,p)
    d=client.post(PREFIX+'/datasets?filename=独立供体_软件测试.csv',content=DONOR,headers={**HEADERS,'Content-Type':'text/csv'}).json()['dataset']
    return p,r,d


def attack_plan(client,p,requirements=None,donor=None):
    q=requirements or [dict(attack='zero',intensity_percent=50,ber_max=0)]
    resp=client.post(PREFIX+'/robustness-plans',json=dict(plan_id=p['id'],requirements=q,donor_dataset_id=donor),headers=HEADERS)
    assert resp.status_code==201,resp.text
    return resp.json()['plan']


def submit(client,a,r):
    reply=client.post(PREFIX+f"/robustness-plans/{a['id']}/run",json=dict(execution_ids=[r['id']]),headers=HEADERS)
    assert reply.status_code==202,reply.text
    view=client.get(PREFIX+f"/robustness-plans/{a['id']}")
    assert view.status_code==200,view.text
    return reply.json(),view.json()


@pytest.mark.parametrize('method,strength',[('QIM',1),('QIM',2),('LSB',1)])
@pytest.mark.parametrize('attack',['zero','update','replace'])
def test_real_saved_attack_extraction_and_unchanged_product(client,monkeypatch,method,strength,attack):
    p,r,d=setup(client,method,strength)
    original=client.get(PREFIX+f"/executions/{r['id']}/artifacts/watermarked.csv").content
    snapshot=copy.deepcopy(r)
    monkeypatch.setattr(codec,'encode',lambda *a,**k:pytest.fail('must never embed during attacks'))
    a=attack_plan(client,p,[dict(attack=attack,intensity_percent=50,ber_max=0)],d['id'])
    reply,view=submit(client,a,r);assert len(reply['submitted'])==1
    cell=view['rows'][0]['conditions'][0];b=cell['record'];assert b['status']=='completed' and b['metrics']['clean'] is False
    assert b['selection_summary']==dict(original_rows=20,affected_rows=10,remaining_rows=20,actual_fraction=.5)
    def artifact(name):return client.get(PREFIX+f"/robustness-runs/{b['id']}/artifacts/{name}")
    selection=artifact('attack_selection.json').json();output=artifact('attacked.csv').content
    h,rows,ix=codec.parse_csv(output);_,wm,wi=codec.parse_csv(original);_,don,di=codec.parse_csv(DONOR)
    selected=set(selection[{'zero':'zeroed','update':'updated','replace':'replaced'}[attack]])
    for i in range(20):
        expected=wm[wi[i]].copy()
        if i in selected:
            if attack=='zero':expected[1]='0'
            elif attack=='update':expected[1]=don[di[selection['donors'][str(i)]]][1]
            else:expected=don[di[selection['donors'][str(i)]]]
        assert rows[ix[i]]==expected
    # Expected bits independently decoded from selected carrier row parity/lattice.
    from decimal import Decimal, ROUND_HALF_EVEN
    positions=codec.carrier_order(20,4,'software-key-v3')
    expected_bits=[int((Decimal(rows[ix[i]][1])/Decimal(str(strength))).to_integral_value(rounding=ROUND_HALF_EVEN))%2 for i in positions]
    assert artifact('extracted_bits.json').json()['bits']==expected_bits
    errors=sum(int(a)!=b for a,b in zip('1010',expected_bits))
    assert cell['ber']==errors/4 and b['metrics']['message_bits']==4
    assert b['metrics']['error_bits']==errors
    assert cell['status']==('met' if errors==0 else 'not_met')
    assert sha(output)==next(x['sha256'] for x in b['artifacts'] if x['name']=='attacked.csv')
    assert client.get(PREFIX+f"/executions/{r['id']}").json()==snapshot
    assert client.get(PREFIX+f"/executions/{r['id']}/artifacts/watermarked.csv").content==original
    assert 'software-key-v3' not in json.dumps(view)
    assert view['overall_requirements']=='not_evaluated'


def test_threshold_change_reuses_attack_without_rerun(client,monkeypatch):
    p,r,d=setup(client)
    a=attack_plan(client,p);first,v=submit(client,a,r);b=first['submitted'][0]['record']['id']
    monkeypatch.setattr(attacks,'transform',lambda *a,**kw:pytest.fail('threshold change must not attack again'))
    again,v=submit(client,a,r);assert again['submitted'][0]['reused']
    newer=attack_plan(client,p,[dict(attack='zero',intensity_percent=50,ber_max=1)],d['id'])
    # Donor irrelevant for zero attack; changing donor cannot cause another zero attack.
    changed,v=submit(client,newer,r)
    assert changed['submitted'][0]['reused'] and changed['submitted'][0]['record']['id']==b
    assert v['rows'][0]['status']=='met'
    assert len(client.get(PREFIX+f"/plans/{p['id']}/robustness-plans").json()['plans'])==2


def test_missing_unsupported_and_measured_failure_are_distinct(client):
    p,r,d=setup(client)
    req=[dict(attack=k,intensity_percent=50,ber_max=0) for k in attacks.NAMES]
    a=attack_plan(client,p,req)
    before=client.get(PREFIX+f"/robustness-plans/{a['id']}").json()['rows'][0]
    by={c['attack']:c for c in before['conditions']}
    assert by['delete']['status']==by['multifaceted']['status']=='unsupported'
    assert by['update']['status']==by['replace']['status']==by['zero']['status']=='not_evaluated'
    reply,after=submit(client,a,r)
    assert len(reply['submitted'])==1 and len(reply['skipped'])==4
    cells={c['attack']:c for c in after['rows'][0]['conditions']}
    assert cells['zero']['record']['metrics'] is not None
    assert all(cells[k]['ber'] is None for k in ['delete','multifaceted','update','replace'])
    assert after['rows'][0]['status']!='met'


@pytest.mark.parametrize('problem',['same','overlap','headers','duplicates','no_id'])
def test_donor_validation(client,problem):
    p,r,d=setup(client)
    raw=DONOR
    if problem=='same':donor=p['dataset']['id']
    else:
        if problem=='overlap':raw=DONOR.replace(b'100,',b'0,',1)
        if problem=='headers':raw=DONOR.replace(b'note\n',b'comment\n',1)
        if problem=='duplicates':raw=DONOR.replace(b'101,',b'100,',1)
        if problem=='no_id':
            s=copy.deepcopy(p['spec']);s['fields'][0]['role']='attribute'
            p=client.post(PREFIX+'/plans',json=s,headers=HEADERS).json()
        donor=client.post(PREFIX+'/datasets?filename=invalid-donor.csv',content=raw,headers={**HEADERS,'Content-Type':'text/csv'}).json()['dataset']['id']
    response=client.post(PREFIX+'/robustness-plans',json=dict(plan_id=p['id'],requirements=[dict(attack='update',intensity_percent=50,ber_max=.1)],donor_dataset_id=donor),headers=HEADERS)
    assert response.status_code==422,response.text


def test_public_sampler_nested_shared_and_disjoint_mixed_sets():
    low=attacks.mapping(101,'data','zero',10)
    high=attacks.mapping(101,'data','update',90,200,'donor')
    assert set(low['zeroed'])<=set(high['updated']) and len(low['zeroed'])==10
    for level in attacks.LEVELS:
        m=attacks.mapping(101,'data','multifaceted',level,200,'donor')
        sets=[set(m[k]) for k in ('deleted','updated','replaced')]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        assert m['affected_rows']==sum(101*v//100 for v in attacks.MIX[level])
    x=attacks.mapping(20,'data','update',50,25,'donor')
    y=attacks.mapping(20,'data','replace',50,25,'donor')
    assert x['updated']==y['replaced'] and x['donors']==y['donors']


def test_fractional_donor_lsb_erasure_counts_as_error(client):
    p,r,d=setup(client,'LSB')
    donor=client.post(PREFIX+'/datasets?filename=fractional.csv',content=DONOR.replace(b',100,',b',100.5,').replace(b',102,',b',102.5,'),headers={**HEADERS,'Content-Type':'text/csv'}).json()['dataset']
    # Every donor value is fractional, so any attacked carrier becomes a located erasure.
    lines=DONOR.decode().splitlines();rows=[l.split(',') for l in lines[1:]]
    for row in rows:row[1]+='.5'
    raw=(lines[0]+'\n'+'\n'.join(','.join(row) for row in rows)+'\n').encode()
    donor=client.post(PREFIX+'/datasets?filename=all-fractional.csv',content=raw,headers={**HEADERS,'Content-Type':'text/csv'}).json()['dataset']
    a=attack_plan(client,p,[dict(attack='update',intensity_percent=90,ber_max=0)],donor['id']);_,v=submit(client,a,r)
    metric=v['rows'][0]['conditions'][0]['record']['metrics']
    assert metric['erasure_bits']>0 and metric['erasure_bits']==metric['error_bits']
    assert metric['message_bits']==4 and metric['ber']==metric['error_bits']/4


def test_failure_retains_artifact_and_does_not_fake_ber_or_retry(client,monkeypatch):
    p,r,_=setup(client);a=attack_plan(client,p)
    def fail(*args):raise InputError('软件测试注入提取失败')
    monkeypatch.setattr(codec,'extract',fail)
    first,v=submit(client,a,r);cell=v['rows'][0]['conditions'][0]
    assert cell['status']=='failed' and cell['ber'] is None and cell['record']['metrics'] is None
    assert any(x['name']=='attacked.csv' for x in cell['record']['artifacts'])
    again,_=submit(client,a,r);assert again['submitted'][0]['reused']


def test_immutable_condition_concurrent_reservation_and_restart(client):
    p,r,_=setup(client);a=attack_plan(client,p)
    rs=RobustnessStore(client.app.state.store);c=robustness.condition(a,r,a['requirements'][0])
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(lambda _:rs.reserve(c),range(4)))
    assert sum(not reused for _,reused in results)==1
    identity=results[0][0]['id'];rs.recover_interrupted()
    assert rs.run(identity)['status']=='interrupted'
    reused,v=submit(client,a,r);assert reused['submitted'][0]['reused'] and v['rows'][0]['status']=='interrupted'
    with pytest.raises(InputError):rs.update(identity,status='completed')


def test_invalid_spec_and_cross_plan_are_rejected(client):
    p,r,_=setup(client);a=attack_plan(client,p)
    invalids=[dict(execution_ids=[r['id']],seed=5),dict(execution_ids=[r['id'],r['id']]),dict(execution_ids=[])]
    for payload in invalids:assert client.post(PREFIX+f"/robustness-plans/{a['id']}/run",json=payload,headers=HEADERS).status_code==422
    p2=plan(client,RAW,method='LSB');r2,_=run(client,p2)
    assert client.post(PREFIX+f"/robustness-plans/{a['id']}/run",json=dict(execution_ids=[r2['id']]),headers=HEADERS).status_code==422
    req=[dict(attack='zero',intensity_percent=50,ber_max=0)]*2
    assert client.post(PREFIX+'/robustness-plans',json=dict(plan_id=p['id'],requirements=req),headers=HEADERS).status_code==422
    assert client.post(PREFIX+'/robustness-plans',json=dict(plan_id=p['id'],requirements=req[:1])).status_code==403


def test_hash_verification_and_whitelist(client):
    p,r,_=setup(client);a=attack_plan(client,p);_,v=submit(client,a,r)
    b=v['rows'][0]['conditions'][0]['record']['id'];store=client.app.state.store
    assert client.get(PREFIX+f'/robustness-runs/{b}/artifacts/private_json').status_code==404
    with store.connect() as db:db.execute("UPDATE robustness_artifacts SET data=? WHERE run_id=? AND name='attacked.csv'",(b'tamper',b))
    assert client.get(PREFIX+f'/robustness-runs/{b}/artifacts/attacked.csv').status_code==409
    with store.connect() as db:db.execute("UPDATE robustness_runs SET payload='{}' WHERE id=?",(b,))
    assert client.get(PREFIX+f'/robustness-runs/{b}').status_code==409


def test_new_threshold_without_submitting_reuses_available_measurement(client):
    p,r,_=setup(client);a=attack_plan(client,p);_,v=submit(client,a,r)
    newer=attack_plan(client,p,[dict(attack='zero',intensity_percent=50,ber_max=1)])
    view=client.get(PREFIX+f"/robustness-plans/{newer['id']}").json()
    assert view['rows'][0]['status']=='met'
    assert view['rows'][0]['conditions'][0]['record']['id']==v['rows'][0]['conditions'][0]['record']['id']
    assert client.get(PREFIX+f"/robustness-plans/{newer['id']}/export").json()==view


def test_different_parameters_share_positions_and_donor_indices(client):
    p,r,d=setup(client);a=attack_plan(client,p,[dict(attack='update',intensity_percent=50,ber_max=1)],d['id']);_,v=submit(client,a,r)
    p2,r2,d2=setup(client,'QIM',2);a2=attack_plan(client,p2,[dict(attack='update',intensity_percent=50,ber_max=1)],d2['id']);_,v2=submit(client,a2,r2)
    def sel(v):
        b=v['rows'][0]['conditions'][0]['record']['id']
        return client.get(PREFIX+f'/robustness-runs/{b}/artifacts/attack_selection.json').json()
    assert sel(v)==sel(v2)
