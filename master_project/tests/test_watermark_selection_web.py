"""Decision semantics, evidence boundaries, replay and real research cases."""
import copy
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web import selection as s
from watermark.system.web.selection_service import SelectionService, csv_bytes
from watermark.system.web.service import InputError


def evidence():
    c=dict(id='A',dataset='D',dataset_name='Fixture',method='Method',group='g',
        known_fields=['x','y'],modified_fields=['x'],fields_complete=True,original_required=False,message_bits=64,
        metrics={'loss':s.metric('loss','pp',[0,0,3]),'ber':s.metric('BER','0–1',[0,0,0])})
    b=copy.deepcopy(c);b['id']='B';b['metrics']['loss']=s.metric('loss','pp',[0,0])
    d=copy.deepcopy(c);d['id']='C';d['metrics']['loss']=s.metric('loss','pp',[0,0,0])
    return dict(source={'kind':'fixture'},candidates=[c,b,d])


def req(**kwargs):
    return dict(dataset='D',constraints=[dict(metric='loss',limit=1)],**kwargs)


def test_mean_observed_max_and_missing_not_zero():
    e=evidence()
    assert s.evaluate(e,req())['counts']==dict(retained=2,excluded=0,insufficient=1)
    assert s.evaluate(e,req(summary_mode='observed_max'))['counts']==dict(retained=1,excluded=1,insufficient=1)
    assert s.evaluate(e,{'dataset':'D'})['counts']==dict(retained=3,excluded=0,insufficient=0)
    assert not s.evaluate(e,{'dataset':'D'})['constrained']


def test_known_failure_dominates_missing_but_preserves_both_reasons():
    result=s.evaluate(evidence(),req(protected_fields=['x']))
    assert result['counts']['excluded']==3
    assert [c['status'] for c in result['results'][1]['checks']]==['unknown','fail']


def test_protection_unknown_field_evidence_and_receiver_requirements():
    e=evidence(); e['candidates'][0]['fields_complete']=False
    e['candidates'][1]['original_required']=True;e['candidates'][2]['original_required']=None
    result=s.evaluate(e,{'dataset':'D','protected_fields':['y'],'original_available':False})
    assert [r['status'] for r in result['results']]==['insufficient','excluded','insufficient']
    assert s.evaluate(e,{'dataset':'D','minimum_message_bits':65})['counts']['excluded']==3


@pytest.mark.parametrize('change',[
 {'dataset':'none'},{'group':'bad'},{'summary_mode':'best'}, {'constraints':[{'metric':'oops','limit':0}]},
 {'constraints':[{'metric':'loss','limit':float('nan')}]}, {'constraints':[{'metric':'loss','limit':float('inf')}]}, {'constraints':[{'metric':'loss','limit':10**400}]},
 {'constraints':[{'metric':'loss','limit':True}]}, {'constraints':[{'metric':'loss','limit':-1}]},
 {'constraints':[{'metric':'ber','limit':1.1}]}, {'constraints':[{'metric':'loss','limit':0}]*2},
 {'protected_fields':['not_in_data']},{'original_available':'no'},{'minimum_message_bits':True},{'surprise':1}
])
def test_invalid_constraints_rejected(change):
    request=req();request.update(change)
    with pytest.raises(InputError):s.evaluate(evidence(),request)


@pytest.fixture(scope='module')
def real():
    return json.loads((ROOT/'reports/rp1_use_selection_v1/evidence.json').read_text())


def test_current_cases_and_no_change_case(real):
    study=json.loads((ROOT/'reports/rp1_use_selection_v1/cases.json').read_text())
    for case in study['cases']:
        assert s.evaluate(real,case['request'])['counts']==case['counts']
    forest=[c for c in study['cases'] if c['case']=='forest']
    assert [c['counts']['retained'] for c in forest]==[21,18,18,7,2]
    rna=[c for c in study['cases'] if c['case']=='rna']
    assert [c['counts']['retained'] for c in rna]==[7,5]
    bike=[c for c in study['cases'] if c['case']=='bike']
    assert bike[0]['counts']==bike[1]['counts']
    assert bike[2]['counts']==dict(retained=0,excluded=1,insufficient=1)


def test_real_scope_and_field_dependencies_are_not_mislabelled(real):
    cs={c['id']:c for c in real['candidates']}
    f=cs['D24/Farfoura-PEE']
    assert f['metrics']['full_label_change']['mean']<1<f['metrics']['modified_label_change']['mean']
    assert f['scope_counts']['full'][0]>f['scope_counts']['modified'][0]
    assert cs['D21/Sion']['metrics']['science_loss']['definition_id']=='E2-38'
    assert cs['D22/Sion']['metrics']['science_loss']['definition_id']=='E2-43'
    assert cs['D22/Sion']['metrics']['science_loss']['label']=='标准化响应 RMSE'
    p=[c for c in real['candidates'] if c['dataset']=='D10' and c['dependency']['unchanged_by_untouched_inputs']]
    assert p
    for c in p:
        assert 'PM2.5' not in c['watermark_modified_fields']
        assert c['metrics']['science_loss']['max']==0
    conversion=cs['D07/ST-Mark']
    assert 'velocity_y' in conversion['modified_fields'] and 'velocity_y' not in conversion['watermark_modified_fields']
    protected=s.evaluate(real,dict(dataset='D07',protected_fields=['velocity_y']))
    assert next(r for r in protected['results'] if r['candidate']['id']=='D07/ST-Mark')['status']=='excluded'
    record=json.loads((ROOT/conversion['evidence']['record']).read_text())
    assert conversion['metrics']['total_task_loss']['mean']==pytest.approx(sum(x['task']['total']['primary'] for x in record['checks'])/3)
    assert all(c['metrics']['attack:update:50:ber']['n']==0 for c in real['candidates'] if c['dataset']=='D03')


def test_snapshot_save_replay_history_csv_and_tamper(tmp_path):
    service=SelectionService(SimpleNamespace(root=tmp_path))
    payload={'source':{'kind':'benchmark'},'request':{'dataset':'D03','group':'a841210155bc6b3f','constraints':[{'metric':'task_loss','limit':1}]}}
    saved=service.save(payload);identity=saved['id']
    assert saved['decision']['counts']==dict(retained=1,excluded=1,insufficient=0)
    assert service.replay(identity)['status']=='verified'
    assert service.history()[0]['id']==identity
    replayed,_=service.preview({'source':{'kind':'selection','id':identity},'request':saved['decision']['request']})
    assert replayed['counts']==saved['decision']['counts']
    assert replayed['source']['original_source']==saved['decision']['source']
    assert len(list(csv.DictReader(io.StringIO(service.export(identity,'comparison.csv').read_text(encoding='utf-8-sig')))))==2
    with pytest.raises(InputError):service.export(identity,'../../keys')
    with pytest.raises(InputError):service.get('../foo')
    path=tmp_path/'selections'/identity/'evidence.json';path.write_text('{}')
    with pytest.raises(InputError,match='校验失败'):service.get(identity)


def test_csv_escapes_formula_strings():
    e=evidence();e['candidates'][0]['id']='=DANGEROUS()'
    content=csv_bytes(s.evaluate(e,req())).decode('utf-8-sig')
    assert "'=DANGEROUS()" in content


def batch_fixture(tmp_path):
    bid='39e838dab9984ca583bece305bddda2b'
    b=json.loads((ROOT/'results/system_web_v1/batches'/bid/'batch.json').read_text())
    path=tmp_path/'batches'/bid;path.mkdir(parents=True)
    (path/'batch.json').write_text(json.dumps(b))
    source=SimpleNamespace(root=tmp_path,dataset=lambda _: {'columns':['humidity_pct','cnt','temp']})
    return SelectionService(source),b,path/'batch.json'


def test_actual_research_batch_pairs_noise_ber_with_utility(tmp_path):
    service,b,path=batch_fixture(tmp_path)
    source={'kind':'batch','id':b['id']}
    c=service.inspect(source);assert len(c['datasets'])==1
    decision,_=service.preview({'source':source,'request':dict(dataset=b['configuration']['dataset_id'],constraints=[
        dict(metric='noise-1:ber',limit=.1),dict(metric='noise-1:delta:rmse',limit=1)])})
    assert decision['counts']==dict(retained=1,excluded=2,insufficient=0)
    winner=next(r['candidate'] for r in decision['results'] if r['status']=='retained')
    assert winner['parameters']['method']=='QIM' and winner['parameters']['strength']==4
    raw=next(a for a in b['aggregate'] if a['parameter_index']==2 and a['condition']['id']=='noise-1')
    assert winner['metrics']['noise-1:delta:r2']['mean']==-raw['statistics']['delta_r2']['mean']
    assert winner['metrics']['noise-1:delta:r2']['min']<=winner['metrics']['noise-1:delta:r2']['mean']<=winner['metrics']['noise-1:delta:r2']['max']
    assert winner['modified_fields']==['humidity_pct']
    # Failed repetition invalidates the aggregate for that parameter, even if a partial mean looks good.
    b['aggregate'][1]['completed']=2;b['aggregate'][1]['failed']=1
    path.write_text(json.dumps(b))
    e=service.evidence(source)
    assert e['candidates'][0]['metrics']['noise-1:ber']['n']==0


def test_classification_batch_direction_and_units(tmp_path):
    service,b,path=batch_fixture(tmp_path)
    b['metric_schema']=[dict(id='accuracy',name='Accuracy',unit='fraction',higher_is_better=True)]
    for a in b['aggregate']:
        a['statistics']['delta_accuracy']=dict(mean=-.02,min=-.04,max=0,n=3,expected=3)
    path.write_text(json.dumps(b))
    e=service.evidence({'kind':'batch','id':b['id']})
    m=e['candidates'][0]['metrics']['clean:delta:accuracy']
    assert (m['mean'],m['min'],m['max'],m['unit'])==(2,0,4,'百分点')
