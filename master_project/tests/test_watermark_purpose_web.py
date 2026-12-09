"""Holdout independence, frozen selection, artifact replay and admission contracts."""
import copy
import csv
import io
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.system.web import purpose,selection,purpose_worker
from watermark.system.web.purpose_service import PurposeService
from watermark.system.web.research_service import Service
from watermark.system.web.service import InputError,read_json,write_json


def fixture_csv(regression=False):
    f=io.StringIO();w=csv.writer(f);w.writerow(['entity','x','z','y'])
    for i in range(3000):
        x=(i*13)%1200;z=i/3000
        w.writerow([i,x,z,.04*x+z if regression else int(x>550)])
    return f.getvalue().encode()


def request(info,regression=False):
    return {'configuration':{'dataset_id':info['id'],'column':'x','message':'验收','repetition':3,
      'task':{'id':'numeric_ridge_regression' if regression else 'numeric_ridge_holdout','label':'y','features':['x','z'],'seed':42,'test_fraction':.2},
      'label_column':'y','id_column':'entity','protected_columns':['entity','y'],'preserve_integer':True,'bounds':[None,None]},
      'parameters':[{'method':'QIM','strength':4},{'method':'LSB','strength':1}],
      'research':{'repeats':2,'seed':41,'noise':[2],'rounding':[4]},
      'purpose':{'title':'合成验证','rationale':'测试协议，不是研究结果','task_metric':'rmse' if regression else 'macro_f1','task_limit':.1 if regression else 1,'ber_limit':.1,'distortion_limit':4,'summary_mode':'mean'}}


@pytest.fixture
def service(tmp_path):
    old=Service(tmp_path/'storage');new=PurposeService(old)
    yield old,new
    new.close();old.close()


def setup(s,p,regression=False):
    info=s.upload(fixture_csv(regression),'synthetic.csv');s.imports[info['id']].result()
    body=request(info,regression);preview=p.preview(body)
    return body,preview


@pytest.mark.parametrize('regression',[False,True])
def test_real_saved_artifacts_independent_partitions_fixed_model_and_pairing(service,regression):
    s,p=service;body,preview=setup(s,p,regression)
    job=p.submit({'request':body,'preview_sha256':preview['preview_sha256']});p.futures[job['id']].result()
    assert p.state(job['id'])['status']=='completed',p.state(job['id'])
    directory=p.directory(job['id']);r=p.report(job['id']);v=purpose_worker.verify(directory,deep=True)
    assert v['recomputed_evaluations']==24 and v['partition_overlap']==0
    assert r['model']['fit_count']==1
    lock=read_json(directory/'selection_lock.json');assert r['plan']['created_at']<=lock['created_at']<=r['confirmation_started_at']
    all_trials=[t for phase in r['trials'].values() for t in phase]
    assert len({t['key_id'] for t in all_trials})==8
    assert all(t['conditions'][0]['detection']['payload_ber']==0 for t in all_trials)
    assert any(c['detection']['payload_ber']>0 for t in all_trials for c in t['conditions'][1:])
    assert all(t['conditions'][0]['detection']['extracted_text']=='验收' for t in all_trials)
    for phase,trials in r['trials'].items():
        for repeat in (1,2):
            controls={c['control_column_sha256'] for t in trials if t['repeat']==repeat for c in t['conditions'] if c['condition_id']=='noise-1'}
            assert len(controls)==1
    assert purpose.phase_seed(41,'selection',1)!=purpose.phase_seed(41,'confirmation',1)
    # Changing only the held-out outcomes cannot change the saved selection list.
    changed=copy.deepcopy(r['trials']['confirmation'])
    for t in changed:
        for c in t['conditions']:c['detection']['payload_ber']=1
    new_confirmation=purpose.decide(r['plan'],'confirmation',changed)
    comparison=purpose.compare(r['decisions']['selection'],new_confirmation)
    assert [c['selected_ids'] for c in comparison]==[c['selected_ids'] for c in r['comparison']]
    # Tampering is detected before replay; credentials are never public downloads.
    data=directory/'selection/p1/r1/watermarked.csv';data.write_bytes(data.read_bytes()+b'\n')
    with pytest.raises(InputError,match='哈希'):purpose_worker.verify(directory)
    with pytest.raises(InputError):p.export(job['id'],'credentials/selection-p1-r1.bin')


def test_identical_features_and_repeated_ids_are_transitively_grouped():
    data=np.column_stack([np.repeat(np.arange(50),2),np.repeat(np.arange(50)*2,2)])
    y=np.arange(100)%2;ids=[str(i) for i in range(100)];ids[1]=ids[2]='entity-link'
    split,meta,groups=purpose.split_rows(data,[0,1],y,['a','b'],42,ids)
    assert groups[0]==groups[1]==groups[2]==groups[3]
    sets=[set(groups[ix]) for ix in split.values()]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert meta['mixed_label_groups']==49
    assert sum(map(len,split.values()))==100


def test_preview_invalidated_by_configuration_or_data_drift(service):
    s,p=service;body,preview=setup(s,p)
    edited=copy.deepcopy(body);edited['purpose']['ber_limit']=.9
    with pytest.raises(InputError,match='预检'):p.submit({'request':edited,'preview_sha256':preview['preview_sha256']})
    assert p.history()==[]
    source=s._dataset_dir(body['configuration']['dataset_id'])/'input.csv';source.write_bytes(source.read_bytes()+b'\n')
    with pytest.raises(InputError):p.submit({'request':body,'preview_sha256':preview['preview_sha256']})


@pytest.mark.parametrize('change',[
 lambda b:b['configuration'].update(id_column='missing'),
 lambda b:b['configuration'].update(column='y'),
 lambda b:b['configuration'].update(message='长'*100),
 lambda b:b['configuration']['task'].update(features=['z']),
 lambda b:b['purpose'].update(ber_limit=True),
 lambda b:b['purpose'].update(task_limit=float('inf')),
 lambda b:b['purpose'].update(summary_mode='best'),
 lambda b:b['parameters'].append(b['parameters'][0]),
 lambda b:b['research'].update(repeats=20),
])
def test_invalid_protocol_inputs_rejected(service,change):
    s,p=service;body,_=setup(s,p);change(body)
    with pytest.raises(InputError):p.preview(body)


def test_loss_direction_units_and_empty_selection():
    task={'delta':{'macro_f1':-.015,'rmse':.3,'r2':-.1}}
    assert purpose.primary_loss(task,{'id':'macro_f1','higher_is_better':True,'unit':'fraction'})==1.5
    assert purpose.primary_loss(task,{'id':'rmse','higher_is_better':False,'unit':'target_units'})==.3
    assert purpose.primary_loss(task,{'id':'r2','higher_is_better':True,'unit':'dimensionless'})==.1
    decisions={k:{'results':[]} for k in purpose.STRATEGIES}
    assert all(r['confirmed_fraction'] is None for r in purpose.compare(decisions,decisions))


def test_missing_failed_repeats_are_not_success(service):
    s,p=service;body,preview=setup(s,p);plan={**preview['plan'],'id':'a'*32}
    bad=[{'parameter_index':i,'status':'failed','repeat':j,'conditions':[],'error':'fixture'} for i in (1,2) for j in (1,2)]
    decisions=purpose.decide(plan,'selection',bad)
    assert all(d['counts']['insufficient']==2 for d in decisions.values())


def test_unfinished_job_is_retained_as_interrupted(service):
    s,p=service;identity='f'*32;directory=p.directory(identity);directory.mkdir()
    write_json(directory/'state.json',{'id':identity,'created_at':'2026-01-01','status':'queued'})
    p.close();fresh=PurposeService(s)
    try:assert fresh.state(identity)['status']=='interrupted'
    finally:fresh.close()


def test_domain_bounds_keep_both_saved_branches_nonnegative(service):
    s,p=service;body,_=setup(s,p)
    body['configuration']['bounds']=[0,None]
    body['parameters']=[{'method':'QIM','strength':16},{'method':'LSB','strength':1}]
    body['research']['repeats']=1
    preview=p.preview(body);job=p.submit({'request':body,'preview_sha256':preview['preview_sha256']});p.futures[job['id']].result()
    assert p.state(job['id'])['status']=='completed'
    directory=p.directory(job['id'])
    assert purpose_worker.verify(directory,deep=True)['recomputed_evaluations']==12
    for path in directory.glob('*/p*/r*/*/columns.npz'):
        with np.load(path) as z:
            assert np.min(z['original'])>=0 and np.min(z['watermarked'])>=0
    for path in directory.glob('*/p*/r*/watermarked.csv'):
        with path.open() as f:assert all(float(row['x'])>=0 for row in csv.DictReader(f))
