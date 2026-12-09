import copy
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
from watermark.benchmark import common_panel as panel
from watermark.benchmark.common import dump
from common_panel_v1 import build_config

@pytest.fixture(scope='module')
def config():
    return build_config()

@pytest.mark.parametrize('change',['budget','payload','parameters'])
def test_main_panel_rejects_cross_condition_overrides(config,change):
    c=copy.deepcopy(config);point=c['datasets'][0]['methods'][5]
    if change=='budget':point['budget_ticks']=5
    elif change=='payload':c['messages_hex']['validation'][0]='5250'
    else:point['parameters']['budget_ticks']=5
    with pytest.raises(ValueError):panel.validate_config(c)

def test_common_masks_are_disjoint_and_original_task_test_is_protected(config):
    for entry in config['datasets']:
        data=panel.load_dataset(entry)
        audit=panel.data_audit(entry,data)
        assert not any(audit['phase_row_overlap'].values())
        masks=[panel.row_mask(data,p) for p in panel.PHASES]
        assert not np.any(np.sum(masks,axis=0)>1)
        if entry['id']=='D04':assert [int(m.sum()) for m in masks]==[4,4,24]

def test_projection_records_constraint_damage_instead_of_hiding_it():
    x=np.array([[0.,-10.],[2.,5.]])
    proposed=np.array([[-1.,-11.],[3.,6.]])
    e=dict(coverage_quantum=1.,budget_ticks=1,bounds_ticks=[[0,100],[-100,100]],
           columns=['paid','bill'],value_constraints={'paid':dict(min=0,integer=True),'bill':dict(integer=True)})
    y,info=panel.project(x,proposed,e)
    assert y[0,0]==0 and y[0,1]==-11
    assert info['proposal_input_validity']['violating_values']==1
    assert info['changed_by_projection']==info['erased_proposal_edits']==1
    with pytest.raises(ValueError):panel.project(x,np.full_like(x,np.nan),e)

def test_task_scoring_survives_detection_failure_and_test_rows_stay_original(tmp_path,monkeypatch):
    path=tmp_path/'input.csv'
    gen=np.random.default_rng(15)
    values=gen.integers(2,50,(80,2))
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','a','b','target','split'])
        for i,x in enumerate(values):
            split='train' if i<40 else 'development' if i<50 else 'calibration' if i<60 else 'test'
            w.writerow([i,*x,2*x[0]-x[1],split])
    e=dict(id='D03',kind='csv',path=str(path),columns=['a','b'],id_column='id',
       label_column='target',split_column='split',encoding=dict(dtype='int64',scale=1.),
       coverage_quantum=1.,budget_ticks=1,bounds_ticks=[[0,100],[0,100]],value_constraints={'*':dict(min=0,integer=True)},
       panel_splits=dict(development='development',calibration='calibration',validation='train'),
       methods=[dict(name='fake',adapter='fake',literature_id='test',function='presence',identity_note='test',parameters={})],
       task=dict(kind='regression',scenario='T',l2=1.))
    cfg=dict(seed=31,datasets=[e],repeats=dict(validation=3),messages_hex=dict(validation=['52503150494c4f54']*3),
             validation_families=199,target=.05,confidence=.95)
    out=tmp_path/'run';out.mkdir();dump(out/'thresholds.json',{'D03/fake':dict(threshold=1.)})
    dump(out/'threshold_lock.json',dict(sha256=panel.sha256(out/'thresholds.json')))
    class Fake:
        capability=dict(identity='always-reject',original_access=False)
        def embed(self,x,key,payload):
            y=x.copy();y[:,0]+=1
            return y,{},{}
        def detect(self,x,key,side,original=None):return dict(score=0.,valid=False)
    monkeypatch.setattr(panel,'locked',lambda *args:cfg)
    monkeypatch.setattr(panel,'method_for',lambda *args:Fake())
    panel.run_case(('unused',str(out),'validation','D03','fake',0))
    folder=out/'validation/D03/fake_r0';r=json.loads((folder/'record.json').read_text())
    assert r['status']=='evaluated' and r['task_completed'] and not r['detection']['detection_checks_pass']
    d=panel.load_dataset(e);saved=d.read_candidate(folder/'candidate.csv')
    np.testing.assert_array_equal(saved[40:],values[40:])
    assert (folder/'task_arrays.npz').exists()
