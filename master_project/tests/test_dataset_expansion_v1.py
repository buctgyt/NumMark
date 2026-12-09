import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.expansion_tasks import lag_indices,ExpansionTask
from watermark.benchmark.dataset_expansion import selected_table,physical_quality
from watermark.benchmark.common_panel import project
from watermark.benchmark.datasets import Dataset


def test_lags_exclude_future_gaps_split_crossing_and_other_station():
    times=np.array([0,1,3,0,1,2,3])
    entity=np.array(['a']*3+['b']*4)
    split=np.array(['train']*3+['train','train','test','test'])
    targets,links=lag_indices(times,entity,split,[1])
    assert targets.tolist()==[1,4,6]
    assert links.ravel().tolist()==[0,3,5]
    with pytest.raises(ValueError,match='Duplicate'):
        lag_indices(np.array([0,0]),np.array(['a','a']),np.array(['train','train']),[1])


def test_method_view_has_no_targets_reference_or_source_values():
    config=dict(id='X',kind='npz',domain='general',task={'reference_path':'private'})
    data=Dataset(config,np.ones((4,2)),dict(row_ids=np.array(['a','b','c','d']),
        column_ids=np.array(['u','v']),labels=np.array([4,3,2,1])),Path('source'),'',{'private':'reference'})
    view=selected_table(data,np.array([True,False,True,False]))
    assert view.raw is None
    assert set(view.metadata)=={'row_ids','column_ids'}
    assert set(view.config)=={'id','kind','domain'}
    assert 'task' not in view.config


def test_one_tick_budget_preserves_distinct_physical_units():
    x=np.array([[0.,100.],[3.,120.]])
    e=dict(coverage_quantum=1.,budget_ticks=1,bounds_ticks=[[0,1000],[0,1000]],
           columns=['power','voltage'],column_names=['power','voltage'],
           physical_units=['kW','V'],physical_quantum=[.001,.01],value_constraints={'*':{'min':0}})
    y,diag=project(x,np.array([[-4.,104.],[6.,117.]]),e)
    assert np.array_equal(y,[[0,101],[4,119]])
    physical=(y-x)*e['physical_quantum']
    assert np.all(np.abs(physical)<=np.array(e['physical_quantum'])+1e-12)
    assert diag['proposal_input_validity']['violating_values']==1
    report=physical_quality(e,x,y,x)
    assert report['per_field'][0]['max_abs']==pytest.approx(.001)
    assert report['per_field'][1]['max_abs']==pytest.approx(.01)


def test_one_raw_edit_is_reused_consistently_across_prediction_windows(tmp_path):
    n=72
    t=np.arange(n);entity=np.array(['site']*n)
    split=np.where(t<36,'train','test')
    physical=np.column_stack([20+np.sin(t/3),50+np.cos(t/4)])
    quantum=np.array([.01,.1]);ticks=np.rint(physical/quantum)
    ref=tmp_path/'ref.npz';np.savez(ref,physical_values=physical,labels=physical[:,0])
    e=dict(id='X',physical_quantum=quantum.tolist(),
        task=dict(reference_path=str(ref),scenario='I',kind='rolling_raw_record_regression',lags_hours=[1,2,3],l2=1.))
    data=Dataset(e,ticks,dict(time_hours=t,entity=entity,split=split,
        row_ids=t.astype(str),column_ids=np.array(['a','b'])),Path('x'),'',{})
    task=ExpansionTask(e,data)
    candidate=ticks.copy();candidate[50,0]+=1
    features=task.features(candidate*quantum)
    original=task.features(ticks*quantum)
    touched=np.flatnonzero(np.any(abs(features-original)>1e-12,axis=1))
    assert task.targets[touched].tolist()==[51,52,53]
    for row in touched:
        assert np.count_nonzero(abs(features[row]-original[row])>1e-12)==1
    metrics,arrays=task.evaluate(candidate)
    assert metrics['scored_windows_with_changed_input']==3
    assert np.array_equal(arrays['truth'],physical[task.targets[task.score],0])
    assert np.array_equal(task.labels,physical[:,0])
    assert np.array_equal(candidate[split=='train'],ticks[split=='train'])
    assert np.all(split[task.inputs]==split[task.targets,None])
