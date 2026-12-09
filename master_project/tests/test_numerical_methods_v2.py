"""Independent protocol checks: native precision, sequence support and null isolation."""
import numpy as np
import pytest
from watermark.benchmark.numerical_adapters_v2 import Representation, selected, temporal_blocks, pair_blocks
from watermark.benchmark.detection_protocol import freeze_threshold, summarize_validation
from watermark.benchmark.common import Incompatible


@pytest.mark.parametrize('integer_fields', [[0], ['count']])
def test_integer_fields_cannot_spend_fractional_unit_budget(integer_fields):
    rep = Representation.fit(np.array([[0., 0.], [2., 10.]]), ['count', 'value'], integer_fields)
    clean = rep.encode(np.array([[1., 5.]]))
    saved = rep.project(clean + 100, clean, 10)
    assert saved[0, 0] == clean[0, 0]
    assert saved[0, 1] - clean[0, 1] == 10


def test_projection_freezes_constant_fields_and_roundtrips():
    rep = Representation.fit(np.array([[3., 2.], [3., 4.]]), ['constant', 'value'])
    clean = rep.encode(np.array([[3., 3.]]))
    saved = rep.project(clean - 99.4, clean, 10)
    assert saved[0, 0] == clean[0, 0]
    np.testing.assert_array_equal(rep.encode(rep.decode(saved)), saved)


def test_projection_rejects_nonfinite_proposal():
    rep = Representation.fit([[0.], [1.]], ['value'])
    with pytest.raises(ValueError): rep.project([[np.nan]], [[0.]], 10)


def make_seq(n=32, p=2, **kwargs):
    return selected(np.arange(n*p).reshape(n,p), np.arange(n), [f'c{i}' for i in range(p)], 'D14/test', **kwargs)


def test_temporal_windows_never_cross_entities():
    ds=make_seq(n=40, sequence_length=10)
    blocks=temporal_blocks(ds, 'Dataset-DWT')
    for _, indices in blocks:
        rows=indices // 2
        assert np.all(rows//10 == rows[:, :1]//10)
        assert np.all(np.diff(rows,axis=1)==1)
        assert len(rows)==4


def test_temporal_windows_preserve_gaps():
    ds=make_seq(n=20, sample_index=np.r_[np.arange(10), np.arange(20,30)])
    for _,indices in temporal_blocks(ds,'Dataset-DWT'):
        t=ds.metadata['sample_index'][indices//2]
        assert np.all(np.diff(t,axis=1)==1)
        assert len(t)==2


def test_unordered_tables_reject_temporal_methods():
    with pytest.raises(Incompatible): temporal_blocks(make_seq(), 'RCV')


def test_pair_blocks_never_pair_across_sequence_boundary():
    ds=make_seq(n=30,sequence_length=5)
    for _,indices in pair_blocks(ds,'GAHSW'):
        rows=indices.ravel().reshape(-1,2)//2
        assert np.all(rows[:,0]//5==rows[:,1]//5)
        assert np.all(np.diff(rows,axis=1)==1)


def test_rcv_appliances_uses_same_unit_temperature_pair():
    ds=selected(np.zeros((16,26)),np.arange(16),[f'c{i}' for i in range(26)],'D16/test',sequence_length=16)
    _,indices=temporal_blocks(ds,'RCV')[0]
    assert np.all(indices[:,0,:]%26==4)
    assert np.all(indices[:,1,:]%26==2)


def test_calibration_ignores_positive_scores():
    records=[dict(positive=dict(score=999),unmarked_control=dict(score=.4),null_trials=[dict(score=.6)])]
    assert freeze_threshold(records)==np.nextafter(.6,np.inf)
    records[0]['positive']['score']=-999
    assert freeze_threshold(records)==np.nextafter(.6,np.inf)


def test_validation_counts_wrong_key_family_once():
    rows=[dict(family=i,input=k,key_sha256=str(i),score=(1. if i==0 else 0.),claim_valid=True)
          for i in range(199) for k in ('marked','unmarked')]
    r=summarize_validation(dict(score=1,claim_valid=True),dict(score=0,claim_valid=True),rows,.5)
    assert r['false_families']==1
    assert r['families']==199
