import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/rp1'))
from watermark.benchmark.coverage_methods import make_method
from watermark.benchmark.common import Incompatible
from watermark.benchmark.methods import evaluate_claim
from run_coverage_batch1 import project


def dataset(x):
    return SimpleNamespace(values=x,config=dict(id='test',kind='csv',domain='general'),
                           metadata=dict(row_ids=np.arange(len(x)).astype(str),column_ids=np.arange(x.shape[1]).astype(str)))


def test_pairing_preserves_sums_and_does_not_receive_truth():
    x=np.random.default_rng(12).integers(1,1000,(1600,6)).astype(float)
    m=make_method('WATERMILL',dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,2000]]*6),dataset(x),8)
    payload=b'RP1PILOT';key=b'k'*32
    y,side,diag=m.embed(x,key,payload)
    np.testing.assert_array_equal(y.sum(0),x.sum(0))
    assert np.max(abs(y-x))<=1
    r=m.detect(y,key,side)
    assert evaluate_claim(r,payload)['claim_valid']
    assert not evaluate_claim(r,b'XXXXXXXX')['claim_valid']
    assert not evaluate_claim(m.detect(y,b'w'*32,side),payload)['claim_valid']
    assert set(side)=={'pairs','bit_positions'}


def test_sion_rollbacks_respect_budget_and_decoder_is_payload_free():
    x=np.random.default_rng(2).integers(0,10,(1600,2)).astype(float)
    m=make_method('Sion',dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,20]]*2),dataset(x),8)
    y,side,diag=m.embed(x,b'a'*32,b'RP1PILOT')
    assert np.max(abs(y-x))<=1 and side=={}
    assert diag['subsets']==diag['successful_subsets']+diag['skipped_subsets']
    assert len(m.detect(y,b'a'*32,side)['bits'])==64


def test_shehab_keeps_unselected_fields_and_decodes_saved_side():
    x=np.random.default_rng(3).integers(1,100,(1600,3)).astype(float)
    m=make_method('Shehab',dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,200]]*3),dataset(x),8)
    y,side,diag=m.embed(x,b'a'*32,b'RP1PILOT')
    np.testing.assert_array_equal(y[:,1:],x[:,1:])
    assert np.max(abs(y-x))<=1 and 'T_star' in side
    assert len(m.detect(y,b'a'*32,side)['bits'])==64


def test_projection_in_physical_units_and_precision():
    q=.009999999776482582;x=np.array([[0,1],[2,3]])*q
    cfg=dict(coverage_quantum=q,budget_ticks=1,bounds_ticks=[[0,10],[0,10]])
    y,_=project(x,np.array([[-100,100],[.021,.028]]),cfg)
    np.testing.assert_array_equal(y/q,[[0,2],[2,3]])
    assert np.max(abs(y-x))<=q+1e-12


def test_invalid_quantum_and_capacity_are_explicit():
    with pytest.raises(Incompatible):
        make_method('Sion',dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,10]]),dataset(np.full((20,1),.1)),8)
    with pytest.raises(Incompatible):
        make_method('Shehab',dict(quantum=1.,budget_ticks=1,bounds_ticks=[[0,10]]),dataset(np.ones((20,1))),8)


def test_projection_rejects_nonfinite_algorithm_outputs():
    with pytest.raises(ValueError,match='nonfinite'):
        project(np.ones((1,1)),np.array([[np.nan]]),dict(coverage_quantum=1,budget_ticks=1,bounds_ticks=[[0,10]]))
