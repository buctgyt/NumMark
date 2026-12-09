"""Mechanism and serialization tests; no scientific-utility assertions."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from watermark import literature_v11 as m


def test_geometric_nearest_uses_value_distance_and_parity():
    # Geometric/log midpoint differs from arithmetic midpoint: 2.9 is nearer 1.
    assert m.geometric_index(np.array([2.9,-3.1,0.]),5.,1.).tolist()==[0,1,0]
    p=dict(max_cells=20,information_bits=8,coefficient_frame=3,ratio=1.003,reference_base=.001)
    x=np.random.default_rng(1).uniform(20,30,(20,96));bits=np.array([0,1,1,0,0,1,0,1])
    y,side,aux,diag=m.dwt_embed(x,b'key',bits,p)
    assert m.dwt_decode(y,b'key',p)['bits']==bits.tolist()
    assert m.dwt_decode(np.rint(y/.01)*.01,b'key',p)['bits']==bits.tolist()
    np.testing.assert_allclose(y[:,0::2]-y[:,1::2],x[:,0::2]-x[:,1::2],atol=1e-12)
    assert not side and not aux


def test_dwt_negative_zero_and_tail_no_nan():
    x=np.tile(np.array([-2.,-1.8,0.,0.,2.,2.1,3.]),(16,1))
    p=dict(max_cells=16,information_bits=4,coefficient_frame=3,ratio=1.003,reference_base=.001)
    y,*_=m.dwt_embed(x,b'key',np.array([0,1,0,1]),p)
    assert np.isfinite(y).all()
    np.testing.assert_array_equal(x[:,-1],y[:,-1])


def test_watermill_sum_and_signed_integer_bound_after_roundtrip():
    gen=np.random.default_rng(3);q=gen.integers(-200,3500,(200,12));x=q*.01
    c=dict(region_id=np.repeat([0,1],100),time_ids=np.arange(12))
    p=dict(max_pairs_per_group=50,max_bit=1,information_bits=8,valid_min_C=-3,valid_max_C=45)
    bits=np.array([0,1,1,0,1,0,0,1]);y,side,aux,diag=m.watermill_embed(x,b'key',bits,p,c,.01)
    z=np.rint(y/.01).astype(int)
    for r in [0,1]:np.testing.assert_array_equal(z[c['region_id']==r].sum(0),q[c['region_id']==r].sum(0))
    assert abs(z-q).max()<=2
    assert m.watermill_decode(z*.01,b'key',p,aux,.01)['bits']==bits.tolist()
    assert set(aux)=={'pairs','bit_positions'} and not any(k in side for k in ['message','bits','original'])
    assert m.watermill_decode(x,b'key',p,aux,.01)['bits']!=bits.tolist()
    assert m.watermill_decode(y,b'wrong',p,aux,.01)['bits']!=bits.tolist()


def test_sion_violator_definition_and_bound_rollback():
    p=dict(group_length=16,max_groups=40,information_bits=4,confidence=.9,vfalse=.2,vtrue=.3,bound_C=.1,valid_min_C=-3,valid_max_C=45)
    group=np.arange(16)*.01+25
    for bit in [0,1]:
        y,ok=m.sion_group(group,bit,p,.01)
        assert np.max(abs(y-group))<=.1+1e-12
        if ok:assert m.sion_mark(y,p)==bit
        else:np.testing.assert_array_equal(y,group)
    locked=dict(p,bound_C=0.)
    y,ok=m.sion_group(group,1-int(m.sion_mark(group,p)==1),locked,.01)
    assert not ok
    np.testing.assert_array_equal(y,group)
    x=np.tile(group,(20,4));bits=np.array([0,1,0,1])
    y,side,aux,diag=m.sion_embed(x,b'key',bits,p,.01)
    assert not side and not aux and diag['subsets']==40
    assert len(m.sion_decode(y,b'key',p)['bits'])==4
