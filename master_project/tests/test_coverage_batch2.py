import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.coverage2_methods import make_method,stable_fit
from watermark.benchmark.methods import evaluate_claim

def data(x):
    return SimpleNamespace(values=x,config=dict(id='test',kind='csv',domain='general'),
        metadata=dict(row_ids=np.arange(len(x)).astype(str),column_ids=np.arange(x.shape[1]).astype(str)))
def params(method,n):
    return dict(base_method=method,quantum=1.,budget_ticks=1,bounds_ticks=[[0,1000]]*n)

def test_balanced_mapping_covers_all_positions_and_preserves_sums():
    x=np.random.default_rng(1).integers(1,999,(1600,6)).astype(float)
    m=make_method('balanced',params('WATERMILL-balanced',6),data(x),8)
    y,side,diag=m.embed(x,b'k'*32,b'RP1PILOT')
    assert diag['uncovered_message_positions']==0
    np.testing.assert_array_equal(y.sum(0),x.sum(0))
    assert evaluate_claim(m.detect(y,b'k'*32,side),b'RP1PILOT')['claim_valid']
    assert not evaluate_claim(m.detect(y,b'w'*32,side),b'RP1PILOT')['claim_valid']

def test_controls_support_16_bit_message_and_budget():
    x=np.random.default_rng(2).integers(10,90,(1600,2)).astype(float)
    m=make_method('sion16',params('Sion-control',2),data(x),2)
    y,side,_=m.embed(x,b'k'*32,b'RP')
    assert m.information_bits==16 and np.max(abs(y-x))<=1
    assert len(m.detect(y,b'k'*32,side)['bits'])==16

def test_stable_power_fit_handles_large_offset_and_tiny_spread():
    x=np.array([[1e12,20],[1e12+1,20],[1e12+2,20],[1e12+3,20]])
    z,p=stable_fit(x)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z[:,0].std(),1)
    np.testing.assert_array_equal(z[:,1],0)

def test_new_histogram_adapters_preserve_shape_and_decode_without_truth():
    x=np.random.default_rng(3).integers(1,40,(64,32)).astype(float)
    for name in ['NSHGW','SDHSW']:
        m=make_method(name,dict(quantum=1.,groups=4),data(x),8)
        y,side,diag=m.embed(x,b'k'*32,b'RP1PILOT')
        assert y.shape==x.shape and np.max(abs(y-x))<=2
        assert len(m.detect(y,b'k'*32,side)['bits'])==64

def test_b2_cached_identity_matches_legacy_selection_and_score():
    from watermark.benchmark.common import legacy
    import hashlib
    x=np.random.default_rng(4).integers(1,100,(300,3)).astype(float)
    m=make_method('B2Mark',dict(quantum=1.,domains_ticks=[[0,101]]*3),data(x),8)
    y,side,_=m.embed(x,b'k'*32,b'RP1PILOT')
    actual=m.detect(np.rint(y),b'k'*32,side);hits=n=0
    for j in range(3):
        key=hashlib.sha256(b'k'*32+str(j).encode()).digest()
        r=legacy('expanded_methods_v5').b2_score(np.rint(y)[:,j:j+1],m.coords,key,64,4,[0,101])
        hits+=r['score']*r['samples'];n+=r['samples']
    assert actual['samples']==n and abs(actual['score']-hits/n)<1e-14
