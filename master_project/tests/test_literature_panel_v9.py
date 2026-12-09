"""Mechanism/inverse and evaluator separation checks for the new adapters."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from watermark.literature_v9 import (power_fit,power_inverse,sdhsw_embed,
    sdhsw_decode_restore,spectral_transform,spectral_pattern,tabdrw_prepare,tabdrw_score)


@pytest.mark.parametrize('message',[np.zeros(16,int),np.ones(16,int),np.tile([0,1],8)])
def test_square_dual_layer_exact_inverse_and_message(message):
    rng=np.random.default_rng(20)
    q=rng.integers(-100,100,(256,12),dtype=np.int16)*3
    key=b'a'*32
    marked,side,diag=sdhsw_embed(q,key,message,groups=4)
    bits,restored,votes=sdhsw_decode_restore(marked,key,side)
    assert diag['covered_bits']==len(message)
    np.testing.assert_array_equal(restored,q)
    np.testing.assert_array_equal(bits,message)
    assert np.max(abs(marked-q))<=1
    wrong,_,_=sdhsw_decode_restore(marked,b'b'*32,side)
    assert not np.array_equal(wrong,message)


def test_power_inverse_signed_and_constant_columns():
    x=np.random.default_rng(4).normal(0,3,(101,7));x[:,-1]=2.
    z,p=power_fit(x)
    np.testing.assert_allclose(power_inverse(z,p),x,atol=1e-10,rtol=1e-10)


def test_spectral_pair_reality_and_zero_strength_identity():
    x=np.random.default_rng(5).normal(20,3,(60,52))
    z,_=power_fit(x);s=spectral_pattern(z,b'x'*32)
    y,n=spectral_transform(x,s,0,.1)
    assert n==0
    np.testing.assert_allclose(y,x,atol=1e-9,rtol=0)
    assert not np.array_equal(s,spectral_pattern(z,b'y'*32))
    out=tabdrw_score(tabdrw_prepare(x),b'x'*32)
    assert 0<=out['score']<=1
