import numpy as np
import pytest
from watermark.benchmark.parameter_tradeoff_v1 import ParameterizedDCT, atbam, with_ak_gamma
from watermark.benchmark.image_payload_v4 import NumericalImageAdaptation, DCT
from watermark.benchmark.numerical_adapters_v2 import make_method


def fixture():
    x = np.random.default_rng(73).integers(1000, 9000, (2048, 4)).astype(float)
    ids = np.array([f'r{i}' for i in range(len(x))])
    return x, ids, b'k'*32, b'message!'


def test_default_dct_exact_and_group_parameter_effect():
    x, ids, key, payload = fixture()
    old = NumericalImageAdaptation(DCT, ids)
    new = ParameterizedDCT(ids)
    a, sa, da = old.embed(x, key, payload)
    b, sb, db = new.embed(x, key, payload)
    np.testing.assert_array_equal(a, b)
    assert sa == sb and da == db and old.detect(a,key,sa) == new.detect(b,key,sb)
    outputs = []
    for size in (8,16,32):
        m = ParameterizedDCT(ids, average_group_size=size)
        y, side, diag = m.embed(x,key,payload)
        assert side['groups'] == int(np.ceil(len(x)/size))
        shortened = ParameterizedDCT(ids[:1024], average_group_size=size)
        assert shortened.detect(y[:1024],key,side)['group_count'] == side['groups']
        outputs.append(y)
    assert not np.array_equal(outputs[0],outputs[1]) and not np.array_equal(outputs[1],outputs[2])


@pytest.mark.parametrize('name', ['AK','ATBaM'])
def test_density_fixed_input_nested_selection_and_shared_detector(name):
    x, ids, key, payload = fixture(); selections=[]; candidates=[]
    for gamma in (1,2,4):
        if name=='AK':
            m = make_method('AK',x,ids,['a','b','c','d'],'test',x)
            m = with_ak_gamma(m,gamma)
            rows = {int(r[0]) for r in m._ak_cells(key)}
        else:
            m=atbam(ids,gamma); rows=set(m.positions(x,key)[0].tolist())
        y,side,diag=m.embed(x,key,payload)
        assert y.shape==x.shape and m.p['gamma']==gamma
        assert m.detect(y,key,side)['valid']
        if name=='AK': assert m.detect(y,key,side)['matches']==len(rows)
        selections.append(rows); candidates.append(y)
    assert selections[2] < selections[1] < selections[0]
    assert not np.array_equal(candidates[0],candidates[1])


@pytest.mark.parametrize('value', [0,-1,1.5,True])
def test_invalid_parameters(value):
    _,ids,_,_=fixture()
    with pytest.raises(ValueError): ParameterizedDCT(ids,average_group_size=value)
    with pytest.raises(ValueError): atbam(ids,value)
