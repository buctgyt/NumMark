import inspect
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
from watermark.benchmark import scientific_grid_extension as e
from watermark.benchmark import scientific_grid as g

KEY=b'g'*32
PAYLOAD=b'abcdefgh'

def test_tabular_source_formula_and_pooled_score():
    x=np.random.default_rng(9).normal(size=(2,64,8,8)).astype(np.float32)
    y,_,_=e.tab_embed(x,KEY,.1);mod=e.legacy('tabularmark_v3')
    for i in range(2):
        expected=mod.embed(x[i],.1,256,KEY,'scientific-grid-extension-v1',500)
        assert np.array_equal(y[i],g.native_project(x[i],expected,.1))
    score=e.decode(e.prepare(y,x,'TabularMark',{},None),'TabularMark',KEY,.1)['score']
    source=[mod.detect(x[i].astype(float),y[i].astype(float),.1,256,KEY,'scientific-grid-extension-v1',500)['z'] for i in range(2)]
    assert score==np.mean(source)

@pytest.mark.parametrize('dtype',[np.uint16,np.float32])
@pytest.mark.parametrize('budget',[1,2,4,8])
def test_pairing_exact_sum_native_budget_and_message(dtype,budget):
    rng=np.random.default_rng(4)
    x=rng.integers(0,65536,size=(8,64,8,8)).astype(dtype)
    if dtype==np.float32:x=(rng.normal(size=x.shape)*.4).astype(dtype);budget*=.0003
    y,side,diag=e.watermill_embed(x,KEY,PAYLOAD,budget)
    assert y.dtype==x.dtype and np.max(abs(y.astype(float)-x))<=budget
    assert np.all((y.astype(float)-x).sum((2,3))==0)
    assert diag['pairs']>64
    result=e.detect(e.prepare(y,None,'WATERMILL',side,None),'WATERMILL',KEY,budget,PAYLOAD)
    assert result['payload_match']
    other,other_side,_=e.watermill_embed(x,KEY,b'12345678',budget)
    assert side==other_side  # side schedule must not encode the message
    assert not np.array_equal(y,other)

def test_pairing_extremes_and_subnormals():
    x=np.resize(np.array([0,1,65534,65535],np.uint16),(2,64,8,8))
    y,_,_=e.watermill_embed(x,KEY,PAYLOAD,1)
    assert np.all((y.astype(float)-x).sum((2,3))==0)
    x=np.resize(np.array([0,1,-1,1e-40,-1e-40,1e30,-1e30],np.float32),(2,64,8,8))
    y,_,_=e.watermill_embed(x,KEY,PAYLOAD,.001)
    assert np.isfinite(y).all() and np.max(abs(y.astype(float)-x))<=.001

def test_pairing_insufficient_capacity_is_an_erasure_not_false_success():
    x=np.zeros((1,64,8,8),np.float32)
    y,side,diag=e.watermill_embed(x,KEY,PAYLOAD,.001)
    assert diag['pairs']==0 and np.array_equal(y,x)
    result=e.detect(e.prepare(y,None,'WATERMILL',side,None),'WATERMILL',KEY,.001,PAYLOAD)
    assert not result['claim_valid'] and result['erased_bits']==64

@pytest.mark.parametrize('dtype',[np.uint16,np.float32])
def test_ontology_native_sign_and_residual_retention(dtype):
    rng=np.random.default_rng(5);x=rng.integers(0,100,size=(2,64,8,8)).astype(dtype)
    step=1.;budget=2.
    if dtype==np.float32:x=((x-50)*.00314159).astype(dtype);step=.00015;budget=.0003
    x[:,0]=0;positions=np.zeros((2,64,3),int);settings=dict(ontology_step=step,ontology_circles=[5001])
    y,side,diag=e.ontology_embed(x,KEY,PAYLOAD,budget,positions,settings)
    assert y.dtype==x.dtype and np.max(abs(y.astype(float)-x))<=budget
    assert np.array_equal(np.sign(x),np.sign(y)) and diag['relation_violations']==0
    assert set(side)=={'blocks','step'}
    # Pooled decoder must equal per-channel source decoding on the saved data.
    q=e.analysis_ticks(y,step);groups=np.tile(e.ontology_groups(KEY),2*64)
    expected=e.legacy('watermark.literature_v12').ontology_decode(q,groups,side['blocks'][0],64)
    actual=e.decode(e.prepare(y,None,'Ontology-guided',side,positions),'Ontology-guided',KEY,budget)
    assert actual['bits']==expected['bits']

@pytest.mark.parametrize('dtype',[np.uint16,np.float32])
def test_dem_known_message_zero_control_and_capacity(dtype):
    x=np.full((2,64,8,8),100,dtype);budget=4 if dtype==np.uint16 else .003
    y,side,_=e.dem_embed(x,KEY,PAYLOAD,budget)
    result=e.detect(e.prepare(y,x,'DEM-DCT',side,None),'DEM-DCT',KEY,budget,PAYLOAD)
    assert result['payload_match'] and len(result['bits'])==16
    blank=e.decode(e.prepare(x,x,'DEM-DCT',side,None),'DEM-DCT',KEY,budget)
    assert blank['bits']==[-1]*16
    assert not side and np.max(abs(y.astype(float)-x))<=budget

def test_decoder_has_no_expected_message_or_hidden_original_access():
    assert list(inspect.signature(e.decode).parameters)==['prepared','name','key','budget']
    # Original is required only by the two explicitly nonblind preparation paths.
    x=np.ones((1,64,8,8),np.uint16)
    for name in ['TabularMark','DEM-DCT']:
        with pytest.raises(AttributeError):e.prepare(x,None,name,{},None)
