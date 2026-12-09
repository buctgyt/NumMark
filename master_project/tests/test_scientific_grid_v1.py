import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import scientific_grid as g

def test_native_rounding_respects_exact_budget():
    x=np.array([0,1,65535],np.uint16)
    assert np.array_equal(g.native_project(x,[-100,1.7,70000],1),[0,2,65535])
    x=np.array([0.,-1.32,1e8],np.float32)
    y=g.native_project(x,x.astype(float)+.123456,.1)
    assert y.dtype==np.float32 and np.max(abs(y.astype(float)-x))<=.1
    assert y[-1]==x[-1]

def test_spatial_support_preserves_unselected_values_and_channels():
    x=np.arange(2*32*32*3).reshape(2,32,32,3).astype(np.uint16)
    p=g.tile_positions(['a','b'],x.shape[1:],8);a=g.gather(x,p)
    assert len(np.unique(p[0],axis=0))==8
    y=g.scatter(x,p,a+1)
    assert np.count_nonzero(y!=x)==2*8*64
    assert np.array_equal(g.gather(y,p),a+1)
    assert np.array_equal(p,g.tile_positions(['a','b'],x.shape[1:],8))

def test_qim_reuses_legacy_exact_core_and_decoder():
    key=b'a'*32;payload=b'12345678';x=np.random.default_rng(1).normal(size=(1,64,8,8)).astype(np.float32)
    y,_=g.embed(x,'QIM',key,payload,.2)
    mod=g.legacy('owb.methods');raw=mod.ScalarMethod('QIM').embed(x[0],payload,key,dict(strength=.2))
    assert np.array_equal(y[0],g.native_project(x[0],raw,.2))
    legacy=mod.ScalarMethod('QIM').detect(y[0],key,dict(strength=.2))
    decoded=g.decode(g.prepare_detection(y,'QIM'),'QIM',key,.2)
    assert decoded['bits']==legacy['decoded_frame_bits'][:64] and decoded['crc']==legacy['crc_pass']
    assert g.detect(g.prepare_detection(y,'QIM'),'QIM',key,.2,payload)['payload_match']

def test_dwt_haar_roundtrip_and_known_signal():
    mod=g.legacy('watermark.literature_v20');x=np.zeros((3,64,8,8),np.float32)
    a,b=mod.haar(x);assert np.array_equal(mod.inverse_haar(a,b),x)
    y,_=g.embed(x,'NearLossless-DWT',b'b'*32,b'12345678',.1)
    yes=g.decode(g.prepare_detection(y,'NearLossless-DWT'),'NearLossless-DWT',b'b'*32,.1)['score']
    no=g.decode(g.prepare_detection(y,'NearLossless-DWT'),'NearLossless-DWT',b'c'*32,.1)['score']
    assert yes>10 and yes>abs(no)

def test_pod_scores_common_hidden_positions_and_ignores_hidden_input():
    rng=np.random.default_rng(2);train=rng.normal(size=(12,8,8,2)).astype(np.float32)
    model=g.fit_pod(train,3);x=train[:2].copy()
    before,arrays=g.evaluate_pod(x,x,model)
    changed=x.copy();changed[:,1::2,1::2]+=100
    after,arrays2=g.evaluate_pod(changed,x,model)
    assert before==after and np.array_equal(arrays['coefficients'],arrays2['coefficients'])
    changed[:,::2,::2]+=1
    after,_=g.evaluate_pod(changed,x,model)
    assert after['rmse']!=before['rmse'] and after['observed_fraction']==.25

def test_scientific_diagnostics_do_not_wrap_boundaries():
    x=np.zeros((1,8,8,2),np.float32);y=x.copy();y[:,0,:,0]=1
    q=g.grid_quality(x,y,'D07')
    assert q['divergence_change_rms_per_grid_index']>0
    assert q['derivative_scope'].startswith('centered interior')

def test_classifier_fit_and_metrics():
    labels=np.repeat(np.arange(10),3);x=np.broadcast_to(labels[:,None,None,None]*100,(30,8,8,13)).astype(np.uint16).copy()
    m=g.fit_eurosat(x,labels);scores,_=g.evaluate_eurosat(x,labels,m)
    assert scores['accuracy']>.9
