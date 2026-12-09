import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
from watermark.benchmark import scientific_grid_extension2 as e
from watermark.benchmark.methods import Method
KEY=b'2'*32;PAYLOAD=b'abcdefgh'

@pytest.mark.parametrize('budget',[1,2,4,8])
def test_ak_equals_existing_hmac_scalar_mapping(budget):
    d=SimpleNamespace(values=np.zeros((4096,1)),metadata=dict(row_ids=np.arange(4096).astype(str),column_ids=np.array(['native_scalar'])),config=dict(id='grid2-AK'))
    m=Method('AK',dict(quantum=1,gamma=16,xi=int(np.log2(budget))+1),d,8)
    expected=list(m._ak_cells(KEY));ix,raw,want=e.ak_raw(KEY)
    assert expected==list(zip(ix,np.zeros(len(ix),int),raw%(int(np.log2(budget))+1),want))
    x=np.random.default_rng(2).integers(0,65536,(2,64,8,8),dtype=np.uint16)
    y,side,_=e.integer_embed(x,'AK',KEY,PAYLOAD,budget,None)
    assert np.max(abs(y.astype(float)-x))<=budget
    assert e.detect(e.prepare(y,None,'AK',side,None,{}),'AK',KEY,budget,PAYLOAD,{})['score']==1

def test_nshgw_optimized_candidate_enumeration_equals_source():
    rng=np.random.default_rng(1);source=e.legacy('watermark.literature_v12')
    for i in range(100):
        x=rng.integers(-25,26,rng.integers(1,80));lo,hi=int(x.min()),int(x.max());pred=(lo+hi)//2
        assert e.nshgw_parameters_fast(x,pred,lo,hi)==source.nshgw_parameters(x,pred,lo,hi)
    q=rng.integers(0,100,(2,4096));gg=np.tile(e.groups(KEY),q.size//64);bits=np.unpackbits(np.frombuffer(PAYLOAD,np.uint8))
    y,side,_=e.nshgw_embed_fast(q,gg,bits);other,ss,_=source.nshgw_embed(q,gg,bits)
    assert np.array_equal(y,other) and side==ss

@pytest.mark.parametrize('budget',[1,8])
def test_nshgw_native_lattice_and_pooled_source_decoding(budget):
    x=np.random.default_rng(3).integers(0,600,(2,64,8,8),dtype=np.uint16);p=np.zeros((2,64,3),int)
    y,side,_=e.integer_embed(x,'NSHGW',KEY,PAYLOAD,budget,p)
    assert np.max(abs(y.astype(float)-x))<=budget and np.array_equal(x%budget,y%budget)
    source=e.legacy('watermark.literature_v12');gg=np.tile(e.groups(KEY),x.size//64)
    bits=source.nshgw_decode(y//budget,gg,side['blocks'][0],64)['bits']
    assert e.decode(e.prepare(y,None,'NSHGW',side,p,{}),'NSHGW',KEY,budget,{})['bits']==bits
    restored=source.nshgw_decode(y//budget,gg,side['blocks'][0],64,True)*budget+y%budget
    assert np.array_equal(restored,x)

def test_gahsw_pooled_decoder_equals_direct_votes_and_restores():
    x=np.random.default_rng(8).integers(0,400,(1,64,8,8),dtype=np.uint16);p=np.zeros((1,64,3),int)
    y,side,_=e.integer_embed(x,'GAHSW',KEY,PAYLOAD,4,p);ss=side['blocks'][0]
    q=(y//4).reshape(-1,2).astype(int);col=np.array(ss['column']);mag=abs(q[np.arange(len(q)),col]-np.array(ss['predictor'])[col])
    for key in [KEY,b'x'*32]:
        gg=e.ga_groups(key,ss['salt'],ss['context']);peak=np.array(ss['peak'])[gg];valid=~np.array(ss['skip'])
        votes=np.zeros((64,2),int)
        for bit in (0,1):votes[:,bit]=np.bincount(gg[valid&(mag==peak+bit)],minlength=64)
        assert e.decode(e.prepare(y,None,'GAHSW',side,p,{}),'GAHSW',key,4,{})['bits']==e.legacy('watermark.literature_v11').votes_to_bits(votes)
    gg=e.ga_groups(KEY,ss['salt'],ss['context']);peak=np.array(ss['peak'])[gg]
    restore=(~np.array(ss['skip']))&(mag>peak);rr=np.flatnonzero(restore)
    q[rr,col[rr]]-=np.where(q[rr,col[rr]]-np.array(ss['predictor'])[col[rr]]>=0,1,-1)
    assert np.array_equal(q.reshape(x.shape)*4+y%4,x)

def test_pkf_keeps_source_psd_and_native_budget():
    x=np.random.default_rng(4).integers(0,400,(1,64,8,8),dtype=np.uint16);p=np.zeros((1,64,3),int)
    y,side,_=e.integer_embed(x,'PKF',KEY,PAYLOAD,2,p)
    assert y.dtype==x.dtype and np.max(abs(y.astype(float)-x))<=2
    expected=e.legacy('expanded_methods_v5').pkf_score(y.reshape(-1,64).astype(float),KEY,32.)
    assert e.decode(e.prepare(y,None,'PKF',side,p,{}),'PKF',KEY,2,{})['score']==expected['score']

def test_temporal_alignment_and_roundtrip():
    ids=np.array([f'trajectory{i}/frame{t}' for i in range(2) for t in range(100,108)])
    p=e.positions(ids,(512,512,2),'temporal')
    assert np.all(p[:8]==p[0]) and np.all(p[8:]==p[8])
    x=np.arange(16*64*64).reshape(16,64,8,8).astype(np.float32)
    v=e.temporal_series(x);assert np.array_equal(e.from_series(v,x.shape),x)
    assert np.array_equal(v[0,0],x[:8,0,0,0])

@pytest.mark.parametrize('name',['RCV','Dataset-DWT'])
def test_temporal_native_budget_and_true_series(name):
    x=np.random.default_rng(5).normal(size=(8,64,8,8)).astype(np.float32);settings=dict(analysis_scale=.001)
    y,side,diag=e.temporal_embed(x,name,KEY,PAYLOAD,.01,settings)
    assert y.dtype==np.float32 and np.max(abs(y.astype(float)-x))<=.01 and not side
    prepared=e.prepare(y,None,name,side,None,settings);decoded=e.decode(prepared,name,KEY,.01,settings)
    assert len(decoded['bits'])==64
    if name=='RCV':
        mask=np.ones(4096,bool);mask[e.rcv_indices()[:,1]]=False
        assert np.array_equal(e.temporal_series(y)[:,mask],e.temporal_series(x)[:,mask])
        assert max(diag['proposal_max_moment_errors'])<1e-10
