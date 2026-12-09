import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/rp1'))
from watermark.benchmark.common import legacy
from watermark.benchmark.coverage3_methods import Method,sparse_histogram,real_pairs,layout_blocks,NAMES
from watermark.benchmark.datasets import Dataset,load_dataset
from watermark.benchmark import method_extension as panel
from method_extension_v1 import build_config


def view(x,domain='general',**metadata):
    return Dataset(dict(id='test',domain=domain),np.asarray(x,float),
        dict(row_ids=np.arange(len(x)).astype(str),column_ids=np.arange(np.shape(x)[1]).astype(str),**metadata),
        Path('source'),'',{})


def params(p,budget=1):
    return dict(quantum=1.,budget_ticks=budget,bounds_ticks=[[-10000000,10000000]]*p,
                amplitude_ticks=budget,width_ticks=32.,residual_fraction=.1)


@pytest.mark.parametrize('skip_all',[False,True])
def test_sparse_histogram_matches_dense_including_ties_and_empty_groups(skip_all):
    ad=legacy('three_adapted_methods_v4');rr=np.random.default_rng(77)
    q=rr.integers(-12,13,(281,2));col=rr.integers(0,2,len(q));skip=rr.random(len(q))<.2
    if skip_all:skip[:]=True
    h=ad.hashes(b'x'*32,'histogram',np.arange(len(q),dtype=np.uint64))
    args=(q,col,skip,h,64,np.array([0,1]),rr.integers(0,2,64))
    a=ad.ga_histogram(*args);b=sparse_histogram(*args)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))


def test_sparse_histogram_does_not_allocate_by_value_range():
    ad=legacy('three_adapted_methods_v4');q=np.array([[10**10,0],[0,-10**10],[10**10,0]])
    h=ad.hashes(b'x'*32,'large',np.arange(3,dtype=np.uint64))
    r=sparse_histogram(q,np.array([0,1,0]),np.zeros(3,bool),h,64,np.zeros(2,int),np.ones(64,int))
    assert r[1].shape==(64,) and r[1].max()==10**10


def test_pairing_skips_time_gaps_and_keeps_entity_and_field():
    assert real_pairs(np.arange(5),np.array([0,1,4,6,7])).tolist()==[[0,1],[3,4]]
    d=view(np.arange(24).reshape(12,2),entity=np.array(['a']*6+['b']*6),
        time_hours=np.tile([0,1,3,5,6,8],2))
    blocks=layout_blocks(d,'GAHSW')
    assert len(blocks)==4
    for _,ix in blocks:
        assert len(set((ix%2).ravel()))==1
        for a,b in ix.reshape(-1,2):
            i,j=a//2,b//2
            assert d.metadata['entity'][i]==d.metadata['entity'][j]
            assert d.metadata['time_hours'][j]-d.metadata['time_hours'][i]==1


def test_bounded_pee_is_bit_independent_signed_and_exactly_reversible():
    x=np.random.default_rng(3).integers(-10000,10000,(10000,2)).astype(float)
    m=Method('Farfoura-PEE',params(2),view(x),8)
    a,sa,_=m.embed(x,b'x'*32,b'\x00'*8);b,sb,_=m.embed(x,b'x'*32,b'\xff'*8)
    assert sa['eligible']==sb['eligible'] and len(sa['eligible'])>50
    for y,s,claim in [(a,sa,0),(b,sb,1)]:
        assert abs(y-x).max()<=1 and np.array_equal(y//100,x//100)
        assert np.array_equal(m.restore(y,b'x'*32,s),x)
        r=m.detect(y,b'x'*32,s)
        assert all(v in [-1,claim] for v in r['bits'])
        with pytest.raises(ValueError,match='Original'):m.detect(y,b'x'*32,s,x)


def test_gahsw_matches_legacy_single_block_payload_and_restoration():
    ad=legacy('three_adapted_methods_v4');x=np.random.default_rng(4).integers(-30,31,(5,200)).astype(float)
    payload=np.packbits(ad.PAYLOAD).tobytes();m=Method('GAHSW',params(200),view(x,domain='sst'),8)
    y,side,diag=m.embed(x,b'x'*32,payload)
    old,ss,aux,dd=ad.gahsw_embed(x,b'x'*32,dict(payload_bits=64,method='GAHSW-OISST-adapted'),1.,m.context+'/SST-real-time-pairs')
    assert np.array_equal(y,old) and side['blocks'][0]['salt']==ss['salt']
    assert diag['blocks'][0]['ga']==dd['ga']
    assert m.detect(y,b'x'*32,side)['bits']==ad.gahsw_detect(old,b'x'*32,ss,aux)['bits']
    assert np.array_equal(m.restore(y,b'x'*32,side),x)


def test_scpw_uses_supplied_message_and_restores_legacy_global():
    ad=legacy('three_adapted_methods_v4');old=ad.PAYLOAD.copy()
    x=np.random.default_rng(6).normal(100,50,(1200,3)).round()
    m=Method('SCPW',params(3),view(x),8)
    a,sa,_=m.embed(x,b'x'*32,b'\x00'*8);b,sb,_=m.embed(x,b'x'*32,b'\xff'*8)
    assert np.array_equal(ad.PAYLOAD,old) and not np.array_equal(a,b)
    for y,s,bit in [(a,sa,0),(b,sb,1)]:
        r=m.detect(np.rint(y),b'x'*32,s)
        assert r['bits']==[bit]*64
        assert 'payload' not in str(s).replace('payload_bits','')


def test_pkf_is_presence_only_and_proposal_obeys_amplitude():
    x=np.random.default_rng(7).integers(-10000,10000,(2000,3)).astype(float)
    m=Method('PKF',params(3),view(x),8);y,s,d=m.embed(x,b'x'*32,b'a'*8)
    assert abs(y-x).max()<=1+1e-12 and s=={} and m.information_bits==0
    assert m.detect(np.rint(y),b'x'*32,s)['valid']


def test_six_dataset_interfaces_reuse_parent_keys_masks_and_exclude_private_targets():
    cfg=build_config()
    for e in cfg['datasets']:
        data=load_dataset(e);mask=panel.row_mask(data,'validation');v=panel.method_view(data,mask)
        assert v.raw is None and set(v.config)=={'id','domain','kind'}
        assert set(v.metadata)<= {'row_ids','column_ids','entity','time_hours'}
        assert np.array_equal(v.values,data.values[mask])
        if e['id']=='D08':assert 'time_hours' not in v.metadata
        parent=panel.parent(e);mod=panel.old if e['parent_kind']=='common' else panel.expanded
        a=panel.instance(e,'validation',1);b=mod.instance(parent,e['id'],'validation',1)
        assert a[:3]==b
        for p in e['methods']:assert Method(p['name'],p['parameters'],v,8).name in NAMES
