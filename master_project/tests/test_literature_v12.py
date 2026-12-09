import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/rp1'))
from watermark import literature_v12 as m


def test_nshgw_single_bin_moves_and_exact_inverse_with_negative_zero():
    q=np.tile(np.array([-20,-8,-8,-8,0,8,8,8,20]),8).reshape(1,-1)
    groups=np.arange(q.size)%2
    for bits in (np.array([0,1]),np.array([1,0])):
        z,side,diag=m.nshgw_embed(q,groups,bits)
        assert diag['eligible_groups']==2
        assert np.max(abs(z-q))<=1
        assert m.nshgw_decode(z,groups,side,2)['bits']==bits.tolist()
        np.testing.assert_array_equal(m.nshgw_decode(z,groups,side,2,restore=True),q)
        for g,p in side['params'].items():
            moved=(z.ravel()!=q.ravel())&(groups==int(g))
            assert np.all(abs(q.ravel()[moved]-side['predictor'])==p['peak'])


def test_nshgw_left_right_gap_zero_and_no_capacity():
    assert m.nshgw_parameters(np.array([3,3,3,8]),0,-10,10)['step']==-1
    assert m.nshgw_parameters(np.array([0,0,0,8]),0,-10,10)['step']==1
    assert m.nshgw_parameters(np.array([0,1,2]),0,0,2) is None
    q=np.zeros((1,8),int);g=np.zeros(8,int)
    z,s,d=m.nshgw_embed(q,g,np.array([1]))
    assert d['eligible_groups']==0
    assert m.nshgw_decode(z,g,s,1)['bits']==[-1]


def test_semantic_intersection_and_integer_thresholds():
    assert m.intersect_intervals([[0,3],[6,10]],[[2,8]])==[[2,3],[6,8]]
    assert m.intersect_intervals([[0,1]],[[2,3]])==[]
    q=np.array([[100,101,102]])
    lo,hi=m.relation_bounds(q,[(np.array([[100.5,100.5,102]]),False)],5)
    assert hi[0,0]==100 and lo[0,1]==101 and hi[0,2]==102


def test_ontology_rotates_histogram_and_respects_bounds():
    q=np.full((1,200),1000,int);groups=np.arange(200)%2
    lo,hi=q-3,q+3
    p=dict(circle_ticks=5001,rotation_ticks=1,max_iterations=20)
    z,s,d=m.ontology_embed(q,groups,np.array([0,1]),lo,hi,p)
    assert m.ontology_decode(z,groups,s,2)['bits']==[0,1]
    assert np.all((z>=lo)&(z<=hi)) and d['constraint_violations']==0
    z,s,d=m.ontology_embed(q,groups,np.array([0,1]),q,q,p)
    np.testing.assert_array_equal(z,q)


def test_cp_uses_labels_and_frozen_discretization():
    labels=np.tile([0,1],32)
    x=np.column_stack([labels,np.tile([0,0,1,1],16)])
    cp=m.classification_potential(x,labels,[[.5],[.5]])
    np.testing.assert_allclose(cp,[100,0],atol=1e-12)


def test_medical_message_inverse_and_original_equivalent_aux():
    x=np.random.default_rng(11).integers(1000,2000,(20,60))*.01
    p=dict(information_bits=4,max_frames=40,beta_scale=1.)
    fit=dict(selected_features=[1,2,3],beta=[.002]*30)
    bits=np.array([0,1,1,0]);key=b'test medical'
    y,side,aux,diag=m.medical_embed(x,key,bits,p,fit,.01)
    np.testing.assert_array_equal(m.medical_decode(y,key,p,side,aux,restore=True),np.rint(x/.01).astype(int))
    assert m.medical_decode(y,key,p,side,aux)['bits']==bits.tolist()
    np.testing.assert_allclose(aux['eta']/aux['beta']-5,x[aux['rows'],aux['times']],atol=1e-12)


def test_sion_rank_search_preserves_bound_and_rolls_back_failure():
    p=dict(group_length=8,confidence=.9,vfalse=.2,vtrue=.3,bound_C=.1,
           valid_min_C=-3.,valid_max_C=40.,search_iterations=32)
    x=np.array([10,10,10,10,10,10,10.01,10.01])
    for bit in (0,1):
        y,ok=m.sion_group_developed(x,bit,p,.01)
        assert np.max(abs(x-y))<=.1000001
        assert int(m.sion_mark(y,p))==bit if ok else np.array_equal(y,x)
    y,ok=m.sion_group_developed(x,1,dict(p,bound_C=0),.01)
    assert not ok
    np.testing.assert_array_equal(y,x)


def test_neural_physical_budget_mask_and_native_roundtrip_cuda():
    import torch
    from watermark.neural_v12 import PhysicsNet,EnergyNet,FIXED_BITS,spectrum,native,energy_bounded
    if not torch.cuda.is_available():pytest.skip('CUDA required; no CPU neural fallback')
    device='cuda:0';torch.manual_seed(18)
    x=torch.randn(8,1,8,8,device=device)+20
    mask=torch.ones_like(x);mask[:,:,:,0]=0
    net=PhysicsNet().to(device)
    fixed=torch.tensor(FIXED_BITS,dtype=torch.float32,device=device).expand(8,-1)
    z=x/10;raw=net.encode(z,mask,fixed,torch.tensor(10.,device=device),.1)
    assert ((raw-z)*(1-mask)).abs().max()==0
    assert float(((raw-z)*10).abs().max())<=.100001
    time=torch.round((torch.randn(8,30,device=device)+20)/.01)*.01
    freq=spectrum(time);mean=freq.mean(0,keepdim=True);std=freq.std(0,keepdim=True).clamp_min(.01)
    enet=EnergyNet().to(device);bits=torch.randint(0,2,(8,16),device=device).float()
    marked,y,_=energy_bounded(enet,(freq-mean)/std,time,bits,mean,std,.05,True)
    assert float(abs(y-time).max())<=.05001
    loss=marked.square().mean();loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in enet.parameters() if p.grad is not None)
    torch.testing.assert_close(y/.01,torch.round(y/.01),atol=.0005,rtol=0)


def test_native_spatial_tiles_do_not_overlap_or_reorder_cells():
    from watermark.neural_v12 import patch_layout
    indices=np.array([i*24+j for i in range(16) for j in range(24) if (i+j)%7])
    grids=patch_layout(indices,24);valid=grids[grids>=0]
    assert len(valid)==len(np.unique(valid))
    assert set(valid)==set(range(len(indices)))
    for grid in grids:
        rows,cols=np.where(grid>=0);idx=indices[grid[rows,cols]]
        np.testing.assert_array_equal(idx//24%8,rows)
        np.testing.assert_array_equal(idx%24%8,cols)


def test_exact_native_threshold_prevents_point_state_changes():
    from repair_panel_runtime_v12 import exact_first_high,plain
    scale=float(np.float32(.01));ticks=np.array([1000,2000,3000])
    thresholds=ticks*scale
    cut=exact_first_high(np.floor(thresholds/scale)+1,lambda q:q*scale>thresholds)
    np.testing.assert_array_equal(cut,ticks+1)
    mmm=ticks*scale-1
    hot=exact_first_high(np.ceil((mmm+1)/scale),lambda q:q*scale-mmm>=1)
    assert np.all(hot*scale-mmm>=1) and not np.any((hot-1)*scale-mmm>=1)
    assert isinstance(plain({'n':np.int64(3)})['n'],int)
