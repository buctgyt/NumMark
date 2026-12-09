import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts/rp1'))
from watermark.benchmark.common import Incompatible,legacy
from watermark.benchmark.coverage4_methods import Method,contiguous_windows,state_intervals,medical_fit,sequence_blocks
from watermark.benchmark.datasets import Dataset,load_dataset
from watermark.benchmark import method_extension2 as panel
from watermark import literature_v11 as wave
from method_extension_v2 import build_config


def view(x,did='test',domain='general',**metadata):
    return Dataset(dict(id=did,domain=domain),np.asarray(x,float),
        dict(row_ids=np.arange(len(x)).astype(str),column_ids=np.arange(np.shape(x)[1]).astype(str),**metadata),Path('source'),'',{})


def params(p,budget=1):
    return dict(quantum=1.,budget_ticks=budget,bounds_ticks=[[-10**9,10**9]]*p,window_length=8,
        information_bits=64,coefficient_frame=4,ratio=1.001,reference_base=1.,max_cells=2**31)


def test_contiguous_windows_skip_gaps_without_overlapping_or_inventing_time():
    times=np.array([0,1,2,3,5,6,7,8,9,11])
    assert contiguous_windows(np.arange(len(times)),times,4).tolist()==[[0,1,2,3],[4,5,6,7]]
    with pytest.raises(ValueError,match='Duplicate'):contiguous_windows(np.arange(3),np.array([0,0,1]),2)


@pytest.mark.parametrize('name',['RCV','Dataset-DWT'])
def test_unordered_tables_and_materialized_lags_are_not_treated_as_series(name):
    with pytest.raises(Incompatible,match='Real ordered raw sequence'):
        Method(name,params(6),view(np.ones((40,6))),8)


def test_real_windows_never_cross_entity_or_timestamp_gap_and_target_only_one_field():
    times=np.tile(np.r_[np.arange(16),np.arange(20,36)],2);entities=np.repeat(['a','b'],32)
    data=view(np.arange(64*3).reshape(64,3),time_hours=times,entity=entities)
    for name in ['RCV','Dataset-DWT']:
        blocks=sequence_blocks(data,name,8)
        for _,ix in blocks:
            for window in ix.reshape(-1,8):
                rows=window//3
                assert len(set(entities[rows]))==1 and np.all(np.diff(times[rows])==1)
                assert len(set(window%3))==1
    m=Method('RCV',params(3),data,8);y,side,diag=m.embed(data.values,b'x'*32,b'a'*8)
    assert np.array_equal(y[:,1:],data.values[:,1:])


def test_rcv_regression_compensation_preserves_population_moments_before_projection():
    ad=legacy('expanded_methods_v4');rr=np.random.default_rng(13)
    ref=rr.normal(size=32);target=2*ref+rr.normal(size=32)
    z,diag=ad.rcv_generate_group(target,ref,b'x'*32,'unit-control',1)
    cov=lambda a:np.mean((a-a.mean())*(ref-ref.mean()))
    assert diag['success'] and ad.group_bit(z,b'x'*32)==1
    assert np.isclose(z.mean(),target.mean(),atol=1e-12)
    assert np.isclose(z.var(),target.var(),atol=1e-12) and np.isclose(cov(z),cov(target),atol=1e-12)


def test_dwt_known_signal_decodes_with_real_sign_and_declared_frames():
    p=params(800);p.update(ratio=1.01)
    x=np.random.default_rng(2).normal(0,100,(800,8));bits=np.unpackbits(np.frombuffer(b'a'*8,np.uint8))
    y,_,_,diag=wave.dwt_embed(x,b'x'*32,bits,p)
    assert wave.dwt_decode(y,b'x'*32,p)['bits']==bits.tolist()
    assert np.any(y<0) and diag['embedded_coefficients']==3200


def test_relation_intersection_preserves_zero_sign_and_scientific_state_at_boundary():
    q=np.array([[-2,-1,0,1,2],[3,2,0,-2,5]])
    bounds=[[-100,100]]*5;cuts=np.full((*q.shape,1),2)
    lo,hi=state_intervals(q,bounds,3,cuts)
    assert np.all(lo<=q) and np.all(q<=hi)
    for z in [lo,hi]:
        assert np.array_equal(np.sign(z),np.sign(q))
        assert np.array_equal(z>=2,q>=2)
    assert np.all(lo[q==0]==0) and np.all(hi[q==0]==0)


def test_ontology_saved_states_and_detector_have_no_original_or_labels():
    x=np.random.default_rng(3).integers(-50,51,(1500,3)).astype(float)
    data=view(x);m=Method('Ontology-guided',params(3),data,8)
    y,side,_=m.embed(x,b'x'*32,b'a'*8)
    assert m.audit_saved(x,y)['relation_violations']==0 and abs(y-x).max()<=1
    assert not any(k in str(side) for k in ['labels','expected_message'])
    with pytest.raises(ValueError,match='Original'):m.detect(y,b'x'*32,side,x)


def test_medical_carrier_map_is_bit_independent_and_side_recovers_original():
    x=np.random.default_rng(4).integers(80,151,(1500,3)).astype(float)
    fit=dict(selected_features=[0,1],beta=[.007]*3,offset=[1]*3)
    m=Method('Medical-CP',params(3),view(x,did='D01'),8,fit)
    a,sa,_=m.embed(x,b'x'*32,b'\x00'*8);b,sb,_=m.embed(x,b'x'*32,b'\xff'*8)
    assert sa==sb and sa['original_equivalent'] and len(sa['rows'])>100
    for y,s,bit in [(a,sa,0),(b,sb,1)]:
        y=np.clip(y,x-1,x+1)
        assert m.detect(y,b'x'*32,s)['bits']==[bit]*64
        assert np.array_equal(m.restore(y,b'x'*32,s),x)
    with pytest.raises(Incompatible,match='binary classification'):Method('Medical-CP',params(3),view(x),8,fit)


def test_medical_fit_freezes_edges_ig_and_fixed_pso_without_retaining_labels():
    rr=np.random.default_rng(8);x=rr.integers(0,100,(160,4));labels=(x[:,0]>50).astype(int)
    fit=medical_fit(x,labels,params(4))
    assert fit['PSO_particles']==16 and fit['PSO_iterations']==len(fit['history'])==24
    assert len(fit['edges'])==4 and 0 not in fit['selected_features']
    assert fit['development_rows']==160 and not fit['labels_available_at_embedding']
    assert 'labels' not in fit


def test_actual_interfaces_use_only_required_metadata_and_exact_scientific_comparators():
    cfg=build_config()
    for e in cfg['datasets']:
        data=load_dataset(e);mask=panel.row_mask(data,'validation')
        for name in ['RCV','Dataset-DWT','Ontology-guided','Medical-CP']:
            v=panel.method_view(data,mask,name)
            assert v.raw is None and 'labels' not in v.metadata and 'task' not in v.config
            if e['id']=='D08':assert 'time_hours' not in v.metadata
            if name=='Ontology-guided' and e['id']=='D04':
                with np.load(e['task']['reference_path']) as f:
                    _,_,doy=legacy('daily_mhw_dhw_v1').calendar(data.metadata['dates'])
                    threshold=f['threshold'][doy].T[mask];mmm=f['mmm'][mask,None]
                cuts=v.metadata['relation_cuts'];q=np.rint(v.values/e['coverage_quantum'])
                assert np.array_equal(q>=cuts[...,0],v.values>threshold)
                assert np.array_equal(q>=cuts[...,1],v.values-mmm>=1)
