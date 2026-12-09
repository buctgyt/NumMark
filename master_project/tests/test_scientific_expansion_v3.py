import numpy as np
import pytest
from watermark.benchmark.scientific_adapters_v3 import fit_representation, make_method
from scripts.rp1.scientific_expansion_v3 import support_indices

def test_adc_grid_is_preserved_without_invented_precision():
    rep=fit_representation(np.array([[0.,0.],[.1,.2]]),['I','II'],[],[],{'native_quantum':[.001,.001]})
    assert np.array_equal(rep.quantum,[.001,.001])
    x=rep.encode([[.05,.1]]); y=rep.project(x+99,x,10)
    np.testing.assert_array_equal(y-x,[[0,1]])
    np.testing.assert_allclose(rep.decode(y),[[.05,.101]])

def test_bad_adc_precision_is_rejected():
    with pytest.raises(ValueError):fit_representation([[1.],[2.]],['I'],[],[],{'native_quantum':0})

def test_grid_time_windows_never_cross_points():
    x=np.arange(2*16*8*5).reshape(-1,5).astype(float)
    names=['T','PS','U','V','MSL'];meta=dict(rcv_reference_field='PS',rcv_target_field='MSL')
    m=make_method('RCV',x,np.arange(len(x)),names,'D18/test',x,meta,sequence_length=8)
    _,indices=m.method.blocks[0]
    assert np.all(indices[:,0,:]%5==1) and np.all(indices[:,1,:]%5==4)
    rows=indices//5
    assert np.all(rows//8==rows[:,:,:1]//8)

def test_full_har_support_and_ptb_record_selection():
    a=dict(split=np.full(2947,3),row_ids=np.arange(2947),eligible=np.ones(2947,bool))
    assert len(support_indices('D14',a,'validation'))==2947
    ix=support_indices('D20',a,'validation')
    assert len(ix)==256 and np.array_equal(ix,support_indices('D20',a,'validation'))
    a['eligible'][ix[0]]=False
    assert ix[0] not in support_indices('D20',a,'validation')

def test_appliances_support_includes_history_rows_but_not_other_phases():
    a=dict(split=np.array([2]*8+[3]*12),eligible=np.array([False]*13+[True]*7))
    np.testing.assert_array_equal(support_indices('D16',a,'validation'),np.arange(8,20))


def test_structured_physical_bounds_are_not_silently_ignored():
    from scripts.rp1.scientific_expansion_v3 import constraints
    ints,lo,hi=constraints({'constraints':{'bounds':{'temperature':[0,None],'pressure':[0,120000]}}},['temperature','wind','pressure'])
    np.testing.assert_array_equal(lo,[0,-np.inf,0])
    np.testing.assert_array_equal(hi,[np.inf,np.inf,120000])


def test_legacy_free_text_constraints_are_supported():
    from scripts.rp1.scientific_expansion_v3 import constraints
    _,lo,hi=constraints({'constraints':'physical notes only'},['x'])
    assert np.isneginf(lo[0]) and np.isposinf(hi[0])
