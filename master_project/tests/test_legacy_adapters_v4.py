import numpy as np
import pytest
from watermark.benchmark.legacy_adapters_v4 import fit_representation,make_method
from watermark.benchmark.common import Incompatible

def test_upper_boundary_is_respected_before_and_after_watermark():
    meta={'_field_bounds':([0.],[100.])}
    r=fit_representation(np.array([[0.],[13.],[79.]]),['humidity'],[],[0],meta)
    clean=r.encode([[100.],[0.]])
    assert (r.decode(clean)<=100).all() and (r.decode(clean)>=0).all()
    y=r.project(clean+100,clean,10)
    assert (r.decode(y)<=100).all() and (abs(y-clean)<=10).all()
    np.testing.assert_array_equal(r.encode(r.decode(y)),y)

def test_native_integer_and_constant_budgets():
    r=fit_representation([[2.,5.],[3.,5.]],['count','constant'],[0],[],{'_field_bounds':([0.,0.],[3.,10.])})
    x=r.encode([[3.,5.]])
    np.testing.assert_array_equal(r.project(x+9,x,10),x)

def test_entity_boundaries_and_missing_hours_remain_separate():
    x=np.arange(48.).reshape(24,2);ids=np.arange(24);t=np.tile(np.arange(8),3)
    entities=np.repeat(['a','b','c'],8)
    m=make_method('Dataset-DWT',x,ids,['temperature','dewpoint'],'D10/v4/test',x,{'_entity':entities},sample_index=t)
    windows=m.method.blocks[0][1]//2
    assert len(windows)==3
    assert all(len(set(entities[w]))==1 for w in windows)
    t[-1]=99
    m=make_method('Dataset-DWT',x,ids,['temperature','dewpoint'],'D10/v4/test',x,{'_entity':entities},sample_index=t)
    assert len(m.method.blocks[0][1])==2

def test_single_scientific_variable_does_not_invent_reference():
    x=np.arange(16.).reshape(16,1)
    with pytest.raises(Incompatible,match='two distinct'):
        make_method('RCV',x,np.arange(16),['sst'],'D04/v4/test',x,{},sequence_length=8)
