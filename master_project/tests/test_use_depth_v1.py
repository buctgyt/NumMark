import numpy as np
from scripts.rp1.use_depth_v1 import event_compare,event_catalog,align,fit_clusters

def test_event_split_merge_and_censoring():
    a=np.array([0.,2,2,2,0]);b=np.array([0.,2,0,2,0])
    r=event_compare(a,b,1)['metrics'];assert r['splits']==1 and r['new']==0 and r['disappeared']==0
    r=event_compare(b,a,1)['metrics'];assert r['merges']==1
    assert event_catalog(np.array([2.,0,1,2]),1)==[
        dict(start=0,end=0,duration=1,peak=2.,peak_day=0,cumulative_mm=2.,excess_mm=1.,censored=True),
        dict(start=3,end=3,duration=1,peak=2.,peak_day=3,cumulative_mm=2.,excess_mm=1.,censored=True)]

def test_empty_and_exact_threshold():
    r=event_compare(np.ones(5),np.ones(5),1)['metrics'];assert r['before_events']==r['after_events']==0
    r=event_compare(np.ones(5),np.array([1,1,2,1,1]),1)['metrics'];assert r['new']==1 and r['membership_changed']==1

def test_partition_label_permutation():
    a=np.array([0,0,1,1,2,3,4]);b=np.array([3,3,4,4,1,2,0]);c,_=align(a,b);np.testing.assert_array_equal(a,c)

def test_paired_fit_no_input_change():
    z=np.array([[i*10.,j] for i in range(5) for j in range(3)])
    starts=np.array([[0,3,6,9,12]]*5);a=fit_clusters(z,starts);b=fit_clusters(z.copy(),starts)
    np.testing.assert_array_equal(a['labels'],b['labels']);np.testing.assert_array_equal(a['centers'],b['centers'])
