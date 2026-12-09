import numpy as np
from scripts.rp1.zero_cluster_v1 import agreement,silhouette,matched_donors

def test_label_permutation_and_degenerate_partitions():
    assert agreement([0,0,1,1],[9,9,4,4])==dict(ari=1.,nmi=1.)
    assert agreement([0,0,0,0],[9,9,9,9])==dict(ari=1.,nmi=1.)
    assert abs(agreement([0,0,1,1],[0,1,0,1])['ari']+.5)<1e-14
    assert agreement([0,0,1,1],[0,1,0,1])['nmi']==0.

def test_silhouette_known_distances_and_singleton():
    x=np.array([[0.],[1.],[10.],[11.]])
    expected=np.mean([9.5/10.5,8.5/9.5,8.5/9.5,9.5/10.5])
    assert abs(silhouette(x,[0,0,1,1])-expected)<1e-12
    assert silhouette(x,[0,0,0,0]) is None
    assert silhouette(np.array([[0.],[2.],[4.]]),[0,1,1])==1/6

def test_length_match_donors_keep_field_and_no_mutation():
    x=np.array([[1.,100.],[2.,200.]]);other=np.array([[3.,400.],[4.,500.]])
    before=x.copy();y,idx=matched_donors(x,other,7)
    assert np.array_equal(x,before) and np.all(x!=y)
    for i in range(2):
        for j in range(2):
            assert y[i,j]==other[idx[i,j],j]
            assert len(format(x[i,j],'.17g'))==len(format(y[i,j],'.17g'))
    y2,idx2=matched_donors(x,other,7)
    assert np.array_equal(y,y2) and np.array_equal(idx,idx2)
