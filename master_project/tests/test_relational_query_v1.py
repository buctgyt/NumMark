import numpy as np
from scripts.rp1.relational_query_v1 import constraints,aggregate_delta,contrast

def test_negative_bills_and_real_constraints():
    x=np.zeros((2,13));x[:,0]=1;x[:,1:7]=-10
    assert not any(v for k,v in constraints(x,['a','b']).items() if k!='rows')
    x[0,7]=-1;x[1,0]=0;x[1,2]=.5
    c=constraints(x,['a','a']);assert (c['negative_payment_cells'],c['invalid_limit_rows'],c['fractional_cells'],c['duplicate_ids'])==(1,1,1,1)

def test_zero_empty_and_sign_relative_errors():
    d=aggregate_delta([0,None,-2],[1,3,-1]);assert d[0]['relative_abs'] is None and d[1]['delta'] is None and d[2]['relative_abs']==.5

def test_membership_changes_with_equal_counts():
    def output(ids):return dict(selections={'q':dict(ids=ids,aggregate=[1,3,3,0,0])},groups={},constraints={})
    c=contrast(output(['a']),output(['b']));assert c['selection_changes']==2 and c['aggregate_changed']==0
    q=contrast(output([]),output([]))['selections']['q'];assert q['jaccard']==1 and q['precision'] is None and q['recall'] is None
