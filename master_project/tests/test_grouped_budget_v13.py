import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import grouped_budget_v13 as g


def test_budget_requires_both_ceilings_and_completed_result():
    budget=dict(rms_C=.01,max_C=.05)
    assert not g.budget_pass(dict(status='runtime_failed'),budget)
    assert not g.budget_pass(dict(status='computed',input_RMS_C=.001,input_max_C=.06),budget)
    assert not g.budget_pass(dict(status='computed',input_RMS_C=.02,input_max_C=.03),budget)
    assert g.budget_pass(dict(status='computed',input_RMS_C=.01,input_max_C=.05),budget)


def test_all_methods_retained_with_honest_message_functions():
    pts=g.points()
    expected={r['method'] for r in g.core.rows(g.ROOT/'results/rp1_expanded_panel_v12/method_grouped_comparison.csv')}
    assert {p['method'] for p in pts}==expected
    assert len({p['id'] for p in pts})==len(pts)
    assert all(p['information_bits']==0 for p in pts if p['method'] in g.a9.PRESENCE)
    assert all(p.get('variable_payload') is False for p in pts if p['method']==g.a12.PHYSICS)
    assert all(p['information_bits']==64 for p in pts if p['method'] in {'QIM',g.a12.SION,'DatasetDWT-aligned-real-OISST-adapted'})


def test_weekly_reference_uses_actual_test_dates():
    import panel_adapters_v12 as old
    s=dict(branch='weekly',iso_weeks=np.array([1,20]),q=np.zeros((44219,2)),c=dict(time_ids=np.array([1670,1689])))
    g.adjust_references(s)
    actual=old._REFERENCES[('weekly',1670,2)][0][0][0]
    clim=np.load(g.core.POD/'representation.npz')['climatology_C']
    np.testing.assert_array_equal(actual,clim[[0,19]].T/.01)


def test_randomization_shared_between_methods_not_between_datasets():
    s=dict(root=b'demo key only',dataset='daily_2020')
    assert g.key_for(s,'embedding',0)!=g.key_for(s,'message',0)
    assert g.key_for(s,'embedding',0)!=g.key_for(dict(s,dataset='daily_2024'),'embedding',0)
    assert g.key_for(s,'embedding',0)!=g.key_for(s,'embedding',1)


def test_missing_uncertainty_is_not_a_known_constraint_failure():
    from report_grouped_budget_v13 import constraint_status
    row=dict(invalid_range=0,uncertainty_violations=0,missing_uncertainty_modified=1)
    assert constraint_status(row)=='insufficient'
    assert constraint_status(dict(row,uncertainty_violations=1))=='not_met'
    assert constraint_status(dict(row,invalid_range=1))=='not_met'
    assert constraint_status(dict(row,missing_uncertainty_modified=0))=='met'


def test_zero_watermark_exposes_flat_surface_collision_and_empty_buckets():
    from independent_branches_v13 import fingerprint,nc
    coords=dict(lon=np.array([0.,.25,0.]),lat=np.array([0.,0.,.25]))
    tri=np.array([[0,1,2]])
    a,count=fingerprint(np.full(3,10.),coords,tri,0.,1.)
    b,_=fingerprint(np.full(3,20.),coords,tri,0.,1.)
    assert np.count_nonzero(count)==1
    np.testing.assert_array_equal(a,b)
    assert abs(nc(a,b)-1.)<1e-14  # Different SST levels can share edge geometry.
    assert np.all(a[count==0]==1)  # Unobserved bins must not be hidden as evidence.
