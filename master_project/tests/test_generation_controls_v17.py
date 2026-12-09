"""Tests target coupling and interpretation, not model internals."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import generation_controls_v17 as c
import numpy as np

def test_independent_reference_does_not_imply_watermark_damage():
    u=np.array([0.,1.,2.]);m=u.copy();ref=np.array([1.,2.,4.])
    um=c.s.distances(u,m)['W1'];uu=c.s.distances(u,ref)['W1'];mu=c.s.distances(ref,m)['W1']
    assert um==0 and uu>0 and mu-uu==0
    assert um-uu<0  # This unmatched-coupling subtraction is NOT our estimand.

def test_signed_difference_identity_not_extra_effect_evidence():
    u=np.array([0.,1.,2.]);m=np.array([1.,2.,4.]);ref=np.array([-2.,0.,8.])
    uu=c.s.distances(u,ref)['mean_change'];mu=c.s.distances(ref,m)['mean_change']
    np.testing.assert_allclose(uu+mu,c.s.distances(u,m)['mean_change'])

def test_native_rows_and_joint_quarter_are_not_new_trials():
    n=128
    iu=np.arange(32);ic=np.arange(64,96)
    u=np.tile(np.arange(n)[:,None],(1,len(c.s.METRICS))).astype(float);m=u+1;ref=u[::-1]
    result=c.subcomparisons(u,m,ref,iu,ic,2)
    assert result['full']['rows']==128 and result['quarter']['rows']==32
    assert result['full']['metrics']['MHW_days']['UU_independent']['W1']==0
    assert result['quarter']['metrics']['MHW_days']['UU_independent']['W1']>0

def test_non_tropical_dhw_not_scored_as_zero():
    u=np.zeros((512,len(c.s.METRICS)))
    r=c.subcomparisons(u,u,u,np.arange(128),np.arange(128),0)
    assert set(r['full']['metrics'])=={'MHW_days'}

def test_control_domains_independent_of_old_keys_and_each_other():
    r=dict(method='MUSE',site=0,setting='m2',index=0)
    assert c.domain(r).startswith('RP1-v17/')
    a=c.rng(c.domain(r)+'/independent-unmarked').random(10)
    b=c.rng(c.domain(dict(r,index=1))+'/independent-unmarked').random(10)
    assert not np.array_equal(a,b)
    np.testing.assert_array_equal(a,c.rng(c.domain(r)+'/independent-unmarked').random(10))
