import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import analyze_reconstruction_sensitivity_v6 as v


def test_zero_equality_and_failed_detection_are_not_relaxed():
    r=v.curve([0,1e-6,1e-5],[True,False,True],[0,1e-6,1e-5])
    assert [a['scientific_met'] for a in r]==[1,2,3]
    assert [a['joint_met'] for a in r]==[1,1,2]


def test_exact_boundary_and_previous_float():
    r=v.curve([1e-5],[True],[np.nextafter(1e-5,0),1e-5])
    assert [a['joint_met'] for a in r]==[0,1]


def test_missing_or_nonfinite_values_never_pass():
    for values,gates in [([np.nan],[True]),([np.inf],[True]),([-1.],[True]),([0,1],[True])]:
        with pytest.raises(ValueError):v.curve(values,gates,[0])


def test_interval_does_not_certify_zero_failure():
    lo,hi=v.interval(30,30)
    assert 0<lo<1 and hi==1
    assert v.interval(0,30)[1]>0
    with pytest.raises(ValueError):v.interval(0,0)


def test_signed_changes_and_quantiles_remain_visible():
    r=v.distribution([-2.,0.,1.])
    assert r['negative']==r['zero']==r['positive']==1
    assert r['median']==0 and r['min']==-2 and r['max']==1
