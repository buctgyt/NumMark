import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('use_cases',ROOT/'scripts/rp1/evaluate_use_cases_v3.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def req(*fields,operator='all_zero'):
    return dict(fields=list(fields),operator=operator)


def test_missing_measurement_is_not_a_pass():
    assert m.judge({'daily':0},req('daily','weekly'))==('insufficient','','weekly')
    assert m.judge({'daily':'nan'},req('daily'))[0]=='insufficient'


def test_known_failure_retains_missing_evidence():
    status,failed,missing=m.judge({'events':2},req('events','timing'))
    assert status=='not_met' and 'events=2' in failed and missing=='timing'


def test_structure_preservation_does_not_imply_timing_preservation():
    values=dict(new=0,lost=0,split=0,merged=0,boundary=1)
    assert m.judge(values,req('new','lost','split','merged'))[0]=='met'
    assert m.judge(values,req('new','lost','split','merged','boundary'))[0]=='not_met'


def test_risk_thresholds_are_separate_requirements():
    values=dict(ge4=1,ge8=0,daily=1)
    assert m.judge(values,req('ge8'))[0]=='met'
    assert m.judge(values,req('ge4'))[0]=='not_met'
    assert m.judge(values,req('daily'))[0]=='not_met'


def test_failed_detection_cannot_pass_on_zero_scientific_change():
    assert m.judge({'change':0},req('change'),False)[0]=='not_met'
    assert m.judge({'change':0},req('change'),None)[0]=='insufficient'


def test_negative_task_delta_is_not_output_identity():
    values=dict(delta=-0.00001,output=0.001)
    assert m.judge(values,req('delta',operator='nonpositive'))[0]=='met'
    assert m.judge(values,req('output'))[0]=='not_met'


def test_zero_failure_precision_is_minimum_fixed_sample_design():
    for target,expected in [(.05,59),(.01,299)]:
        n=m.zero_failure_n(target)
        assert n==expected
        assert m.upper95(0,n)<=target<m.upper95(0,n-1)
    assert m.upper95(0,30)==pytest.approx(.09503385285530411)
    assert m.upper95(2,30)>m.upper95(0,30)


def test_invalid_binomial_design_fails():
    with pytest.raises(ValueError):m.zero_failure_n(0)
    with pytest.raises(ValueError):m.upper95(2,1)
