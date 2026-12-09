import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import generation_usefulness_v16 as s
import numpy as np


def ctx(tropical=False):
    return dict(scale=.01,mean=np.zeros(366),threshold=np.ones(366),mmm=0.,tropical=tropical)


def test_no_event_duration_stays_undefined():
    q=np.zeros((2,480),np.int16);values,curves,meta=s.science(q,0,ctx=ctx())
    assert np.isnan(values[:,s.METRICS.index('MHW_complete_mean_duration_days')]).all()
    assert meta['undefined_duration_sequences']==2
    assert s.describe(values[:,s.METRICS.index('MHW_complete_mean_duration_days')])['mean'] is None


def test_censored_duration_is_not_reported_complete():
    q=np.full((1,480),200,np.int16);values,curves,meta=s.science(q,0,ctx=ctx())
    assert values[0,s.METRICS.index('MHW_days')]==365
    assert meta['censored_events']==1 and meta['complete_events']==0
    assert np.isnan(values[0,s.METRICS.index('MHW_complete_mean_duration_days')])


def test_dhw_domain_and_full_window():
    q=np.full((1,480),200,np.int16)
    values,curves,_=s.science(q,2,ctx=ctx(True))
    assert values[0,s.METRICS.index('DHW_max_C_weeks')]==24.
    assert values[0,s.METRICS.index('DHW_ge8_days')]==365
    cold,non_trop,_=s.science(q,0,ctx=ctx(False))
    assert np.isnan(cold[0,s.METRICS.index('DHW_max_C_weeks')])
    assert 'DHW_ge4_probability' not in non_trop


def test_row_shuffle_is_distribution_invariant():
    u=np.array([0.,4.,9.,17.]);m=u[[2,0,3,1]]
    assert s.distances(u,m)==dict(mean_change=0.,W1=0.,KS=0.)


def test_timing_shift_can_escape_annual_distribution_check():
    u=np.zeros((2,480),np.int16);m=u.copy();u[:,100:110]=200;m[:,150:160]=200
    uv,uc,_=s.science(u,0,ctx=ctx());mv,mc,_=s.science(m,0,ctx=ctx());result=s.compare(uv,mv,uc,mc)
    assert result['distribution']['MHW_days']['W1']==0
    assert result['curve_changes']['MHW_probability']==20.
    assert result['required_tolerances']['MHW_distribution_days']==20.


def test_identity_zero_cannot_be_eligible_restricted_watermark():
    r=dict(method='TableMark',positive=True,original_registry_negative_family=True,restricted_positive_eligible=False,
        restricted_positive=False,restricted_negative_family=False)
    d=s.detection(r)
    assert not d['original16']['observed_gate']
    assert not d['restricted15']['eligible'] and not d['restricted15']['observed_gate']


def test_leap_year_normalizes_day_counts_but_not_duration():
    dates=np.arange(np.datetime64('2016-01-01')-np.timedelta64(84,'D'),np.datetime64('2017-01-01')+np.timedelta64(31,'D'))
    q=np.full((1,len(dates)),200,np.int16);values,_,meta=s.science(q,2,dates,2016,ctx(True))
    assert meta['score_days']==366
    assert values[0,s.METRICS.index('MHW_days')]==365
    assert values[0,s.METRICS.index('DHW_ge4_days')]==365
