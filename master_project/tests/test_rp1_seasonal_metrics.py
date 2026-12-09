"""Regression tests for RP1 complete-season aggregation."""
from datetime import date, timedelta
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rp1"))
import run_supplement_v1 as rp1  # noqa: E402


def sundays(start: date, stop: date):
    d = start + timedelta(days=(6 - start.weekday()) % 7)
    out = []
    while d < stop:
        out.append(d)
        d += timedelta(days=7)
    return out


def test_djf_assigns_december_to_following_winter_and_omits_partial_edges():
    dates = sundays(date(2013, 12, 1), date(2015, 4, 1))
    original = np.zeros(len(dates))
    candidate = np.zeros(len(dates))
    candidate[[d.year == 2014 and d.month in (1, 2) or d.year == 2013 and d.month == 12 for d in dates]] = 1.0
    result = rp1.seasonal_metrics(original, candidate, dates)
    djf = result["by_season"]["DJF"]["complete_seasons"]
    assert [r["season_year"] for r in djf] == [2014, 2015]
    assert all(r["weeks"] >= 12 for r in djf)
    assert [r["mae"] for r in djf] == [1.0, 0.0]
    assert result["complete_season_count"] == 5
    assert result["by_season"]["MAM"]["complete_seasons"][0]["mae"] == 0.0
    assert result["omitted_seasons"] == [{
        "season": "MAM", "season_year": 2015, "reason": "missing_expected_weeks",
        "expected_weeks": 14, "observed_weeks": 5,
        "missing_dates": [d.isoformat() for d in sundays(date(2015, 4, 1), date(2015, 6, 1))],
    }]


def test_missing_week_invalidates_entire_calendar_season():
    dates = sundays(date(2014, 3, 1), date(2014, 6, 1))
    missing = dates[len(dates) // 2]
    dates.remove(missing)
    assert {d.month for d in dates} == {3, 4, 5}
    result = rp1.seasonal_metrics(np.zeros(len(dates)), np.ones(len(dates)), dates)
    assert result["by_season"]["MAM"]["complete_seasons"] == []
    assert any(x["reason"] == "missing_expected_weeks" for x in result["omitted_seasons"])
    assert result["seasonal_anomaly_mae"] is None


def test_partial_first_month_does_not_count_as_complete_season():
    dates = sundays(date(2014, 3, 1), date(2014, 6, 1))[1:]
    assert {d.month for d in dates} == {3, 4, 5}
    result = rp1.seasonal_metrics(np.zeros(len(dates)), np.ones(len(dates)), dates)
    assert result["complete_season_count"] == 0
    assert result["omitted_seasons"][0]["missing_dates"] == ["2014-03-02"]


def test_seasonal_mae_is_absolute_difference_of_means_with_equal_season_weight():
    # Two complete MAM seasons. Within-season errors cancel in the first
    # season, while the second has a +2 mean shift.  The MAE is therefore 1,
    # not the mean absolute weekly error (which is larger).
    dates = sundays(date(2014, 3, 1), date(2014, 6, 1)) + sundays(date(2015, 3, 1), date(2015, 6, 1))
    original = np.zeros(len(dates))
    candidate = np.zeros(len(dates))
    n = len(sundays(date(2014, 3, 1), date(2014, 6, 1)))
    candidate[:n] = np.array([1.0, -1.0] * (n // 2) + ([0.0] if n % 2 else []))
    candidate[n:] = 2.0
    result = rp1.seasonal_metrics(original, candidate, dates)
    assert result["by_season"]["MAM"]["complete_seasons"][0]["mae"] == 0.0
    assert result["by_season"]["MAM"]["complete_seasons"][1]["mae"] == 2.0
    assert result["seasonal_anomaly_mae"] == 1.0
    assert result["seasonal_anomaly_mae"] < float(np.mean(np.abs(candidate)))


def test_non_sunday_input_is_rejected():
    dates = [date(2014, 3, 2), date(2014, 3, 9), date(2014, 3, 17)]
    with np.testing.assert_raises(ValueError):
        rp1.seasonal_metrics(np.zeros(3), np.zeros(3), dates)


def test_each_season_has_equal_weight_when_season_type_counts_differ():
    dates = sundays(date(2014, 1, 1), date(2016, 1, 1))
    candidate = np.array([7.0 if date(2014, 12, 1) <= d < date(2015, 3, 1) else 0.0 for d in dates])
    result = rp1.seasonal_metrics(np.zeros(len(dates)), candidate, dates)
    assert result["complete_season_count"] == 7
    assert result["seasonal_anomaly_mae"] == 1.0
    assert result["seasonal_anomaly_bias"] == 1.0
    assert result["by_season"]["DJF"]["mae"] == 7.0


def test_study_date_windows_have_expected_complete_season_counts():
    for start, stop, count in [(date(2014, 1, 5), date(2020, 12, 21), 27),
                               (date(2021, 1, 3), date(2021, 12, 27), 3)]:
        dates = sundays(start, stop)
        result = rp1.seasonal_metrics(np.zeros(len(dates)), np.zeros(len(dates)), dates)
        assert result["complete_season_count"] == count
        assert result["seasonal_anomaly_mae"] == 0.0


def test_nonfinite_observation_excludes_whole_season():
    dates = sundays(date(2014, 3, 1), date(2014, 6, 1))
    candidate = np.zeros(len(dates))
    candidate[3] = np.nan
    result = rp1.seasonal_metrics(np.zeros(len(dates)), candidate, dates)
    assert result["complete_season_count"] == 0
    assert result["omitted_seasons"][0]["reason"] == "nonfinite_paired_observations"
