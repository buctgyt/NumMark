import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from watermark.benchmark.constraint_adapter import project_integer_fields
from watermark.benchmark.detection_protocol import freeze_threshold, summarize_validation, upper_binomial


def test_projection_preserves_feasibility_and_allows_negative_bills():
    x = np.array([[0., -10., 1.], [2., 5., 100.]])
    proposal = np.array([[-.9, -11.2, -3.], [50., 4.4, 99.2]])
    rules = {"paid": {"min": 0, "integer": True}, "limit": {"min": 0, "strict_min": True}}
    y, diag = project_integer_fields(x, proposal, ["paid", "bill", "limit"], rules, 1)
    np.testing.assert_array_equal(y, [[0, -11, 1], [3, 4, 99]])
    assert diag["proposed_edits_erased"] == 2
    assert not diag["extra_detector_original_access"]
    assert not np.shares_memory(x, y)


def test_projection_combines_global_and_column_bounds_and_is_idempotent():
    rng = np.random.default_rng(100)
    x = rng.integers(1, 101, (100, 3)).astype(float)
    p = x + rng.normal(0, 50, x.shape)
    rules = {"*": {"min": 0, "max": 100}, "b": {"min": .5, "strict_min": True}}
    y, _ = project_integer_fields(x, p, ["a", "b", "c"], rules, .7)
    np.testing.assert_array_equal(y, x)
    z, _ = project_integer_fields(x, p, ["a", "b", "c"], rules, 2)
    assert np.max(abs(z - x)) <= 2 and z.min() >= 0 and z.max() <= 100
    zz, _ = project_integer_fields(x, z, ["a", "b", "c"], rules, 2)
    np.testing.assert_array_equal(zz, z)


@pytest.mark.parametrize("x,p,rules,budget", [
    ([[0]], [[np.nan]], {}, 1), ([[.5]], [[1]], {}, 1),
    ([[0]], [[1]], {"a": {"min": 1}}, 1), ([[1]], [[1]], {}, -1),
])
def test_invalid_inputs_fail_without_silent_repair(x, p, rules, budget):
    with pytest.raises(ValueError):
        project_integer_fields(x, p, ["a"], rules, budget)


def test_calibration_threshold_does_not_depend_on_positive_or_validation():
    cal = [{"unmarked_control": {"score": 2.}, "null_trials": [{"score": 3.}],
            "positive": {"score": 1e9}, "validation": [{"score": 1e9}]}]
    threshold = freeze_threshold(cal)
    assert threshold > 3 and threshold == np.nextafter(3., np.inf)
    cal[0]["positive"]["score"] = -1e9
    assert freeze_threshold(cal) == threshold


def test_binomial_zero_failure_bound_and_family_counting():
    assert upper_binomial(0, 199) == pytest.approx(1 - .05 ** (1 / 199))
    assert upper_binomial(199, 199) == 1
    trials = [{"family": i, "input": src, "key_sha256": str(i), "score": 2. if i == 0 else 0., "claim_valid": True}
              for i in range(199) for src in ("marked", "unmarked")]
    summary = summarize_validation({"score": 5., "claim_valid": True}, {"score": 0., "claim_valid": True}, trials, 1.)
    assert summary["false_families"] == 1  # Not two independent false positives.
    assert summary["detection_checks_pass"]
    failed = summarize_validation({"score": 5., "claim_valid": False}, {"score": 0., "claim_valid": True}, trials, 1.)
    assert not failed["detection_checks_pass"]  # CRC / message validity still required.
    trials.pop()
    with pytest.raises(ValueError):
        summarize_validation({"score": 5., "claim_valid": True}, {"score": 0., "claim_valid": True}, trials, 1.)
