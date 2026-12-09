"""Boundary and coupling tests, including failures missed by pointwise checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rp1"))
import daily_mhw_dhw_v1 as s
from constraints import EventConstraints


def build(x, tasks=("dhw",), tropical=True):
    return EventConstraints(x, .01, np.full(x.shape, 11), np.zeros(x.shape), np.full(x.shape, 5.),
                            np.zeros(x.shape[1]), np.full(x.shape[1], tropical), tasks)


class ConstraintsTests(unittest.TestCase):
    def test_strict_uncertainty_and_unknown(self):
        x = np.full((100, 1), 200, np.int16)
        c = build(x, ())
        c.err_ticks[0] = -999
        p = x.copy(); p[:3, 0] = [201, 211, 210]
        y, _ = c.apply(p, "window")
        self.assertEqual(list(y[:3, 0]), [200, 200, 210])

    def test_joint_windows_cannot_accept_individually_safe_changes_together(self):
        x = np.zeros((84, 1), np.int16)
        x[:14] = 200; x[13] = 198  # sum 27.98, just below 4 C-weeks
        p = x.copy(); p[0:2] += 1
        c = build(x)
        y, log = c.apply(p, "window")
        self.assertEqual(log["accepted_changes"], 1)
        self.assertEqual(log["rejected_coupled_windows"], 1)
        self.assertEqual(s.dhw_metrics(x*.01, np.zeros(1))[1][-1, 0] >= 4,
                         s.dhw_metrics(y*.01, np.zeros(1))[1][-1, 0] >= 4)
        self.assertTrue(s.dhw_metrics(p*.01, np.zeros(1))[1][-1, 0] >= 4)

    def test_directional_window_can_use_capacity_lost_by_symmetric_bound(self):
        x = np.zeros((84, 1), np.int16); x[:14] = 200  # exactly at lower bin edge
        p = x.copy(); p[0] += 1
        c = build(x)
        local, _ = c.apply(p, "local")
        window, _ = c.apply(p, "window")
        self.assertEqual(local[0, 0], 200)
        self.assertEqual(window[0, 0], 201)

    def test_mhw_duration_crossing_and_category(self):
        x = np.full((100, 1), 499, np.int16); x[10:15] = 501
        c = build(x, ("mhw",))
        p = x.copy(); p[12] = 500  # breaks the only 5-day event
        y, _ = c.apply(p, "window")
        np.testing.assert_array_equal(y, x)
        dates = np.arange(np.datetime64("2014-01-01"), np.datetime64("2014-04-11"))
        mean = np.zeros((366, 1)); threshold = np.full((366, 1), 5.)
        self.assertEqual(s.mhw_events(dates, x*.01, mean, threshold)[0].sum(), 5)
        self.assertEqual(s.mhw_events(dates, p*.01, mean, threshold)[0].sum(), 0)

    def test_task_switch_and_non_tropical_scope(self):
        x = np.zeros((84, 1), np.int16); x[:14] = 200
        p = x.copy(); p[0] -= 1
        self.assertEqual(build(x).apply(p, "window")[0][0, 0], 200)
        self.assertEqual(build(x, ()).apply(p, "window")[0][0, 0], 199)
        self.assertEqual(build(x, tropical=False).apply(p, "window")[0][0, 0], 199)

    def test_future_windows_checked(self):
        x = np.zeros((100, 1), np.int16); x[20:34] = 200; x[33] = 199
        p = x.copy(); p[20] += 1
        y, _ = build(x).apply(p, "window")
        self.assertEqual(y[20, 0], 200)  # affected endpoint lies well after changed day


if __name__ == "__main__":
    unittest.main()
