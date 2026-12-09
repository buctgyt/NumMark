"""Guard against false applicability conclusions and temporal boundary mistakes."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import run_presence_validation_v4 as v


class PresenceTests(unittest.TestCase):
    def test_strict_error_limit_uses_native_ticks(self):
        original = np.array([[2000, 2000, 2000]], np.int16)
        err = np.array([[2, 0, -999]], np.int16)
        self.assertTrue(v.constraints(original, original, err)['input_constraints_met'])
        self.assertTrue(v.constraints(original, original+np.array([[1, 0, 0]]), err)['input_constraints_met'])
        self.assertFalse(v.constraints(original, original+np.array([[2, 0, 0]]), err)['input_constraints_met'])
        self.assertFalse(v.constraints(original, original+np.array([[0, 0, 1]]), err)['input_constraints_met'])

    def test_key_domains_and_repeats_are_distinct(self):
        keys = [v.key_for(b'x'*32, d, i) for d in ('embed', 'paired_wrong', 'fixed_null') for i in range(59)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotEqual(keys[0], v.previous.derive(b'x'*32, 'embed/000'))

    def test_no_failure_does_not_mean_zero_risk(self):
        self.assertLess(v.bounds(0, 59)['failure_upper95'], .05)
        self.assertGreater(v.bounds(0, 58)['failure_upper95'], .05)
        self.assertGreater(v.bounds(1, 59)['failure_upper95'], .05)
        self.assertEqual(v.bounds(59, 59)['failure_upper95'], 1)
        with self.assertRaises(ValueError):
            v.bounds(0, 0)

    def test_tabular_requires_original_even_when_score_would_be_computable(self):
        with self.assertRaises(ValueError):
            v.decode({'method': 'TabularMark'}, np.ones((2, 2), np.int16), b'x'*32,
                     np.array(['2022-01-01', '2022-01-02'], dtype='datetime64[D]'), {}, .01)

    def test_ak_public_detector_matches_prepared_statistic_without_original(self):
        p = dict(method='AK', gamma=7, xi=1, detection_threshold=4.)
        d = np.arange('2022-01-01', '2022-02-01', dtype='datetime64[D]')
        c = {'indices': np.arange(100)}
        a = np.full((len(d), 100), 2000, np.int16)
        key = b'x'*32; cfg = v.water.akcfg(p, c, int((d[0]-np.datetime64('1982-01-01')).astype(int)))
        mat = np.ascontiguousarray(a.T); state = v.water.AK().prepare(mat, key, cfg)
        y, _ = v.water.AK().embed_prepared(mat, state, cfg)
        z = v.decode(p, y.T, key, d, c, .01)
        legacy = v.water.ak_score(y, state, p)
        self.assertEqual(z['score'], legacy['score']); self.assertTrue(z['accepted'])

    def test_scientific_equality_does_not_override_failed_detection(self):
        req = dict(operator='all_zero', fields=['DHW_ge4_changes', 'DHW_ge8_changes'])
        r = dict(DHW_ge4_changes=0, DHW_ge8_changes=0)
        self.assertEqual(v.use.judge(r, req, False)[0], 'not_met')
        del r['DHW_ge8_changes']
        self.assertEqual(v.use.judge(r, req, True)[0], 'insufficient')

    def test_cross_year_event_and_rolling_context_are_retained(self):
        dates = np.arange('2021-01-01', '2024-01-01', dtype='datetime64[D]')
        ev = (dates >= np.datetime64('2022-01-01')) & (dates <= np.datetime64('2022-12-31'))
        x = np.full((len(dates), 1), 8.)
        warm = (dates >= np.datetime64('2021-12-29')) & (dates <= np.datetime64('2022-01-02'))
        x[warm] = 10.01
        mean = np.full((366, 1), 9.); threshold = np.full((366, 1), 10.)
        om, oc, events = v.science.mhw_events(dates, x, mean, threshold)
        hs, od, ol, ol7 = v.science.dhw_metrics(x, np.array([9.]))
        s = dict(dates=dates, ev=ev, trop=np.array([True]), x=x, scale=.01,
                 climatology=dict(seasonal=mean, threshold=threshold), mmm=np.array([9.]),
                 ref=dict(membership=om, category=oc, dhw=od, level=ol, level7=ol7), events=events)
        original = np.rint(x[ev]/.01).astype(np.int16)
        self.assertEqual(v.evaluate_science(s, original)['MHW_changes'], 0)
        candidate = original.copy(); candidate[0] = 999
        result = v.evaluate_science(s, candidate)
        self.assertEqual(result['MHW_losses'], 2)
        self.assertEqual(result['MHW_context_changes'], 3)
        self.assertEqual(result['disappeared'], 1)
        self.assertEqual(result['excluded_original'], 0)
        self.assertGreater(result['DHW_max_abs_C_weeks'], 0)


if __name__ == '__main__':
    unittest.main()
