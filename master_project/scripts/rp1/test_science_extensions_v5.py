import unittest
import numpy as np
from science_extensions_v5 import sustained_dmi,temporal_diagnostics


class Science(unittest.TestCase):
    def test_duration_confirmation_and_no_gap_bridge(self):
        x=np.r_[0.,np.repeat(.4,7),0.,np.repeat(.5,8),0.,np.repeat(-.4,9),0.]
        labels,confirmed,events=sustained_dmi(x)
        self.assertEqual(len(events),2)
        self.assertEqual(np.count_nonzero(labels),17)
        self.assertEqual(np.count_nonzero(confirmed),3)
        self.assertEqual(events[0]['confirmed_at'],16)
        self.assertEqual(events[1]['duration'],9)
        self.assertFalse(any(r['left_censored'] or r['right_censored'] for r in events))

    def test_spectrum_known_period_and_boundaries(self):
        t=np.arange(416);x=np.sin(2*np.pi*t/4)
        r=temporal_diagnostics(x)
        self.assertAlmostEqual(r['2_to_8_weeks'],1.)
        self.assertAlmostEqual(r['lag_4'],1.)
        l,c,e=sustained_dmi(np.repeat(.8,8));self.assertTrue(e[0]['left_censored'] and e[0]['right_censored'])
        self.assertEqual(c.sum(),1)


if __name__=='__main__':unittest.main()
