import unittest
import numpy as np
from scripts.rp1.ecg_credentials_v10 import registered_side, seed, old

class CredentialTests(unittest.TestCase):
    def test_registration_beta_comes_from_original(self):
        rng=np.random.default_rng(91);x=rng.normal(size=(1000,2));method=old.methods.ECGMetadata()
        key=seed('test','key');y,side,_=method.embed(x,key,b'abcd')
        np.testing.assert_array_equal(side['beta'],method.transform(x,key)[2])
        bad=seed('test','other-key');paired=registered_side(method,x,bad,side)
        np.testing.assert_array_equal(paired['beta'],method.transform(x,bad)[2])
        self.assertFalse(np.array_equal(side['beta'],paired['beta']))
        self.assertFalse(np.array_equal(paired['beta'],method.transform(y,bad)[2]))
        # Suspect values alone are not substituted for original registration statistics.
        self.assertNotEqual(method.detect(y,key,b'abcd',side)['score'],0.)

if __name__=='__main__':unittest.main()
