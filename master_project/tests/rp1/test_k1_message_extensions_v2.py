"""Synthetic mechanism checks; no task data, model fits, or seed repeats."""
import sys,unittest,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
from k1_message_extensions_v2 import METHODS,ZH,GO,HU,DC,embed,extract

class Extensions(unittest.TestCase):
    def test_profiles_and_native_outputs(self):
        rng=np.random.default_rng(183)
        x=rng.integers(2000,40000,(4096,6)).astype(float)
        ids=np.array([f'synthetic/{i}' for i in range(len(x))])
        sd=np.full(6,100.);key=hashlib.sha256(b'synthetic-key').digest();payload=b'12345678'
        for method,divisor in zip(METHODS,[1.5,4.5,1.5,7.5]):
            q=.01*sd/divisor
            changed,control,side,diag=embed(method,x,ids,key,payload,q,sd)
            self.assertTrue(np.all(abs(changed-x)<=.01*sd+1e-12))
            self.assertGreater(diag['selected_scalar_cells'],64)
            self.assertEqual(diag['original_information_bits'],64)
            native=extract(method,changed,ids,key,q,sd,side)
            bits=np.asarray(native['bits']);self.assertEqual(bits.shape,(64,))
            self.assertTrue(np.isin(bits,[-1,0,1]).all())
            if method in (ZH,GO):
                np.testing.assert_array_equal(bits,np.unpackbits(np.frombuffer(payload,np.uint8)))
            if method==HU:self.assertEqual(np.array(side['initial_centers']).shape,(4,6))
            if method==DC:self.assertEqual(side['groups'],256)
            # Receiver rebuilds positions from the received reordered relation.
            order=np.arange(len(x))[::-1]
            again=extract(method,changed[order],ids[order],key,q,sd,side)
            self.assertEqual(native['bits'],again['bits'])
    def test_duplicate_identity_rejected(self):
        for method in METHODS:
            with self.assertRaises(ValueError):
                embed(method,np.ones((4,2)),['x']*4,b'k',b'12345678',np.ones(2),np.ones(2))

if __name__=='__main__':unittest.main()
