import unittest
import numpy as np
from scipy.fft import dctn
from watermark.benchmark import classic_numeric_v1 as c


class ClassicTests(unittest.TestCase):
    def test_li_blind_decode_and_negative_controls(self):
        rng=np.random.default_rng(9);x=rng.integers(-10000,10000,(4096,10)).astype(float)
        ids=np.array([f'row-{i}' for i in range(len(x))]);key=b'example-key';payload=bytes.fromhex('56a90ff06ca3d219')
        expected=np.unpackbits(np.frombuffer(payload,np.uint8))
        for variant in ['T','M']:
            method=c.LiFingerprint(ids,variant);marked,side,_=method.embed(x,key,payload)
            self.assertTrue(np.array_equal(method.detect(marked,key,side)['bits'],expected))
            self.assertLess(np.mean(np.array(method.detect(x,key,side)['bits'])==expected),.8)
            self.assertLess(np.mean(np.array(method.detect(marked,b'wrong',side)['bits'])==expected),.8)
            keep=rng.permutation(len(x))[:3072]
            self.assertTrue(np.array_equal(c.LiFingerprint(ids[keep],variant).detect(marked[keep],key,side)['bits'],expected))
            self.assertLessEqual(abs(marked-x).max(),1)
            if variant=='M':
                self.assertTrue(np.array_equal(c.LiFingerprint(ids,variant).detect(marked[:,::-1],key,side)['bits'],expected))

    def test_published_dct_example(self):
        # PAJES2018 Tables2/4: independent numerical check of DCT orientation.
        x=np.array([[26,17,74,24,56,66,76,45,13,5],
                    [59,51,98,25,1,51,22,23,14,62],[71,48,10,21,6,39,75,42,6,7],
                    [15,13,14,26,65,31,53,40,13,42],[88,15,18,24,11,2,23,23,22,78]],float)
        first=dctn(x,norm='ortho')[0]
        np.testing.assert_allclose(first,[247,18,5,38,13,-32,44,1,31,14],atol=1.)

    def test_zero_does_not_confuse_authentication_with_content(self):
        x=np.random.default_rng(8).integers(1,100,(64,10)).astype(float);ids=np.arange(len(x)).astype(str)
        columns=list(map(str,range(10)));key=b'key';before=x.copy()
        for name in [c.BC,c.DCT]:
            cert=c.register(name,x,ids,key,columns,np.ones(10));expected=cert['certificate_sha256']
            self.assertTrue(c.verify(x,ids,key,cert,expected,columns)['accepted'])
            self.assertTrue(c.verify(x[::-1],ids[::-1],key,cert,expected,columns)['accepted'])
            # Positive power-of-two scaling preserves both sign-feature mechanisms.
            self.assertTrue(c.verify(2*x,ids,key,cert,expected,columns)['accepted'])
            forged=dict(cert,registry='forged')
            self.assertFalse(c.verify(x,ids,key,forged,expected,columns)['accepted'])
        np.testing.assert_array_equal(x,before)

if __name__=='__main__':unittest.main()
