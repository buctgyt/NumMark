import unittest
import numpy as np
from watermark.benchmark.li2005_numeric_v1 import Li2005,buyer_code

class Li2005Tests(unittest.TestCase):
    def test_blind_recipient_identification_and_row_subset(self):
        rng=np.random.default_rng(2005);x=rng.integers(-5000,5000,(4096,10)).astype(float)
        ids=np.arange(len(x)).astype(str);key=b'benchmark-test-key';payload=buyer_code(key,'buyer17')
        method=Li2005(ids);marked,side,_=method.embed(x,key,payload);truth=np.unpackbits(np.frombuffer(payload,np.uint8))
        np.testing.assert_array_equal(method.detect(marked,key,side)['bits'],truth)
        for values,k in [(x,key),(marked,b'wrong-key')]:
            self.assertLess(np.mean(np.array(method.detect(values,k,side)['bits'])==truth),.8)
        keep=rng.permutation(len(x))[:2048]
        np.testing.assert_array_equal(Li2005(ids[keep]).detect(marked[keep],key,side)['bits'],truth)
        self.assertNotEqual(payload,buyer_code(key,'buyer18'))

    def test_mask_is_not_forced_by_message_index(self):
        x=np.zeros((4096,10));method=Li2005(np.arange(len(x)).astype(str));observed=[set() for _ in range(64)]
        for _,_,_,k,mask in method.positions(x,b'independence-test'):observed[k].add(mask)
        self.assertTrue(all(m=={0,1} for m in observed))

if __name__=='__main__':unittest.main()
