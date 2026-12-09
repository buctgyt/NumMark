import unittest
import numpy as np
import tabularmark_v3 as tm


class TabularMarkTests(unittest.TestCase):
    def test_matches_corrected_author_loop(self):
        original=np.linspace(-2,30,1000).reshape(100,10)
        key=b'fixture';ctx='fixture';p=.03;n=100;k=500
        rng=np.random.RandomState(tm.seed(key,ctx))
        seeds=rng.randint(0,2**32-1,size=n);indices=rng.choice(original.size,size=n,replace=False)
        expected=original.copy().reshape(-1)
        # Literal author sampling, with the documented accumulation correction.
        for idx,s in zip(indices,seeds):
            rng=np.random.RandomState(s);edges=np.linspace(-p,p,k+1)
            segments=[(edges[i],edges[i+1]) for i in range(k)];rng.shuffle(segments)
            vals=[rng.uniform(lo,np.nextafter(hi,lo)) for lo,hi in segments[:k//2]]
            expected[idx]+=rng.choice(vals)
        actual=tm.embed(original,p,n,key,ctx)
        np.testing.assert_array_equal(actual.reshape(-1),expected)
        self.assertEqual(np.count_nonzero(actual-original),n)
        self.assertEqual(tm.detect(original,actual,p,n,key,ctx)['green_count'],n)

    def test_nonblind_and_out_of_range(self):
        x=np.zeros((50,20));y=tm.embed(x,.1,100,b'a','host')
        self.assertTrue(tm.detect(x,y,.1,100,b'a','host')['accepted'])
        self.assertFalse(tm.detect(x,x+1,.1,100,b'a','host')['accepted'])
        self.assertFalse(tm.detect(y,y,.1,100,b'a','host')['accepted'])
        with self.assertRaises(ValueError):tm.detect(x,y[:1],.1,100,b'a','host')

    def test_boundaries_and_determinism(self):
        x=np.zeros((10,10));a=tm.embed(x,.0001,100,b'a','host')
        np.testing.assert_array_equal(a,tm.embed(x,.0001,100,b'a','host'))
        self.assertLessEqual(abs(a).max(),.0001)
        self.assertEqual(np.count_nonzero(x),0)
        with self.assertRaises(ValueError):tm.embed(x,.1,101,b'a','host')
        with self.assertRaises(ValueError):tm.embed(x,0,10,b'a','host')


if __name__=='__main__':unittest.main()
