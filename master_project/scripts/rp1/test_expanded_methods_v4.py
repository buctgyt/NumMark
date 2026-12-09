import unittest
import numpy as np
import expanded_methods_v4 as e


class Tests(unittest.TestCase):
    def test_rcv_moments_and_reference(self):
        r=np.random.default_rng(4);s=r.normal(size=52);x=2+3*s+r.normal(size=52)
        for bit in [0,1]:
            y,log=e.rcv_generate_group(x,s,b'test','fixture',bit)
            self.assertTrue(log['success']);self.assertEqual(e.group_bit(y,b'test'),bit)
            self.assertAlmostEqual(x.mean(),y.mean(),places=11)
            self.assertAlmostEqual(x.var(),y.var(),places=11)
            self.assertAlmostEqual(np.cov(x,s)[0,1],np.cov(y,s)[0,1],places=11)
        self.assertTrue(np.array_equal(s,np.random.default_rng(4).normal(size=52)))

    def test_wgtd_negative_zero_and_grid(self):
        x=np.arange(-200,3201).astype(float)*.01
        for m in [10,50,100,500]:
            y=e.wgtd_embed(x,b'key',m,'test')
            self.assertTrue(e.wgtd_membership(y,b'key',m).all())
            self.assertLessEqual(abs(y-x).max(),2/(2*m)+1e-12)
            hit=e.wgtd_membership(x,b'key',m)
            np.testing.assert_array_equal(y[hit],x[hit])

    def test_pairs_are_disjoint_real_cells(self):
        p=e.pairs(np.arange(720),b'test',128)
        self.assertEqual(len(np.unique(p)),256)
        self.assertTrue(np.all(p[:,1]-p[:,0]==1))


if __name__=='__main__':unittest.main()
