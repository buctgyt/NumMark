import itertools
import unittest
import numpy as np
import block_control_core as c
import strong_controls_v1 as h


class BlockControls(unittest.TestCase):
    def test_stable_reordered_subset_and_hgw_mapping(self):
        pk=np.array([7,12,400002,991234,88111],np.int64);key=b'test-coordinate-key'
        g,d=c.coordinate_maps(pk,key);ids=np.array([4,1,3])
        gg,dd=c.coordinate_maps(pk[ids],key)
        np.testing.assert_array_equal(gg,g[ids]);np.testing.assert_array_equal(dd,d[ids])
        np.testing.assert_array_equal(g,h.h.group_ids(pk,key,240))

    def test_unknown_message_crc_and_erasure(self):
        _,word=h.n.w.frame(bytes.fromhex('4f49535354563231'))
        scores=np.tile(2*word.astype(float)-1,(48,1));counts=np.ones((48,240))
        mem=np.eye(48);dec=c.query_decode(scores,counts,mem)
        self.assertTrue(c.accepts(dec,.9).all());self.assertTrue((dec['agreement']==1).all())
        counts[1,0]=0;scores[1,0]=0
        dec=c.query_decode(scores,counts,mem)
        self.assertFalse(c.accepts(dec,.9)[1])
        self.assertEqual(bytes(dec['raw'][0,:8]).hex(),'4f49535354563231')

    def test_parity_repeats_must_not_xor_across_blocks(self):
        _,word=h.n.w.frame(bytes.fromhex('72ca05d9b3418ef6'))
        x=np.tile(word,2);g=np.tile(np.arange(240),2);block=np.repeat([0,1],240)
        scores,counts=c.block_scores(x,g,np.zeros(480),block,{'kind':'parity'},.01)
        mem=np.zeros((1,48));mem[0,:2]=1
        dec=c.query_decode(scores,counts,mem)
        self.assertEqual(bytes(dec['raw'][0,:8]).hex(),'72ca05d9b3418ef6')

    def test_additive_minimum_against_exhaustive(self):
        x=np.array([1800,1801,1797,1803],np.int16);g=np.zeros(4,int)
        aux=np.array([.1,.25,.67,.92]);allowed=np.array([[1,0,1,1],[1,1,0,1]],bool)
        for bit in [0,1]:
            word=np.zeros(240,np.uint8);word[0]=bit
            z,failed=c.minimum_qim(x,g,aux,allowed,word,.006,.01,.1)
            costs=[]
            for delta in itertools.product([-1,0,1],repeat=4):
                dd=np.array(delta)
                if any(v and not allowed[0 if v==-1 else 1,i] for i,v in enumerate(dd)):continue
                score=c.lattice((x+dd)*.01,.006,2*.006*aux).mean()*(2*bit-1)
                if score>=.1+1e-12:costs.append(np.count_nonzero(dd))
            if costs:self.assertEqual(np.count_nonzero(z!=x),min(costs))
            else:self.assertIn(0,failed)

    def test_calibration_does_not_use_payload(self):
        records=[dict(crc=True,eligible=True,agreement=.5),dict(crc=False,eligible=True,agreement=1.)]
        self.assertAlmostEqual(c.calibration_floor(records),.5+1e-12)
        self.assertEqual(c.calibration_floor([]),0)

    def test_half_agreement_gate_with_valid_unknown_crc(self):
        _,word=h.n.w.frame(bytes.fromhex('e194af380d62b507'))
        bits=word.copy().reshape(80,3);bits[:,0]^=1
        scores=np.zeros((48,240));counts=np.zeros_like(scores)
        scores[0]=2*bits.ravel().astype(float)-1;counts[0]=1
        mem=np.zeros((1,48));mem[0,0]=1
        dec=c.query_decode(scores,counts,mem)
        self.assertTrue(dec['crc'][0]);self.assertFalse(c.accepts(dec,.5)[0])
        bits[:40,0]^=1;scores[0]=2*bits.ravel().astype(float)-1
        dec=c.query_decode(scores,counts,mem)
        self.assertEqual(dec['agreement'][0],.5);self.assertTrue(c.accepts(dec,.5)[0])


if __name__=='__main__':unittest.main()
