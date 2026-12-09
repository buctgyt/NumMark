import unittest
import numpy as np
import strong_controls_v1 as s


class HGWControlsTests(unittest.TestCase):
    def test_fast_extract_matches_reference_including_ties(self):
        rng=np.random.default_rng(910)
        x=rng.integers(0,30,(12,7),dtype=np.int16)
        pk=np.arange(x.size,dtype=np.int64)
        meta={'ng':8,'predictor':15,'params':{str(g):dict(peak=g+1,direction='left' if g%2 else 'right') for g in range(7)}}
        for key in (b'correct',b'wrong'):
            groups=s.h.group_ids(pk,key,8)
            bits,_,v0,v1=s.extract_fast(x,meta,groups)
            expected=s.h.extract(np.ascontiguousarray(x.T).ravel(),pk,meta,key)
            self.assertEqual(bits.tolist(),[-1 if b is None else b for b in expected['bits']])
            for g,v in expected['votes'].items():self.assertEqual([v0[int(g)],v1[int(g)]],v)
            self.assertEqual(bits[7],-1)

    def test_shared_hash_modulus_is_exact(self):
        pk=np.arange(31,dtype=np.int64)*1036800
        shared=s.h.group_ids(pk,b'test',1920)
        for groups in (64,128,240):
            np.testing.assert_array_equal(shared%groups,s.h.group_ids(pk,b'test',groups))

    def test_common_frame_recovers_without_truth_in_decoder(self):
        payload=bytes.fromhex('93ae107ebcca0685')
        bits=s.n.w.frame(payload)[1]
        x=np.array([11 if bit else 10 for bit in bits],np.int16)[None,:]
        meta=dict(ng=240,predictor=0,params={str(g):dict(peak=10,direction='right') for g in range(240)})
        result=s.decoding(x,meta,np.arange(240))
        self.assertTrue(result['crc_pass'])
        self.assertEqual(result['payload_hex'],payload.hex())
        self.assertNotIn('accept',result)  # calibrated decision remains separate


if __name__=='__main__':unittest.main()
