"""Contracts for independent units, matched placement and claim separation."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import run_targeted_validation_v2 as v


class TargetedValidationTests(unittest.TestCase):
    def test_zero_failures_has_nonzero_upper_bound(self):
        self.assertAlmostEqual(v.upper95(0,30),1-.05**(1/30),places=12)
        self.assertGreater(v.upper95(0,30),.09)
        self.assertEqual(v.upper95(30,30),1)
        with self.assertRaises(ValueError):v.upper95(0,0)

    def test_key_domains_do_not_reuse_embedding_or_null(self):
        root=b'x'*32
        labels=['embed/000','message/000','paired_wrong/000','fixed_null/000','embed/001']
        self.assertEqual(len({v.derive(root,x) for x in labels}),len(labels))
        self.assertEqual(v.derive(root,labels[0]),v.derive(root,labels[0]))

    def test_placement_preserves_signed_ticks_per_week(self):
        source=np.array([[1,0,-2],[0,3,0],[0,0,0]])
        a=v.sparse_placement(source,np.array([1,4,6]),np.random.default_rng(1))
        b=v.sparse_placement(source,np.array([2,5,7]),np.random.default_rng(2))
        v.validate_pair(a,b)
        self.assertFalse(set(a['cell'])&set(b['cell']))
        self.assertEqual(v.signed_multiset(a['ticks']),[-2,1,3])
        b['ticks'][0]+=1
        with self.assertRaises(ValueError):v.validate_pair(a,b)

    def test_destination_capacity_is_not_silently_reduced(self):
        with self.assertRaises(ValueError):
            v.sparse_placement(np.array([[1,-1]]),np.array([0]),np.random.default_rng(1))

    def test_hgw_complete_decoding_does_not_mean_correct_claim(self):
        payload=bytes.fromhex('0123456789abcdef')
        decoded=dict(bits=np.unpackbits(np.frombuffer(payload*2,dtype=np.uint8)).tolist(),complete=True)
        self.assertTrue(v.score_decoded('HGW-OISST-adapted',decoded,payload,.5)['accepted'])
        other=bytes([payload[0]^1])+payload[1:]
        r=v.score_decoded('HGW-OISST-adapted',decoded,other,.5)
        self.assertTrue(r['decoded_complete']);self.assertFalse(r['accepted'])

    def test_qim_crc_alone_cannot_accept_wrong_ownership(self):
        payload=bytes.fromhex('0123456789abcdef');_,coded=v.water.frame(payload)
        decoded=v.water.result(2*coded.astype(float)-1)
        self.assertTrue(decoded['crc_pass'])
        other=bytes([payload[0]^1])+payload[1:]
        self.assertFalse(v.score_decoded('QIM',decoded,other,.9)['accepted'])
        self.assertTrue(v.score_decoded('QIM',decoded,payload,.9)['accepted'])


if __name__=='__main__':unittest.main()
