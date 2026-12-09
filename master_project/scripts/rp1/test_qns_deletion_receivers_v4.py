"""Synthetic regression tests. No project dataset or saved carrier is decoded."""
import inspect
import unittest
import numpy as np
from qns_deletion_receivers_v4 import METHODS, identity_manifest, locate, extract
from k1_qim_grouped_v2 import qim_embed, decode_details, schedule, quantize
from k1_remaining_adapters_v7 import embed as ns_embed, extract as old_ns_extract
from k1_watermark_adapter import ber
from watermark.literature_v11 import rng


class Receivers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = b'synthetic-qns-regression-fixed-key'
        cls.message = bytes.fromhex('a5963cc35aa56996')
        cls.ids = np.array([f'synthetic/{i:04d}' for i in range(512)])
        cls.columns = ['a', 'b', 'c', 'd']
        cls.quantum = np.ones(4)
        cls.x = np.random.default_rng(2718).integers(-80, 81, (512, 4)).astype(float)
        cls.items = {}
        for method in METHODS:
            ident = identity_manifest(method, cls.ids, cls.columns, 'synthetic/S1')
            if method == METHODS[0]:
                y = qim_embed(cls.x, cls.ids, cls.columns, cls.key, cls.message, cls.quantum, 'synthetic/S1'); side = {}
            else:
                y, _, side, _ = ns_embed(method, cls.x, cls.ids, cls.key, cls.message, cls.quantum, np.ones(4), .01)
            cls.items[method] = y, side, ident

    def get(self, method, keep, y=None):
        original, side, ident = self.items[method]
        values = original if y is None else y
        return extract(method, values[keep], self.ids[keep], self.columns, self.key, self.quantum, side, ident)

    def test_full_input_native_equivalence(self):
        for method, (y, side, ident) in self.items.items():
            with self.subTest(method=method):
                old = (decode_details(y, self.ids, self.columns, self.key, self.quantum, 'synthetic/S1') if method == METHODS[0] else old_ns_extract(method, y, self.ids, self.key, self.quantum, np.ones(4), .01, side))
                got = self.get(method, np.arange(512))
                self.assertEqual(got['bits'], old['bits'])
                self.assertEqual(ber(got['bits'], self.message)['ber'], 0)

    def test_numeric_change_native_equivalence(self):
        for method, (y, side, ident) in self.items.items():
            changed = y.copy(); changed[::3] += 3
            old = (decode_details(changed, self.ids, self.columns, self.key, self.quantum, 'synthetic/S1') if method == METHODS[0] else old_ns_extract(method, changed, self.ids, self.key, self.quantum, np.ones(4), .01, side))
            self.assertEqual(self.get(method, np.arange(512), changed)['bits'], old['bits'])

    def test_original_mapping_preserved_at_five_deletion_levels(self):
        for method, (_, _, ident) in self.items.items():
            full = locate(method, self.ids, self.columns, self.key, ident)
            reference = {(int(i), int(j)): int(g) for i, j, g in zip(full['original_rows'], full['columns'], full['groups'])}
            order = np.random.default_rng(91).permutation(512)
            for rate in [.1, .3, .5, .7, .9]:
                keep = np.sort(order[:int((1-rate)*512)])
                loc = locate(method, self.ids[keep], self.columns, self.key, ident)
                self.assertTrue(all(reference[(int(i), int(j))] == int(g) for i, j, g in zip(loc['original_rows'], loc['columns'], loc['groups'])))

    def test_original_schedule_matches_frozen_embedding(self):
        for method, (_, _, ident) in self.items.items():
            loc = locate(method, self.ids, self.columns, self.key, ident)
            if method == METHODS[0]:
                i,j,u,g = schedule(self.ids, self.columns, self.key, 'synthetic/S1')
                for a,b in [(i,loc['rows']), (j,loc['columns']), (u,loc['dither']), (g,loc['groups'])]:
                    np.testing.assert_array_equal(a,b)
            else:
                g = rng(self.key, 'coverage2/NSHGW/groups').permutation(np.arange(self.x.size)%64)
                np.testing.assert_array_equal(g,loc['groups'])

    def test_permutation_invariant_after_deletion(self):
        keep = np.arange(1,512,7)
        for method in METHODS:
            self.assertEqual(self.get(method,keep), self.get(method,keep[::-1]))

    def test_surviving_unchanged_evidence_never_changes_message_bit(self):
        truth=np.unpackbits(np.frombuffer(self.message,dtype=np.uint8))
        order=np.random.default_rng(91).permutation(512)
        for method in METHODS:
            for rate in [.1,.3,.5,.7,.9]:
                keep=np.sort(order[:int((1-rate)*512)])
                got=self.get(method,keep);bits=np.array(got['bits'])
                np.testing.assert_array_equal(bits[bits>=0],truth[bits>=0])
                np.testing.assert_array_equal(bits<0,np.array(got['support_per_bit'])==0)

    def test_actual_lost_bit_is_erasure_not_remapped(self):
        # Remove every original record carrying group 0; retain other groups.
        for method, (_, _, ident) in self.items.items():
            loc = locate(method,self.ids,self.columns,self.key,ident)
            lost_rows = np.unique(loc['rows'][loc['groups']==0])
            keep = np.setdiff1d(np.arange(512),lost_rows)
            result = self.get(method,keep)
            self.assertEqual(result['bits'][0],-1)
            self.assertEqual(result['support_per_bit'][0],0)
            score = ber(result['bits'],self.message)
            self.assertGreaterEqual(score['errors'],1)
            self.assertEqual(score['information_bits'],64)

    def test_fewer_than_64_survivor_cells_and_empty(self):
        for method in METHODS:
            result = self.get(method,np.array([5]))
            self.assertEqual(len(result['bits']),64)
            self.assertEqual(result['surviving_candidate_cells'],4)
            empty = self.get(method,np.array([],dtype=int))
            self.assertEqual(empty['bits'],[-1]*64)
            self.assertEqual(ber(empty['bits'],self.message)['ber'],1)

    def test_invalid_identity_and_schema_rejected(self):
        for method,(y,side,ident) in self.items.items():
            for ids,cols,registration in [(['unknown'],self.columns,ident),([self.ids[0]]*2,self.columns,ident),(self.ids[:1],self.columns[::-1],ident),(self.ids[:1],self.columns,dict(ident,information_bits=32)),(self.ids[:1],self.columns,dict(ident,canonical_public_ids=list(reversed(ident['canonical_public_ids']))))]:
                with self.assertRaises(ValueError):
                    extract(method,y[:len(ids)],ids,cols,self.key,self.quantum,side,registration)

    def test_native_tie_rules_preserved(self):
        # Use an exactly representable quantizer midpoint: a sum of opposite
        # floating-point evidence can have a native rounding residual.
        method=METHODS[0]; _,side,ident=self.items[method]
        loc=locate(method,self.ids,self.columns,self.key,ident)
        y=np.full(self.x.shape,np.nan)
        ix=np.flatnonzero(loc['groups']==0)
        for k in ix:
            d=2*loc['dither'][k];v=d+.5
            if (v-quantize(v,0,1.,d))**2 == (v-quantize(v,1,1.,d))**2:
                y[loc['rows'][k],loc['columns'][k]]=v
                break
        else:self.fail('No exact synthetic midpoint available')
        out=self.get(method,np.arange(512),y)
        self.assertEqual(out['support_per_bit'][0],1)
        self.assertEqual(out['bits'][0],-1)
        # Native NSHGW peak/gap one vote each yields an erasure as before.
        method=METHODS[1]; _,_,ident=self.items[method]
        loc=locate(method,self.ids,self.columns,self.key,ident)
        y=np.full(self.x.shape,50.)
        ix=np.flatnonzero(loc['groups']==0)[:2]
        for b,k in enumerate(ix):y[loc['rows'][k],loc['columns'][k]]=2+b
        side={'predictor':0,'params':{'0':{'peak':2,'step':1}}}
        out=extract(method,y,self.ids,self.columns,self.key,self.quantum,side,ident)
        self.assertEqual(out['votes'][0],[1,1]);self.assertEqual(out['bits'][0],-1)

    def test_no_truth_or_original_values_in_interface(self):
        self.assertEqual(list(inspect.signature(extract).parameters),['method','received','received_ids','received_columns','key','quantum','side','identity'])
        for _,_,ident in self.items.values():
            self.assertEqual(set(ident),{'revision','method','canonical_public_ids','columns','context','information_bits'})


if __name__=='__main__':
    unittest.main(verbosity=2)
