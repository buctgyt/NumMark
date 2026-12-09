import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
from k1_message_extensions_v1 import AT,LI,embed,extract,instance
from benchmark_contract_v1 import score_information_bits


class Extensions(unittest.TestCase):
    def test_native_roundtrip_budget_and_multicell_support(self):
        ids=np.array([f'synthetic/{i}' for i in range(2048)])
        for method,p,divisor,field in [(AT,1,4.5,'paper_bits'),(LI,3,1.5,'bits')]:
            x=np.linspace(-100,300,len(ids)*p).reshape(len(ids),p)
            q=np.arange(1,p+1)*.001;payload=bytes.fromhex('a57c21b87f0910e3')
            y,control,diag=embed(method,x,ids,b'fixed-synthetic-key',payload,q)
            self.assertTrue(np.all(abs(y-x)<=divisor*q+1e-12))
            self.assertEqual(score_information_bits(extract(method,y,ids,b'fixed-synthetic-key',q)[field],payload)['ber'],0)
            counts=diag.get('votes_per_message_position',diag.get('votes_per_bit'))
            self.assertGreater(min(counts),1)
            self.assertEqual(diag['selected_scalar_cells'],len(ids))
            self.assertTrue(np.array_equal(control,np.rint(x/q)*q))
            reverse=np.arange(len(ids)-1,-1,-1)
            self.assertEqual(extract(method,y[reverse],ids[reverse],b'fixed-synthetic-key',q)[field],extract(method,y,ids,b'fixed-synthetic-key',q)[field])

    def test_invalid_inputs_refused_before_embedding(self):
        with self.assertRaises(ValueError):instance(LI,['same','same'])
        with self.assertRaises(ValueError):embed(AT,np.ones((2,2)),['a','b'],b'k',b'12345678',np.ones(2))
        with self.assertRaises(ValueError):embed(LI,np.ones((2,1)),['a','b'],b'k',b'12345678',np.zeros(1))

    def test_native_ties_are_not_unified_by_force(self):
        # The empty-vote tie is defined by the two source decoders themselves.
        for method,field,expected in [(AT,'paper_bits',1),(LI,'bits',-1)]:
            obj=instance(method,[])
            out=obj.detect(np.empty((0,1)),b'key',{})
            self.assertEqual(out[field],[expected]*64)


if __name__=='__main__':unittest.main()
