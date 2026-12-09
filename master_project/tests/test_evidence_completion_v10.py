import sys,unittest
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'src')]
from scripts.rp1.precision_completion_v10 import process,ticks,decision
from scripts.rp1.report_budget_processing_v6 import comparison

class EvidenceTests(unittest.TestCase):
    def test_precision_is_not_boundary_repair(self):
        x=np.array([[3.,-3.,1.],[5.,-5.,2.]])
        out=process(x,np.ones(3),4)
        np.testing.assert_array_equal(out,[[4.,-4.,0.],[4.,-4.,0.]])
        np.testing.assert_array_equal(ticks(out,np.ones(3)),out)
        self.assertTrue((out[0,:2]>np.array([3.,-5.])).all())
    def test_false_family_counts_both_inputs_once(self):
        null=[dict(family=k,input=i,score=0.) for k in range(59) for i in ['marked','unmarked']]
        self.assertTrue(decision({'score':1.},{'score':0.},{'score':0.},null,.5)['detection_checks_pass'])
        null[0]['score']=null[1]['score']=.8
        r=decision({'score':1.},{'score':0.},{'score':0.},null,.5)
        self.assertEqual(r['false_families'],1);self.assertFalse(r['detection_checks_pass'])
    def test_event_pairing_not_error_rate_subtraction(self):
        # Equal error rates against an old reference can hide different event labels.
        a=np.zeros((1,2,5));b=a.copy();a[0,0,0]=1;b[0,1,0]=1
        r=comparison('D04',a,b)
        self.assertEqual(r['mhw_membership_changed_fraction'],1.)
        self.assertEqual(r['mhw_membership_changed_cell_days'],2)

if __name__=='__main__':unittest.main()
