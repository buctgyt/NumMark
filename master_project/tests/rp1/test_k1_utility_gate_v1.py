import sys,unittest
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
from k1_utility_gate_v1 import utility_gate,run_if_eligible

class Gate(unittest.TestCase):
    def record(self,errors=0):
        return dict(recovery=dict(information_bits=64,errors=errors,ber=errors/64),input_checks=dict(status='valid',budget_pass=True,constraints_pass=True))
    def test_no_model_call_with_even_one_error_or_all_erasures(self):
        for errors in (1,64):
            callback=Mock();record=self.record(errors)
            self.assertFalse(utility_gate(record)['eligible'])
            self.assertIsNone(run_if_eligible(record,callback));callback.assert_not_called()
    def test_valid_carrier_and_zero_errors_required(self):
        record=self.record();callback=Mock(return_value='scored')
        self.assertEqual(run_if_eligible(record,callback),'scored');callback.assert_called_once()
        for field,value in [('status','invalid_input'),('budget_pass',False),('constraints_pass',False)]:
            r=self.record();r['input_checks'][field]=value
            self.assertFalse(utility_gate(r)['eligible'])
    def test_missing_or_inconsistent_BER_fails_closed(self):
        for rec in [{},{'information_bits':0,'errors':0,'ber':0},{'information_bits':64,'errors':1,'ber':0},{'information_bits':64,'errors':0,'ber':float('nan')}]:
            self.assertFalse(utility_gate(dict(recovery=rec,input_checks=dict(status='valid')))['eligible'])

if __name__=='__main__':unittest.main()
