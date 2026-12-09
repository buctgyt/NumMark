"""Guard against leakage, binary averaging changes, and silent carrier repairs."""
from pathlib import Path
import sys,tempfile,unittest,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
import numpy as np
from k1_data_adapter import check_input,write_carrier,read_carrier,validate_watermark_input,ROOT
from audit_supplemental_classification_files import split_groups
from run_k1_baselines import scores,best_candidate,candidates,make_model

class Contracts(unittest.TestCase):
 def test_binary_macro_includes_both_classes(self):
  result=scores(np.array([0,0,0,1]),np.array([0,0,0,0]),['0','1'])
  self.assertAlmostEqual(result['macro_f1'],3/7)
  self.assertEqual(result['per_class'][1]['recall'],0)
  self.assertEqual(result['accuracy'],.75)
 def test_missing_class_fixed_denominator(self):
  self.assertAlmostEqual(scores(np.array([0,0]),np.array([0,0]),['0','1'])['macro_f1'],.5)
 def test_invalid_predictions_not_dropped(self):
  with self.assertRaises(ValueError):scores(np.array([0,1]),np.array([0]),['0','1'])
  with self.assertRaises(ValueError):scores(np.array([0,1]),np.array([0,7]),['0','1'])
 def test_dev_selection_and_tie(self):
  rows=[{'id':'B','status':'completed','dev_macro_f1':.8}, {'id':'A','status':'completed','dev_macro_f1':.8-1e-13}, {'id':'C','status':'failed','dev_macro_f1':1}]
  self.assertEqual(best_candidate(rows)['id'],'A')
 def test_partition_solver_matches_exhaustive(self):
  import hashlib,itertools
  for weights in [(1,1,1),(3,2,4,1),(1,7,1,2,5)]:
   groups={str(i):list(range(w))for i,w in enumerate(weights)}
   order=sorted(groups,key=lambda g:hashlib.sha256(f'20261114|x|{g}'.encode()).hexdigest())
   prefix=np.cumsum([0]+[len(groups[g])for g in order]);n=prefix[-1]
   _,i,j=min((abs(5*prefix[i]-3*n)+abs(5*prefix[j]-4*n),i,j)for i in range(1,len(order)-1)for j in range(i+1,len(order)))
   actual=split_groups(groups,'x');expected={g:'train'if k<i else'dev'if k<j else'test'for k,g in enumerate(order)}
   self.assertEqual(actual,expected)
 def test_roundtrip_identity_and_mutable_columns(self):
  x=np.array([[1,.1,-.3,-1.5,8,2,-.5,9],[2,3,4,5,6,7,8,9]],dtype=float);features=['f'+str(i)for i in range(8)]
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'carrier.csv';write_carrier(p,features,x);self.assertTrue(np.array_equal(read_carrier(p,features),x))
   self.assertTrue(np.array_equal(validate_watermark_input('htru2',p,features,['a','b'],['a','b'],x,[0]),x))
   with self.assertRaises(ValueError):validate_watermark_input('htru2',p,features,['a','b'],['b','a'],x,[0])
   altered=x.copy();altered[0,2]+=1;write_carrier(p,features,altered)
   with self.assertRaises(ValueError):validate_watermark_input('htru2',p,features,['a','b'],['a','b'],x,[0])
 def test_negative_std_rejected_signed_features_allowed(self):
  x=np.zeros((1,8));x[0,2]=-3;check_input('htru2',x)
  x[0,1]=-1
  with self.assertRaises(ValueError):check_input('htru2',x)
  check_input('gas_drift',np.full((1,128),-1.))
 def test_preprocessing_not_fitted_by_construction(self):
  bundle=json.loads((ROOT/'configs/rp1/k1_execution_v1.json').read_text())
  for path in bundle['datasets'].values():
   c=json.loads((ROOT/path).read_text());all_candidates=candidates(c);self.assertEqual(len(all_candidates),17)
   for candidate in all_candidates:
    model=make_model(candidate)
    if candidate['scale']:self.assertFalse(hasattr(model.named_steps['scale'],'mean_'))
    if candidate['family']=='SVM':self.assertFalse(model.named_steps['classifier'].probability)
    if candidate['family']=='HGB':self.assertFalse(model.named_steps['classifier'].early_stopping)

if __name__=='__main__':unittest.main()
