"""Verify saved registration evidence without rerunning GA, registration or extraction."""
from pathlib import Path
import sys,json,math
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'scripts/rp1')]
from run_phimark_task_expansion_v1 import O,CFG,read,dump,verify,carrier,sha
from src.watermark.benchmark import phimark_source_v1 as phi
from benchmark_contract_v1 import score_information_bits
def main():
 c=read(CFG);summary=read(O/'run_summary.json');verify(read(O/'run_manifest.json')['files']);checks=[]
 def check(label,v):
  assert v,label
  checks.append(label)
 for row in c['conditions']:
  p=O/'conditions'/row['id'];r=read(p/'result.json');check(row['id']+' completed',r['status']=='completed')
  for f,h in read(p/'artifacts.json').items():check(row['id']+'/'+f,sha(p/f)==h)
  a,mask=carrier(row);b=np.load(p/'carrier.npy');check(row['id']+' exact carrier',a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes())
  check(row['id']+' valid mask',np.array_equal(np.load(p/'valid_mask.npy'),mask))
  check(row['id']+' candidate count',int(mask.sum())==r['candidate_cells'])
  search=read(p/'parameter_search.json');side=phi.validate_certificate(read(p/'receiver_certificate.json'))
  counts=[]
  for s in search['columns']:
   objective=abs(s['distinct_values']-s['m']*s['e']*32*math.log(2))
   check(row['id']+' search objective',math.isclose(objective,s['objective'],rel_tol=1e-12) and s['eligible']==(objective<=s['distinct_values']*.025))
   counts.append(s['distinct_values'])
  # Uniqueness uses numeric values; float64 .17g is injective except signed zero, which np.unique also merges.
  check(row['id']+' distinct source values',counts==[int(np.unique(a[mask]).size)])
  check(row['id']+' params',[{k:q[k] for k in ['column','m','e']} for q in side['attributes']]==search['parameters'])
  native=read(p/'native_extraction.json');check(row['id']+' BER',score_information_bits(native['bits'],bytes.fromhex(c['message_hex']))==r['recovery'])
  check(row['id']+' code bytes',r['auxiliary']['net_code_bytes']==4*sum(q['m'] for q in side['attributes']))
  check(row['id']+' physical bytes',r['auxiliary']['certificate_bytes']==(p/'receiver_certificate.json').stat().st_size)
  diag=read(p/'registration_diagnostics.json');check(row['id']+' empty partitions',r['empty_partitions']==sum(sum(n==0 for n in q['partition_counts']) for q in diag['attributes']))
  check(row['id']+' unchanged utility reference',r['utility_references']==row['utility_references'] and r['new_model_fits']==r['new_predictions']==0)
 check('nine completed',summary['completed']==9)
 dump(O/'independent_verification.json',dict(status='PASS',checks=len(checks),new_extractions=0,new_registrations=0,new_searches=0,new_fits=0,all_registered_inputs_unchanged=True));print('PASS',len(checks),'read-only checks')
if __name__=='__main__':main()
