"""Verify saved attacked arrays and native scores without running extraction."""
from robustness_single_config_v1 import *
def verify():
 from benchmark_contract_v1 import score_information_bits
 checks=0;issues=[];rows=load(OUT/'sources.json')
 def check(ok,label):
  nonlocal checks
  checks+=1
  if not ok:issues.append(label)
 for p,h in load(OUT/'run_manifest.json')['files'].items():check((ROOT/p).is_file() and sha(ROOT/p)==h,'frozen:'+p)
 for p,h in load(OUT/'previous_historical_snapshot.json').items():check((ROOT/p).is_file() and sha(ROOT/p)==h,'historical:'+p)
 for row in rows:
  folder=OUT/'conditions'/row['id']
  if not row['eligible']:check(not folder.exists(),'excluded:'+row['id']);continue
  data=dataset_inputs(row);x=saved_carrier(row,data);noise=np.load(OUT/'datasets'/row['dataset']/'noise.npy',mmap_mode='r')
  plans=load(OUT/'datasets'/row['dataset']/'attacks.json')
  check((folder/'completed.json').exists(),'worker_complete:'+row['id'])
  for plan in plans:
   p=folder/plan['id'];rf=p/'result.json';check(rf.exists(),'result:'+str(rf))
   if not rf.exists():continue
   r=load(rf);check(r['actual_retained_fraction']==plan['actual_retained_fraction'],'retention:'+str(p))
   if r['status']=='reused_identical_subset':check(r['reference']==plan['alias_of'],'alias:'+str(p));continue
   if r['status']=='unsupported':check(unsupported(row,data,plan)==r['reason'],'unsupported:'+str(p));continue
   if (p/'attacked.npy').exists():
    y=np.load(p/'attacked.npy');expected=apply_attack(x,data,plan,noise)
    check(np.array_equal(y,expected),'attack_array:'+str(p));check(sha(p/'attacked.npy')==r.get('attacked_sha256'),'attack_hash:'+str(p))
   if r['status']=='completed':
    expected=score_information_bits(r['recovery']['extracted_bits'],payload(row['bits']))
    check(expected==r['recovery'],'independent_BER:'+str(p));check(r['recovery']['information_bits']==row['bits'],'denominator:'+str(p))
   else:check(False,'execution_error:'+str(p)+':'+r.get('reason',''))
 result=dict(at=now(),passed=not issues,checks=checks,issues=issues,no_extraction=True,no_embedding=True,no_training=True)
 dump(OUT/'independent_verification.json',result);return result
if __name__=='__main__':print(verify())
