"""Read-only verification of saved capacity results; no embed, extract or fit."""
from pathlib import Path
import json,hashlib,math
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_drybean_capacity_20261123_v1'
def read(p):return json.loads((R/p).read_text())
def sha(p):
 h=hashlib.sha256()
 with (R/p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
checks=0
def ck(v,label):
 global checks
 assert v,label;checks+=1
c=read('configs/rp1/drybean_capacity_v1.json');records=read(str((O/'results.json').relative_to(R)));expected={(v['method'],v['length']) for v in c['conditions']};ck({(r['method'],r['information_bits']) for r in records}==expected,'exact scope');ck(len(records)==len(expected)==68,'no duplicate condition')
with np.load(R/c['data']/'test.npz') as z:x=z['x'];ids=z['row_id']
with np.load(R/c['data']/'train.npz') as z:sd=z['x'].std(0)
creds=read(str((O/'credentials.json').relative_to(R)));features=read(c['task'])['data']['features']
for r in records:
 s=next(v for v in c['methods'] if v['method']==r['method']);L=r['information_bits'];recovery=r['recovery'];bits=np.array(recovery['extracted_bits']);truth=np.unpackbits(np.frombuffer(bytes.fromhex(creds['payload_hex_by_length'][str(L)]),np.uint8));ck(len(bits)==L,'bit length');ck(int((bits!=truth).sum())==recovery['errors'],'error count');ck(recovery['ber']==recovery['errors']/L,'original denominator');ck(int((bits==-1).sum())==recovery['erasures_counted_as_errors'],'erasures included')
 p=R/r['source_carrier']
 if p.suffix=='.npy':y=np.load(p,allow_pickle=False)
 else:
  ck(p.open().readline().strip().split(',')==features,'field order');y=np.loadtxt(p,delimiter=',',skiprows=1)
 ck(x.shape==y.shape and np.isfinite(y).all(),'saved array');d=y-x;mse=np.mean(d*d,axis=0);nrmse=float(math.sqrt(math.fsum(mse[sd>0]/sd[sd>0]**2)/int((sd>0).sum())))
 ck(np.allclose(mse,r['budget']['mse_by_field'],rtol=1e-12,atol=1e-15),'MSE');ck(math.isclose(nrmse,r['budget']['nrmse'],rel_tol=1e-12,abs_tol=1e-15),'NRMSE')
 immutable=[j for j in range(16) if j not in s['mutable']];ck(np.array_equal(x[:,immutable],y[:,immutable]),'immutable fields');tol=32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(x),abs(y)));cellok=bool(np.all(abs(d)<=.01*sd+tol));budgetok=cellok and nrmse<=.01+float(np.sqrt(np.mean((tol[:,sd>0]/sd[sd>0])**2)))
 positive=[j for j in range(16) if j!=5];fieldok=bool((y[:,positive]>0).all() and (y[:,[0,6]]==np.floor(y[:,[0,6]])).all() and (y[:,6]>=y[:,0]).all() and (y[:,2]>=y[:,3]).all() and (y[:,4]>=1).all() and ((y[:,5]>=0)&(y[:,5]<1)).all() and ((y[:,8]>0)&(y[:,8]<=1)).all() and ((y[:,9]>0)&(y[:,9]<=1)).all())
 ck(budgetok==r['budget']['budget_pass'],'budget classification');ck(fieldok==r['field_constraints_pass'],'Dry Bean constraints');ck(r['eligible']==bool(recovery['ber']==0 and budgetok and fieldok and r['native_embedding_complete']),'eligibility')
 if r['status']=='completed':
  dest=O/'conditions'/r['method']/f'L{L}';native=json.loads((dest/'native_extraction.json').read_text());field='paper_bits' if s['algorithm']=='ATBaM' else 'bits';ck(np.array_equal(native[field],bits),'native final bits');ck(np.array_equal(np.load(dest/'row_ids.npy'),ids),'original ID alignment');ck(sha(r['source_carrier'])==r['carrier_sha256'],'carrier hash');ck(hashlib.sha256((dest/'native_extraction.json').read_bytes()).hexdigest()==r['native_sha256'],'native output hash')
 else:ck(r['status']=='reused' and L==64 and r['new_executions']==0,'only 64-bit reused')
for file,digest in read(str((O/'run_manifest.json').relative_to(R)))['files'].items():ck(sha(file)==digest,'frozen input '+file)
protected=read(str((O/'protected_history.json').relative_to(R)))
for file,digest in protected.items():ck(sha(file)==digest,'history unchanged '+file)
ck(sum(r['status']=='completed' for r in records)==59,'new count');ck(sum(r['status']=='reused' for r in records)==9,'reuse count')
out=dict(status='PASS',checks=checks,conditions=68,new_conditions=59,reused_conditions=9,eligible=sum(r['eligible'] for r in records),BER_nonzero=sum(r['recovery']['ber']>0 for r in records),field_or_budget_failures=sum(not r['field_constraints_pass'] or not r['budget']['budget_pass'] for r in records),historical_files_unchanged=len(protected),verification_operations='只读取载体、已提取信息位与冻结文件；无重新提取',new_training=0,new_predictions=0,new_attacks=0)
(O/'verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False),flush=True)
