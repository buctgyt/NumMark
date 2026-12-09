"""Read-only verification of saved fields, decoding and frozen provenance."""
from k3_reconstruction_v1 import *
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
def main():
 count=0
 def check(ok,msg):
  nonlocal count
  assert ok,msg;count+=1
 for name,key in [('run_manifest.json','input_sha256'),('model_manifest.json','files')]:
  for p,h in load(OUT/name)[key].items():check(sha(ROOT/p)==h,p)
 protected=load(OUT/'historical_protected.json')
 for p,h in protected.items():check(sha(ROOT/p)==h,p)
 print('Historical and frozen files verified',flush=True)
 m=model();truth=np.load(OUT/'inputs/evaluation.npy',mmap_mode='r');train=np.load(OUT/'inputs/train.npy',mmap_mode='r');base=np.load(OUT/'baseline/reconstructed.npy',mmap_mode='r');obs=np.load(OUT/'baseline/observations.npy');meta=metadata();ids=identities(meta);key,payload=credentials();br=load(OUT/'baseline/result.json')
 check(truth.shape==(576,44219) and train.shape==(832,44219),'all snapshots');check(np.array_equal(obs,truth[:,m['sensors']]),'original observations')
 check(np.max(abs(m['mean']-train.mean(axis=0)))<1e-12,'training-only mean');check(np.max(abs(m['basis'].T@m['basis']-np.eye(100)))<1e-10,'orthogonality')
 with np.load(OUT/'baseline/fit_evidence.npz') as f:
  check(np.max(abs(m['basis'].T[:,f['qr_pivots']]-f['qr_Q']@f['qr_R']))<1e-10,'pivoted QR equation')
  a=(train-m['mean']).T;us=m['basis']*f['singular_values'][:100];check(np.linalg.norm(a@f['right_vectors'].T-us)/np.linalg.norm(us)<1e-8,'SVD equation');del a,us
 def independent(source,observations,expected,baseline=False):
  co=np.load(source/'coefficients.npy');check(np.max(abs(co@m['basis'][m['sensors']].T+m['mean'][m['sensors']]-observations))<1e-8,'observed equation')
  sse=out=0.;per=[];hidden=m['hidden'];n=576*int(hidden.sum())
  for lo in range(0,576,48):
   pred=co[lo:lo+48]@m['basis'].T+m['mean'];d=pred[:,hidden]-truth[lo:lo+48,hidden];ps=np.sum(d*d,axis=1);sse+=float(np.sum(ps));per.extend(np.sqrt(ps/hidden.sum()))
   out+=float(np.sum((pred[:,hidden]-base[lo:lo+48,hidden])**2))
   if baseline:check(np.max(abs(pred-base[lo:lo+48]))<1e-10,'saved complete fields')
  check(np.isclose(np.sqrt(sse/n),expected['rmse_C'],rtol=1e-11,atol=1e-12),'RMSE');check(np.allclose(per,expected['per_week_rmse_C'],rtol=1e-11,atol=1e-12),'weekly RMSE')
  if not baseline:check(np.isclose(np.sqrt(out/n),expected['output_rmse_C'],rtol=1e-10,atol=1e-12),'U07')
 independent(OUT/'baseline',obs,br['reconstruction'],True)
 rows=load(OUT/'run_summary.json')['conditions'];check(len(rows)==24,'24 conditions');verified_conversion=set()
 for spec in C['methods']:
  for alpha in C['alphas']:
   p=path(spec,alpha);r=load(p/'result.json');y=np.load(p/'observations.npy');cv=np.load(p/'conversion.npy');bits=decode(spec,working(y,meta['sd']),ids,alpha,key,load(p/'side.json'));recovery=score_information_bits(bits,payload)
   check(recovery==r['recovery'],'native extraction and BER');check(checks(obs,y,meta['sd'],alpha)==r['input_checks'],'constraints');check(utility_gate(r)==r['gate'],'gate')
   if r['gate']['eligible']:
    independent(p/'utility',y,r['utility']);check(np.isclose(r['utility']['rmse_relative_increase_percent'],100*(r['utility']['rmse_C']/br['reconstruction']['rmse_C']-1),atol=1e-10),'U06')
    c=r['conversion_utility'];source=ROOT/c['source'];cx=np.load(source/'observations.npy');check(np.array_equal(cx,cv),'conversion exact arrays')
    if str(source) not in verified_conversion:
     independent(source,cx,c,source==OUT/'baseline');verified_conversion.add(str(source))
    wc=np.load(p/'utility/coefficients.npy');cc=np.load(source/'coefficients.npy');tot=0.
    for lo in range(0,576,48):tot+=float(np.sum(((wc[lo:lo+48]-cc[lo:lo+48])@m['basis'][m['hidden']].T)**2))
    check(np.isclose(np.sqrt(tot/(576*m['hidden'].sum())),r['utility']['watermark_vs_conversion_output_rmse_C'],rtol=1e-10,atol=1e-12),'watermark vs conversion')
   else:check(not (p/'utility').exists() and r['utility'] is None and r['conversion_utility'] is None,'gate prevented evaluation')
   print('Verified',spec['label'],alpha,flush=True)
 dump(OUT/'independent_verification.json',{'status':'PASS','checks':count,'historical_files_unchanged':len(protected),'protection_conditions':24,'utility_scores':sum(r['utility'] is not None for r in rows),'read_only':True,'at':now()})
 files={str(p.relative_to(OUT)):sha(p) for folder in ['baseline','conditions','conversion'] for p in (OUT/folder).rglob('*') if p.is_file() and p.name!='lock'}
 dump(OUT/'delivery_manifest.json',{'files':files});print('VERIFICATION PASS',count,flush=True)
if __name__=='__main__':main()
