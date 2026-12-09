"""Resume unexecuted steps; score the saved Dry Bean LR predictions without replay."""
from pathlib import Path
import json,hashlib
R=Path('/home/gaoyutao/OISSTv2');P=R/'scripts/rp1/run_farfoura_classification_completion_20261117_v1.py'
s=P.read_text();prefix=s[:s.index('def run():')];suffix=s[s.index('def verify():'):s.index("if __name__=='__main__':")];body=s[s.index('def run():'):s.index('def verify():')]
body=body.replace("claim(O/'batch_started.json')","claim(O/'continuation_started.json')")
body=body.replace("dest.mkdir(parents=True);claim(dest/'started.json')","dest.mkdir(parents=True,exist_ok=True)")
a=body.index("  mod,side,diag=embed(");b=body.index("  if gate:",a);orig=body[a:b]
reuse="""  if (dest/'result.json').exists():
   result=rd(dest/'result.json');assert (dest/'native.json').exists()
   saved=np.load(dest/'watermarked.npy');gate=result['gate_passed']
   assert not result['results'],'Completed condition must not rerun'
  else:
   claim(dest/'started.json')
"""+''.join(' '+line+'\n' for line in orig.splitlines())
body=body[:a]+reuse+body[b:]
a=body.index("    fd=dest/fam;");b=body.index("    metric=scores",a)
body=body[:a]+"""    fd=dest/fam;fd.mkdir(exist_ok=True);old=selected[fam];mp=b/'candidates'/old['id']/'model.joblib';assert sha(mp)==old['model_sha256']
    if (fd/'predictions.npy').exists():
     assert d=='dry_bean' and s=='S1' and fam=='LR','Only previously saved prediction may be reused'
     pred=np.load(fd/'predictions.npy')
    else:
     claim(fd/'started.json')
     with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter('always')
      if s=='S1':model=joblib.load(mp)
      else:model=make_model(old);model.fit(saved,tr['y']);joblib.dump(model,fd/'model.joblib')
      pred=model.predict(saved if s=='S1' else te['x'])
     np.save(fd/'predictions.npy',pred);assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
"""+body[b:]
body=body.replace("int(r[fam]) for r in raw","[str(t) for t in classes].index(str(r[fam])) for r in raw")
ns={'__file__':str(P)};exec(compile(prefix+body+suffix,str(P)+'-resume','exec'),ns)
O=ns['O'];assert (O/'dry_bean/S1/LR/predictions.npy').exists()
assert not (O/'dry_bean/S1/HGB/started.json').exists() and not (O/'dry_bean/S2/started.json').exists() and not (O/'htru2/S2/started.json').exists()
snap={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (O/'dry_bean/S1').rglob('*') if p.is_file() and p.name not in ['result.json']}
add={'reason':'Dry Bean original predictions are class-name strings. Repair scoring map and resume only unexecuted model/condition steps.','runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reused_prediction_calls':1,'reused_embedding':1,'reused_extraction':1,'protected_saved_artifacts':snap,'automatic_retry':False}
ns['wr'](O/'continuation_addendum.json',add)
ns['run']()
for p,h in snap.items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
ns['wr'](O/'continuation_verification.json',{'status':'PASS','saved_artifacts_unchanged':len(snap),'no_repeated_embedding_extraction_or_prediction':True})
