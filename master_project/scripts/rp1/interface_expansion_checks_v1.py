import json,numpy as np,torch
from pathlib import Path
from scripts.rp1.interface_expansion_v1 import methods,lit,context,instance,parameters
rng=np.random.default_rng(124);x=rng.normal(size=(2000,3))*100
key=b"test"*8;payload=b"ABCD"
a=lit.ECGMetadata();b=methods.ECG([(0,1000),(1000,2000)],1000,32)
ya,sa,da=a.embed(x,key,payload);yb,sb,db=b.embed(x,key,payload)
assert np.array_equal(ya,yb)
ra=a.detect(ya,key,payload,sa);rb=b.detect(yb,key,payload,sb)
assert all(ra[k]==rb[k] for k in ["bits","score","message_ber","erased_bits","payload_match"])
for length in [8,30]:
 v=torch.randn(25,length)
 sp=methods.Energy.spectrum(v)
 out=methods.Energy.inverse(sp,torch.zeros_like(sp[:1]),torch.ones_like(sp[:1]),length)
 assert torch.max(abs(out-v))<1e-5
for did in ["D03","D10","D14","D15","D19"]:
 p=parameters(did,"ECGMetadata");c=context(did,"development");obj=instance(did,"ECGMetadata","development",p)
 assert len(np.unique(obj.maps))==obj.maps.size
 for row in obj.maps:
  assert any(row[0]>=s and row[-1]<e for s,e in c["segments"])
y,s,d=b.embed(x,key,payload)
assert not np.array_equal(y,x)
result=dict(passed=True,ECG_default_exact_historical_parity=True,Energy_short_and_original_FFT_roundtrip=True,
            ECG_no_cross_boundary_or_duplicate_positions=True,scope="algorithm/API tests, not detection efficacy")
Path("results/rp1_interface_expansion_v1/adapter_checks.json").write_text(json.dumps(result,indent=2))
print(result)
