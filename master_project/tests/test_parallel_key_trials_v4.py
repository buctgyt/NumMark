"""Exact serial/process equivalence on independent actual numerical adapters."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.parallel_key_trials_v4 import key_trials as parallel,implementation_metadata,last_execution
from watermark.benchmark.detection_protocol import key_trials as serial
from watermark.benchmark.legacy_adapters_v4 import make_method

@pytest.mark.parametrize('name',['AK','QIM'])
@pytest.mark.parametrize('seed,n,fields,families,workers',[(11,80,3,3,2),(29,96,3,7,3),(47,128,4,11,4),(71,80,3,99,12),(97,96,3,199,12)])
def test_exact_serial_equivalence(name,seed,n,fields,families,workers):
    rng=np.random.default_rng(seed);original=rng.integers(30,300,(n,fields)).astype(float)
    ids=np.array([f'case{seed}/row{i}' for i in range(n)]);names=np.array([f'field{j}' for j in range(fields)]);fit=np.stack([original.min(0),original.max(0)])
    def build():return make_method(name,original,ids,names,'equivalence/v4/development',fit,{},budget_ticks=5,sequence_length=8)
    method=build();key=hashlib.sha256(f'positive/{seed}'.encode()).digest();payload=hashlib.sha256(f'payload/{seed}'.encode()).digest()[:8]
    saved,side,_=method.embed(original,key,payload);root=hashlib.sha256(f'root/{seed}'.encode()).digest();label=f'equivalence/{name}/{seed}'
    expected=serial(build(),original,saved,side,payload,root,label,families)
    observed=parallel(build(),original,saved,side,payload,root,label,families,max_workers=workers)
    assert observed==expected
    assert [r['family'] for r in observed]==[i for i in range(families) for _ in range(2)]
    info=last_execution();assert info['worker_processes']==(workers if name=='AK' else 0) and info['returned_rows']==2*families
    assert info['implementation']==('parallel-AK-key-family-v4' if name=='AK' else 'original-serial-fallback-v4')
    out=os.environ.get('RP1_PARALLEL_EQUIVALENCE_QA')
    if out:
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a') as f:f.write(json.dumps(dict(method=name,seed=seed,shape=[n,fields],families=families,workers=workers,exact_dict_and_order_equality=True,implementation=info))+'\n')

def test_process_limit_and_empty_trials():
    with pytest.raises(ValueError):implementation_metadata(99,13)
    with pytest.raises(ValueError):parallel(None,None,None,None,None,None,None,0)
