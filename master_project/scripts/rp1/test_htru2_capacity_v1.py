"""Synthetic equivalence and length/receiver contract checks; never reads dataset carriers."""
import hashlib
import json
from pathlib import Path
import numpy as np
import htru2_capacity_adapters_v1 as cap
from k1_remaining_adapters_v7 import embed as old_embed,extract as old_extract
from k1_watermark_adapter import li_embed,li_extract
from k1_message_extensions_v1 import embed as li05_embed,extract as li05_extract
from k1_qim_grouped_v2 import qim_embed,decode_details
import farfoura_rowwise_v2 as old_far
from k1_scpw_adapter_v8 import native,embed as sc_embed,extract as sc_extract
from watermark.benchmark.common import json_value
from benchmark_contract_v1 import score_information_bits

ROOT=Path(__file__).resolve().parents[2]
def main():
    rng=np.random.default_rng(18025)
    x=rng.normal(80,8,(4096,6));ids=np.array([f'synthetic/{i}' for i in range(len(x))]);columns=[f'x{j}' for j in range(6)]
    q=np.array([.1]*6);sd=np.array([100.]*6);alpha=.01
    key=hashlib.sha256(b'synthetic capacity key').digest();payload=b'\x17\xad\x13\x62\x5a\xc9\x11\x87'
    methods=['QIM-grouped64-v2','Li-T-lattice64','Li2005-lattice64-v1','Sion-k1-v7','Shehab-k1-v7','WATERMILL-k1-v7','HGW-k1-v7','NSHGW-k1-v7','SDHSW-k1-v7','Farfoura-rowwise64-v2']
    checks=[]
    for m in methods:
        y,side,diag=cap.embed(m,x,ids,columns,key,payload,q,sd,alpha)
        new=cap.extract(m,y,ids,columns,key,q,sd,alpha,64,side)
        if m=='QIM-grouped64-v2':
            old=qim_embed(x,ids,columns,key,payload,q,'htru2/S1');before=decode_details(old,ids,columns,key,q,'htru2/S1')
        elif m=='Li-T-lattice64':
            old,_,_=li_embed(x,ids,key,payload,q);before={'bits':li_extract(old,ids,key,q)}
        elif m=='Li2005-lattice64-v1':
            old,_,_=li05_embed(m,x,ids,key,payload,q);before=li05_extract(m,old,ids,key,q)
        elif m=='Farfoura-rowwise64-v2':
            old,os,_=old_far.embed(x,ids,columns,key,payload,q);before=old_far.extract(old,ids,columns,key,q,os)
            ss=dict(side);ss['method']=old_far.METHOD;assert ss==os
        else:
            old,_,os,_=old_embed(m,x,ids,key,payload,q,sd,alpha);before=old_extract(m,old,ids,key,q,sd,alpha,os)
            assert json_value(side)==json_value(os)
        assert np.array_equal(y,old),m+' 64-bit embedding differs'
        assert new['bits']==before['bits'],m+' 64-bit extraction differs'
        checks.append(m+':64-bit synthetic equivalence')
        # Shape contract and independent scoring at two different lengths;
        # accuracy is not a unit-test assumption for arbitrary synthetic inputs.
        for L in [8,128]:
            msg=(payload*2)[:L//8]
            yy,ss,dd=cap.embed(m,x,ids,columns,key,msg,q,sd,alpha)
            nn=cap.extract(m,yy,ids,columns,key,q,sd,alpha,L,ss)
            assert len(nn['bits'])==L
            sc=score_information_bits(nn['bits'],msg)
            assert sc['ber']==sc['errors']/L
            checks.append(m+f':{L}-bit receiver contract')
    # SCPW uses the exact existing routines; check final short groups and native erasures.
    xx=np.round(np.linspace(20,40,96),7);yy=np.linspace(4,12,96)+rng.normal(0,.1,96);pks=np.arange(1,97)
    cfg=native.Config(sigma_r=.04,decimal_places=7,seed=20261114,binary_mode='digits_only',sampling_limit=64)
    for L in [8,128]:
        msg=np.unpackbits(np.frombuffer((payload*2)[:L//8],np.uint8))
        changed,ss,dd=sc_embed(xx,yy,pks,msg,cfg,key);n=sc_extract(changed,pks,ss)
        assert len(n['bits'])==L;checks.append(f'SCPW:{L}-bit native contract')
    d={'passed':True,'checks':len(checks),'details':checks,'real_dataset_executions':0}
    (ROOT/'reports/rp1_htru2_capacity_20261115_v1/synthetic_tests.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(d))
if __name__=='__main__':main()
