"""Meaningful functional, reversibility and signed/fraction edge tests."""
import hashlib,hmac
import numpy as np
import three_adapted_methods_v4 as m
from prepare_daily_mhw_dhw_v1 import dump,sha,ROOT

def run():
    key=bytes(range(32));ids=np.array([0,1,257,2**32+3,2**63+1],np.uint64)
    for twice in [False,True]:
        a=m.hashes(key,'fixture',ids,twice)
        for i,j in enumerate(ids):
            expected=hmac.new(key,b'fixture'+int(j).to_bytes(8,'big'),hashlib.sha256).digest()
            if twice:expected=hmac.new(key,expected,hashlib.sha256).digest()
            assert bytes(a[i])==expected
            for n in [2,5,23,32,48,64,100]:assert m.mod_hash(a,n)[i]==int.from_bytes(expected,'big')%n
    r=np.random.default_rng(1012);q=np.rint(100*(r.uniform(-1,29,(800,1))+np.sin(np.arange(52)/7)[None,:]+r.normal(0,.3,(800,52)))).astype(int);q[0,:10]=[-180,-100,-99,-1,0,1,99,100,101,3499];x=q*.01;checks=[]
    for p in m.points():
        y,side,aux,diag=m.embed(x,key,p,.01,'fixture');det=m.detect(y,key,side,aux);assert np.array_equal(det['bits'],m.PAYLOAD[:p['payload_bits']]),(p,det)
        rev=p['method']!='SCPW-OISST-adapted'
        if rev:np.testing.assert_array_equal(m.restore(y,key,side,aux),x)
        checks.append(dict(point=p['id'],exact_message=True,exact_restore=rev,negative_zero_integer_cases_retained=True,diagnostics=diag));print(p['id'],'PASS',flush=True)
    # Peak zero, signed tails and both extrema: inverse must not rely on lost sign.
    q=np.tile(np.array([-2,-1,0,0,0,0,1,2]),(200,8));xx=q*.01;p=dict(method='GAHSW-OISST-adapted',payload_bits=32)
    y,side,aux,diag=m.embed(xx,key,p,.01,'peak0');assert 0 in side['peak'];np.testing.assert_array_equal(m.restore(y,key,side,aux),xx)
    # Eligibility is bit-independent, including negative SSTs and zero fractions.
    xx=np.tile(np.arange(-200,201),(200,1))*.01;p=dict(method='Farfoura-PEE-OISST-adapted',payload_bits=48,gamma=5)
    y,side,aux,diag=m.embed(xx,key,p,.01,'fraction_edges');np.testing.assert_array_equal(m.restore(y,key,side,aux),xx);assert np.array_equal(np.floor_divide(np.rint(y/.01).astype(int),100),np.floor_divide(np.rint(xx/.01).astype(int),100))
    dump(ROOT/'results/rp1_three_adapted_v4/functional_verification.json',dict(status='PASS',checks=checks,hash_matches_python=True,peak_zero_inverse=True,exhaustive_signed_fraction_fixture=True,source_sha256=sha(m.__file__),test_sha256=sha(__file__)))
if __name__=='__main__':run()
