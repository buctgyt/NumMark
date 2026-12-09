"""Meaningful preflight tests; no real validation candidate is generated here."""
import tempfile
from pathlib import Path
import numpy as np
import run_reconstruction_validation_v5 as v
from watermark.hgw_adapter import core as native

def run():
    tests=[];rng=np.random.default_rng(90517);key=bytes(range(32))
    pk=np.unique(np.r_[0,1,2**32,2**48+7,rng.integers(0,10**10,3000)])
    for ng in [7,64,128,240,256]:np.testing.assert_array_equal(v.adapter.groups(pk,key,ng),native.group_ids(pk,key,ng))
    tests.append('HGW all hash bytes and non-power-of-two modulo match Python for boundary/random PKs')
    q=rng.integers(1500,1520,(1024,52),dtype=np.int16);pk=np.arange(q.size,dtype=np.uint64)
    payload=bytes.fromhex('a76c0281dc3f55e9')
    for profile in ['A','B']:
        y,side,diag=native.embed(q.ravel(),pk,payload,key,profile=profile)
        yy,ss,dd=v.adapter.hgw.embed(q.ravel(),pk,payload,key,profile=profile)
        np.testing.assert_array_equal(y,yy);assert side==ss and diag==dd
        a=native.extract(y,pk,side,key);b=v.cal.hgw_decode(y,side,v.adapter.groups(pk,key,64));assert a==b
        np.testing.assert_array_equal(v.adapter.hgw.restore(y,pk,side,key),q.ravel())
    tests.append('HGW profiles A/B embedding, side, all detector votes and restoration exact parity')
    x=q.astype(float)*.01;p=dict(method='GAHSW-OISST-adapted',payload_bits=64)
    old=v.ga.gahsw_embed(x,key,p,.01,'unit-test')
    new=v.adapter.gahsw_embed(x,key,np.packbits(v.ga.PAYLOAD).tobytes(),.01,'unit-test')
    np.testing.assert_array_equal(old[0],new[0]);assert old[1]==new[1] and old[3]==new[3]
    for name in old[2]:np.testing.assert_array_equal(old[2][name],new[2][name])
    tests.append('GAHSW explicit message adapter equals old fixed-payload embedding including GA history')
    for msg in [payload,bytes(8),bytes([255])*8]:
        y,side,aux,diag=v.adapter.gahsw_embed(x,key,msg,.01,'unit-test')
        np.testing.assert_array_equal(v.ga.gahsw_restore(y,key,side,aux),x)
        dec=v.ga.gahsw_detect(y,key,side,aux);np.testing.assert_array_equal(dec['bits'],np.unpackbits(np.frombuffer(msg,np.uint8)))
    tests.append('GAHSW new/all-zero/all-one messages decode without expected-message access and restore exactly')
    with tempfile.TemporaryDirectory() as d:
        y=q.copy();y[0,0]+=1;v.save_delta(Path(d)/'host.npz',q,y)
        altered=q.copy();altered[2,2]+=1
        try:v.load_delta(Path(d)/'host.npz',altered)
        except AssertionError:pass
        else:raise AssertionError('source mismatch accepted')
    tests.append('sparse packed storage exact; changed source rejected')
    sig=np.full(q.shape,.1);y=q.copy();y[0,0]+=1;assert v.constraints(q,y,sig)['input_constraints_met']
    sig[0,0]=np.nan;assert not v.constraints(q,y,sig)['input_constraints_met']
    sig[0,0]=.01;assert not v.constraints(q,y,sig)['input_constraints_met']
    y=q.copy();assert v.constraints(q,y,sig)['input_constraints_met']
    tests.append('unknown modified uncertainty and equality-to-sigma fail input gate; unchanged unknown cell allowed')
    assert abs(v.interval(0,30)['upper95']-(1-.05**(1/30)))<1e-12
    tests.append('30 complete embeddings give 9.5% one-sided upper bound, not 210 block replicates')
    v.dump(v.OUT/'adapter_tests.json',dict(status='PASS',tests=tests,runner_sha256=v.sha(v.__file__),test_source_sha256=v.sha(__file__)))
    print('PASS',len(tests),'tests',flush=True)

if __name__=='__main__':run()
