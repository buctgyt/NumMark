"""Verify every real candidate and independently check decoder/calibration outputs."""
import numpy as np
import run_three_adapted_v4_fixed as fixed
r=fixed.r;m=r.impl

def run():
    checks=[];inputs={};reproduced=[]
    for cadence in ['weekly','daily']:
        r.configure(cadence);ds=r.hosts();manifest=r.d.read(r.OUT/'candidates.json');key=r.key_for('positive')
        for f,h in r.d.read(r.REG)['source_hashes'].items():assert r.d.sha(r.ROOT/f)==h
        for rec in manifest:
            path=r.ROOT/rec['path'];ap=r.ROOT/rec['aux_path'];assert r.d.sha(path)==rec['sha256'] and r.d.sha(ap)==rec['aux_sha256'];inputs[rec['path']]=rec['sha256'];inputs[rec['aux_path']]=rec['aux_sha256']
            host=rec['host'];data=ds[host];x=data['x'];y=r.saved(path,host,data);aux=dict(np.load(ap,allow_pickle=False));side=rec['side'];k=r.hostkey(key,host);p=next(p for p in m.points() if p['id']==rec['point']);dec=m.detect(y,k,side,aux);assert dec==rec['positive'];np.testing.assert_array_equal(dec['bits'],m.PAYLOAD[:p['payload_bits']])
            if p['method']!='SCPW-OISST-adapted':
                for order in ['C','F']:np.testing.assert_array_equal(m.restore(np.array(y,order=order),k,side,aux),x)
            else:
                n=x.shape[1]//2;xx=x[:,1:2*n:2];yy=y[:,1:2*n:2];ids=np.arange(xx.size,dtype=np.uint64);groups=m.mod_hash(m.hashes(m.keyed(k,f'SCPW/group/{side["salt"]}'),side['context'],ids),p['payload_bits']);good=m.bits_of(xx,side['scale']).ravel()==m.PAYLOAD[groups];np.testing.assert_array_equal(yy.ravel()[good],xx.ravel()[good]);np.testing.assert_array_equal(y[:,:2*n:2],x[:,:2*n:2]);np.testing.assert_array_equal(y[:,2*n:],x[:,2*n:])
            delta=y-x;assert abs(np.sqrt(np.mean(delta**2))-rec['rms_C'])<1e-14;assert np.count_nonzero(delta)==rec['changed'];checks.append(dict(cadence=cadence,point=p['id'],host=host,hashes_match=True,message_exact=True,reversible_both_layouts=p['method']!='SCPW-OISST-adapted'))
            # Re-run one complete host per method at the predefined first parameter.
            if host==min(ds) and p['id'] in ['scpw_a0.1','gahsw_b48','farfoura_g11']:
                fresh,ss,aa,diag=m.embed(x,k,p,data['scale'],r.context(host,data));np.testing.assert_array_equal(fresh,y);assert ss==side
                for name in aux:np.testing.assert_array_equal(aa[name],aux[name])
                reproduced.append(dict(cadence=cadence,point=p['id'],host=host,full_embedding_exact=True))
        print(cadence,'saved verified',sum(c['cadence']==cadence for c in checks),flush=True)
    r.d.dump(r.BASE/'saved_verification.json',dict(status='PASS',candidate_files=len(checks),checks=checks,reproduced=reproduced,inputs=inputs,layout_patch_sha256=r.d.sha(fixed.__file__),verifier_sha256=r.d.sha(__file__)))
if __name__=='__main__':run()
