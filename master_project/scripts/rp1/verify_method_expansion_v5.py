#!/usr/bin/env python3
import csv,hashlib,hmac
import numpy as np
from scipy.signal import lombscargle
import run_method_expansion_v5 as run

b=run.b;m=run.m;e=run.impl;OUT=run.OUT


def main():
    cfg=m.read(run.REG);rows=m.read(OUT/'parameter_results.json');nulls=m.read(OUT/'null_scores.json')
    assert b.sha(run.REG)==m.read(OUT/'verification.json')['config_sha256']
    assert all(b.sha(m.ROOT/p)==h for p,h in cfg['sources'].items())
    assert b.sha(e.__file__)==cfg['scripts'][str(m.ROOT.joinpath('scripts/rp1/expanded_methods_v5.py').relative_to(m.ROOT))]
    assert b.sha(run.__file__)==m.read(OUT/'execution_fix.json')['current_script_sha256']
    d=m.old.load_data(1253,1305);coords=np.column_stack([d['lat'][d['idx']//360],d['lon'][d['idx']%360]])
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001');summary=[]
    for r in rows:
        path=m.ROOT/r['file'];assert b.sha(path)==r['sha256'];x=b.read_nc(path,d)
        np.testing.assert_allclose(np.sqrt(np.mean((x-d['x'])**2)),r['rms_C'],atol=1e-14,rtol=0)
        def score(a,k):
            return e.b2_score(a,coords,k,r['k'],r['g'],r['bounds'])['score'] if r['id'].startswith('b2') else e.pkf_score(a,k,r['width_C'])['score']
        for label,a in [('positive',x),('Original',d['x'])]:
            actual=score(a,key);np.testing.assert_allclose(actual,r[label]['score'],atol=1e-12,rtol=0)
            assert bool(actual>=r['threshold'])==r[label]['accepted']
        candidates=[n for n in nulls if n['stage']=='validation' and n['point']==r['id']]
        largest=max(candidates,key=lambda n:n['score']);k=hmac.new(root,f"rp1_v5_validation_{largest['key_index']:03d}".encode(),hashlib.sha256).digest()
        np.testing.assert_allclose(score(d['x'] if largest['host']=='Original' else x,k),largest['score'],atol=1e-12,rtol=0)
        if r['id'].startswith('pkf'):
            p=e.pkf_parameters(key,r['width_C']);v=x.reshape(-1,2);bins,inv=np.unique(np.floor((v@p['px'])/p['width']),return_inverse=True)
            mean=np.bincount(inv,weights=v@p['py'])/np.bincount(inv)
            independent=float(np.asarray(lombscargle((bins-bins.min())/1000,mean,np.array([2*np.pi*p['theta']]),floating_mean=True)).ravel()[0])
            np.testing.assert_allclose(independent,r['positive']['score'],atol=1e-10,rtol=0)
        false=sum(any(n['accepted'] for n in candidates if n['key_index']==i) for i in range(60))
        summary.append(dict(id=r['id'],validation_false_key_families=false,total=60))
    b.dump(OUT/'independent_verification.json',dict(status='PASS',candidate_hashes_and_scores_recomputed=6,largest_validation_score_per_point_recomputed=True,PKF_scipy_LombScargle_real_host_agreement=True,per_point_false_families=summary,checker_sha256=b.sha(__file__),scope='Implementation/record consistency; not a statement that PKF detection succeeded'))
    print(summary)


if __name__=='__main__':main()
