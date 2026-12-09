"""Validate every compact result and replay predefined controls and old inputs."""
import argparse
import generation_controls_v17 as c
import numpy as np
g,s,v=c.g,c.s,c.v


def verify(method,device):
    c.check();generator=c.Control(method,device);oldloader=s.Loader(method,device)
    selected=[r for r in g.read(c.OUT/'selection.json')['records'] if r['method']==method]
    pairs=sitepairs=replays=0
    for sel in selected:
        dest=c.folder(sel);r=g.read(dest/'metrics.json');old=g.read(g.ROOT/r['v16_result'])
        assert all(r[k]==value for k,value in sel.items())
        assert r['protocol_sha256']==g.sha(c.CFG)
        assert r['detection']==old['detection']
        assert g.sha(dest/'science.npz')==r['science_file_sha256']
        assert g.sha(g.ROOT/r['v16_result'])==r['v16_result_sha256']
        oldpath=(g.ROOT/r['v16_result']).parent/'science.npz'
        assert g.sha(oldpath)==r['v16_science_sha256']
        with np.load(dest/'science.npz') as stored,np.load(oldpath) as before:
            for site,sc in r['sites'].items():
                j=int(site);sitepairs+=1
                cv,cc=c.extract(stored,j,'control');uv,uc=c.extract(before,j,'unmarked');mv,mc=c.extract(before,j,'marked')
                assert len(cv)==(128 if method=='TimeWak' else 512)
                assert s.compare(uv,cv,uc,cc)==sc['UU_independent']
                assert s.compare(cv,mv,cc,mc)==sc['MU_independent']
                assert c.subcomparisons(uv,mv,cv,r['subset_UM_indices'],r['subset_C_indices'],j)==sc['subsets']
                for k,name in enumerate(s.METRICS):assert s.describe(cv[:,k])==sc['control'][name]
                for metric in s.METRICS:
                    um=old['sites'][site]['distribution'][metric]['mean_change']
                    uu=sc['UU_independent']['distribution'][metric]['mean_change'];mu=sc['MU_independent']['distribution'][metric]['mean_change']
                    if all(x is not None for x in [um,uu,mu]):np.testing.assert_allclose(uu+mu,um,atol=1e-10,rtol=1e-10)
            retain=sel['index'] in [0,63 if method=='TableMark' else 299]
            assert r['native_retained']==retain
            if retain:
                assert g.sha(dest/'native_control.npz')==r['native_file_sha256']
                with np.load(dest/'native_control.npz') as f:q=f['control']
                assert g.base.arrhash(q)==r['control_array_sha256']
                fresh=generator.generate(sel);np.testing.assert_array_equal(fresh,q)
                replay,payload=c.evaluate(sel,fresh)
                for k,x in payload.items():np.testing.assert_array_equal(x,stored[k])
                for k,x in replay.items():assert r[k]==x,(dest,k)
                olddet=g.read(g.ROOT/sel['source_result']);uq,mq,_=oldloader.get(olddet)
                for site in r['sites']:
                    j=int(site)
                    for kind,raw in [('unmarked',uq),('marked',mq)]:
                        if method=='TimeWak':raw=raw[:,:,j]
                        val,curves,meta=s.science(raw,j)
                        previous,previous_curves=c.extract(before,j,kind)
                        np.testing.assert_array_equal(val,previous)
                        for k,x in curves.items():np.testing.assert_array_equal(x,previous_curves[k])
                        assert meta==old['sites'][site][kind+'_meta']
                replays+=1
        pairs+=1
        if pairs%300==0:print('CHECKED',method,pairs,flush=True)
    expected={'MUSE':2400,'TableMark':512,'TabWak':1200,'TimeWak':600}[method]
    assert pairs==expected
    g.dump(c.OUT/f'verification_{method}.json',dict(status='VERIFIED',method=method,all_triplets=pairs,site_triplets=sitepairs,
        regenerated_controls=replays,old_pairs_scientifically_replayed=replays,all_saved_vectors_and_summaries_checked=True,
        all_source_detection_links_checked=True,neural_device=device if method in ['TabWak','TimeWak'] else None,
        created_utc=g.base.now(),protocol_sha256=g.sha(c.CFG),script_sha256=g.sha(__file__)))
    print('VERIFIED',method,pairs,replays,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--device',default='cuda:1')
    args=p.parse_args();verify(args.method,args.device)
