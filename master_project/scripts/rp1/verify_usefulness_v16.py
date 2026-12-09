"""Audit every scientific vector file and replay first/last input per setting."""
import argparse
import generation_usefulness_v16 as s
import numpy as np
g=s.g


def verify(method,device):
    s.check_frozen();loader=s.Loader(method,device);pairs=sitepairs=replayed=redetected=0
    for site,setting in s.v.strata(method):
        expected=64 if method=='TableMark' else 300
        folders=sorted((s.OUT/'runs'/method/f'site{site}'/setting).glob('r*/metrics.json'))
        assert len(folders)==expected,(method,site,setting,len(folders))
        for path in folders:
            r=g.read(path);pairs+=1;src=g.ROOT/r['source_result'];old=g.read(src)
            assert g.sha(src)==r['source_result_sha256']
            assert r['detection']==s.detection(old)
            assert g.sha(path.parent/'science.npz')==r['science_array_sha256']
            assert r['protocol_sha256']==g.sha(s.CFG)
            for k in ['unmarked_array_sha256','marked_array_sha256']:
                assert r[k]==old[k]
            stored=np.load(path.parent/'science.npz')
            for j,scientific in r['sites'].items():
                j=int(j);sitepairs+=1
                uv,mv=stored[f'site{j}_unmarked'],stored[f'site{j}_marked']
                assert uv.shape==mv.shape==(128 if method=='TimeWak' else 512,len(s.METRICS))
                curves={kind:{name[len(f'site{j}_{kind}_'):]:stored[name] for name in stored.files if name.startswith(f'site{j}_{kind}_')} for kind in ['unmarked','marked']}
                actual=s.compare(uv,mv,curves['unmarked'],curves['marked'])
                assert all(scientific[name]==val for name,val in actual.items())
                for kind,vals in [('unmarked',uv),('marked',mv)]:
                    for k,name in enumerate(s.METRICS):
                        assert s.describe(vals[:,k])==scientific[kind][name]
                    assert scientific[kind+'_meta']['DHW_applicable']==(j in [2,3])
            if r['index'] in [0,expected-1]:
                uq,mq,_=loader.get(old);replayed+=1
                for j in r['sites']:
                    j=int(j)
                    for kind,q in [('unmarked',uq),('marked',mq)]:
                        raw=q[:,:,j] if method=='TimeWak' else q
                        values,curves,meta=s.science(raw,j)
                        np.testing.assert_array_equal(values,stored[f'site{j}_{kind}'])
                        assert meta==r['sites'][str(j)][kind+'_meta']
                        for name,value in curves.items():
                            np.testing.assert_array_equal(value,stored[f'site{j}_{kind}_{name}'])
                        # Cross-check original independently retained v14 scalar definitions.
                        old_metrics,_,_=s.a.science(raw,s.a.model(j))
                        assert float(values[:,s.METRICS.index('MHW_days')].mean())==old_metrics['MHW_member_days_per_sequence']
                        if j in [2,3]:
                            for new,legacy in [('DHW_ge4_days','DHW_ge4_days_per_sequence'),('DHW_ge8_days','DHW_ge8_days_per_sequence'),('DHW_max_C_weeks','DHW_annual_max_mean_C_weeks')]:
                                assert float(values[:,s.METRICS.index(new)].mean())==old_metrics[legacy]
                # v15 runner detector only reads native product/model/key. Full
                # v15 replay also checks its oracle audit independently of science.
                fresh=loader.engine.trial(site,setting,'test',r['index'],persist=False)
                for name,value in fresh.items():
                    if name not in ['native_retained','native_file_sha256']:
                        assert value==old[name],(path,name)
                redetected+=1
        print('VERIFIED',method,site,setting,flush=True)
    g.dump(s.OUT/f'verification_{method}.json',dict(status='VERIFIED',method=method,all_pairs=pairs,site_pairs=sitepairs,
        all_science_arrays_and_summaries_checked=True,native_and_science_pairs_replayed=replayed,detector_pairs_replayed=redetected,
        original_v14_scientific_scalar_crosscheck=True,CUDA=method in ['TabWak','TimeWak'],protocol_sha256=g.sha(s.CFG),
        source_sha256=g.sha(__file__),created_utc=g.base.now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--device',default='cuda:1');args=p.parse_args();verify(args.method,args.device)
