"""Independent reread checks; never changes pilot inputs, methods, or results."""
import run_method_expansion_v4 as r
import numpy as np


def main():
    m,b=r.m,r.b
    reg=m.read(r.REG);summary=m.read(r.OUT/'summary.json')
    manifest=m.read(r.OUT/'manifest.json')
    assert all(b.sha(r.OUT/p)==s for p,s in manifest.items())
    assert all(b.sha(m.ROOT/p)==s for p,s in reg['source_sha256'].items())
    assert all(b.sha(m.ROOT/p)==s for p,s in reg['prior_summary_sha256'].items())
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key');key=b.manifest_key(root,'embed_001')
    d=m.old.load_data(r.START,r.STOP);b.START,b.STOP=r.START,r.STOP
    no_original=dict(d,x=np.zeros_like(d['x']))
    threshold=m.read(r.OUT/'threshold.json')['WGTD_green_fraction'];checks=[]
    for p,row in zip(reg['points'],summary['rows']):
        assert p['point_id']==row['point_id']
        z=b.read_nc(m.ROOT/row['file'],d);diff=z-d['x']
        assert float(np.sqrt(np.mean(diff**2)))==row['rms_C']
        assert float(np.max(abs(diff)))==row['max_abs_C']
        assert np.count_nonzero(diff)==row['changed_cells']
        side=m.read(r.OUT/p['point_id']/'sidecar.json')
        # Shape/coordinates are available, Original values are deliberately unavailable.
        det=r.detect(p,z,no_original,key,side,threshold)
        assert det==row['positive']
        if p['method']=='RCV-adapted':
            pp=r.e.pairs(d['idx'],key,p['n_pairs'])
            assert np.array_equal(z[pp[:,0]],d['x'][pp[:,0]])
            other=np.ones(len(z),bool);other[pp[:,1]]=False
            assert np.array_equal(z[other],d['x'][other])
            for ref,target in pp:
                for start in range(0,52-p['group_weeks']+1,p['group_weeks']):
                    sl=slice(start,start+p['group_weeks']);a=d['x'][target,sl];v=z[target,sl];s=d['x'][ref,sl]
                    assert abs(a.mean()-v.mean())<1e-10
                    assert abs(a.var()-v.var())<1e-10
                    assert abs(np.mean((a-a.mean())*(s-s.mean()))-np.mean((v-v.mean())*(s-s.mean())))<1e-10
        elif p['method']=='Shehab-sparse-adapted':
            ids,_=r.selection(d,key,p['n_selected']);other=np.ones(z.size,bool);other[ids]=False
            assert np.all(diff.ravel()[other]==0)
            assert abs(diff).max()<=p['bound_C']+1e-12
        else:
            assert r.e.wgtd_membership(z,key,p['m']).all()
            assert abs(diff).max()<=1/p['m']+1e-12
        checks.append(dict(point_id=p['point_id'],saved_reread=True,metrics_recomputed=True,detector_Original_values_not_needed=True))
    assert len(checks)==12
    result=dict(status='PASS',checks=checks,manifest_files=len(manifest),prior_summaries_unchanged=True,
                scope='normal-storage and implementation checks, not scientific acceptance')
    b.dump(r.OUT.parent/'rp1_method_expansion_v4_independent_verification.json',result)
    print('PASS:',len(checks),'candidates;',len(manifest),'manifest files; old summaries unchanged')


if __name__=='__main__':main()
