"""Independent direct crop checks and scientific/result integrity for confirmation."""
import numpy as np
import block_confirmation_v1 as k


def run():
    b,r,n,a,c,out=k.b,k.r,k.n,k.a,k.c,k.OUT
    if (out/'verification.json').exists():raise RuntimeError('Already verified')
    k.initialize(True);cfg=b.read(k.REG)
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    for record in ['extraction.json','generation.json']:
        for path,digest in b.read(out/record)['hashes'].items():assert b.sha(out/path)==digest
    primary={(int(z['year']),z['case'],z['host'],z['query']):z for z in b.rows(out/'primary.csv')}
    boundary={(int(z['year']),z['case'],z['host'],z['query'],z['policy']):z for z in b.rows(out/'boundary.csv')}
    regions=b.read(r.ROOT/cfg['region_source'])['regions'];checked=0;real=0;sourcechecks=0;science=0
    for i in np.linspace(0,len(n.DATES)-1,12,dtype=int):
        x,e,_=k.read_day((n.DATES[i],n.C,n.Q))
        np.testing.assert_array_equal(x,n.PACK[i]);np.testing.assert_array_equal(e,n.ERR[i]);sourcechecks+=1
    for year in cfg['years']:
        sel=n.YEARS==year;pk,block,specs,mem=k.v.layout(year);dates=n.DATES[sel];raw=n.PACK[sel].T.ravel()
        geos,queries=k.crop.plans(n.C,dates,regions,cfg)
        assert queries==b.read(out/f'queries_{year}.json') or [[list(z) for z in q['segments']] for q in queries]==[q['segments'] for q in b.read(out/f'queries_{year}.json')]
        for case in a.CASES:
            path=out/str(year)/case['id']/'host.nc';x=n.read_packed(path);flat=x.T.ravel()
            row=b.read(path.parent/'summary.json');assert b.sha(path)==row['host_sha256']
            d=x.astype(int)-n.PACK[sel].astype(int);changed=d!=0
            assert changed.sum()==row['changed'] and np.all(abs(d[changed])==1) and np.all(abs(d[changed])<n.ERR[sel][changed])
            z=n.PACK.copy();z[sel]=x;metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            assert all(row[name]==value for name,value in metrics.items());science+=1
            key=n.m.yearkey(k.h.root_key(case),year);g,aux=c.coordinate_maps(pk,key)
            independent=np.zeros((48,240));counts=np.zeros_like(independent)
            for bid in range(48):
                ids=np.flatnonzero(block==bid)
                independent[bid],counts[bid]=k.v.s.c.subset_scores(flat[ids],g[ids],'parity')
                independent[bid,counts[bid]==0]=0
            dec=c.query_decode(independent,counts,mem)
            for i,sp in enumerate(specs):
                saved=primary[(year,case['id'],'marked',sp['id'])]
                assert bytes(dec['raw'][i,:8]).hex()==saved['payload_hex']
                assert str(bool(c.accepts(dec,cfg['threshold'])[i]))==saved['detector_accept'];checked+=1
            # Stratified fixed spacing across geometry, time and position; both policies.
            for i in np.linspace(0,len(queries)-1,96,dtype=int):
                q=queries[i];cells=geos[q['geometry']]['cells']
                for policy,whole in [('all_observed_parts',False),('complete_blocks_only',True)]:
                    scores=[];obs=[]
                    for lo,hi,complete in q['segments']:
                        if whole and not complete:continue
                        ids=(cells[:,None]*len(dates)+np.arange(lo,hi)[None,:]).ravel()
                        sc,ct=k.v.s.c.subset_scores(flat[ids],g[ids],'parity');sc[ct==0]=0;scores.append(sc);obs.append(ct>0)
                    sums=np.sum(scores,axis=0) if scores else np.zeros(240)
                    nn=np.sum(obs,axis=0) if obs else np.zeros(240)
                    dd=k.crop.from_sums(sums[None,:],nn[None,:]);old=boundary[(year,case['id'],'marked',q['id'],policy)]
                    assert bytes(dd['raw'][0,:8]).hex()==old['payload_hex']
                    assert float(dd['agreement'][0])==float(old['agreement'])
                    assert str(bool(c.accepts(dd,cfg['threshold'])[0]))==old['detector_accept'];checked+=1
            for tag in ['GBR_nearby_w2_center_M02','NE_Pacific_w4_center_M01_plus7_30d']:
                with r.netCDF4.Dataset(path.parent/f'{tag}.nc') as ds:
                    ds['sst'].set_auto_maskandscale(False);xx=np.asarray(ds['sst'][:],np.int16).T.ravel()
                    tt=np.asarray(ds['time'][:]).astype('datetime64[D]');cc={name:np.asarray(ds[name][:]) for name in n.C}
                cp=n.m.pk_for(cc,tt);cg,ca=c.coordinate_maps(cp,key)
                cb=(cc['region_id'][:,None]*12+(tt.astype('datetime64[M]').astype(int)%12)[None,:]).ravel().astype(int)
                sc,ct=c.block_scores(xx,cg,ca,cb,k.METHOD,n.Q);dd=c.query_decode(sc,ct,np.ones((1,48)))
                assert bytes(dd['raw'][0,:8]).hex()==boundary[(year,case['id'],'marked',tag,'all_observed_parts')]['payload_hex'];real+=1
            print('verified',year,case['id'],flush=True)
    for case in a.CASES:
        z=n.PACK.copy()
        for year in cfg['years']:z[n.YEARS==year]=n.read_packed(out/str(year)/case['id']/'host.nc')
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        old=next(v for v in b.read(out/'joint_science.json') if v['case']==case['id'])
        assert all(old[name]==value for name,value in metrics.items());science+=1
    b.dump(out/'verification.json',dict(status='PASS',annual_and_joint_science_recomputations=science,
        direct_query_checks=checked,standalone_crop_checks=real,raw_source_date_samples=sourcechecks,
        source_hashes_unchanged=True,verifier_sha256=b.sha(r.Path(__file__))))


if __name__=='__main__':run()
