"""Frozen coordinate-scale sensitivity of TIN fingerprints, including failures."""
import numpy as np
import independent_branches_v13 as old
import boundary_validation_v14 as b
g=b.g;OUT=b.OUT/'remaining10/TIN'

def run():
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    g.dump(OUT/'protocol.json',dict(created_utc=g.base.now(),scales=[.1,1.,10.],fixed='paper32bits,1000expansion,clockwise triangles,tie-to-one;same20 dates/year/region as v13',
        selection='No success-driven scale selection;all3variants reported',calibration='2009 only,nextafter(max other-date NC)',tests='2024/2025 self,other-date,other-region;already examined data',
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in [__import__('pathlib').Path(__file__),__import__('pathlib').Path(old.__file__),old.OUT/'TIN/calibration.json']}))
    previous=g.read(old.OUT/'TIN/calibration.json');mean,std=previous['mean'],previous['std'];coords=dict(np.load(g.core.REF/'coordinates.npz'));tr={r:old.triangles(coords,r) for r in range(4)}
    dates=np.load(g.core.REF/'dates.npy');q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r');scale=g.read(g.core.REF/'extraction.json')['scale_factor'];cal=q[(dates>=np.datetime64('2009-01-01'))&(dates<np.datetime64('2010-01-01'))]
    rows=[];coverage=[];saved={};calibrations=[]
    for zscale in (.1,1.,10.):
        cf={r:[old.fingerprint(np.asarray(cal[i],float)*scale,coords,tr[r],mean,std/zscale)[0] for i in np.linspace(0,len(cal)-1,20,dtype=int)] for r in range(4)}
        neg=[old.nc(cf[r][i],cf[r][(i+1)%20]) for r in range(4) for i in range(20)];threshold=float(np.nextafter(max(neg),np.inf));calibrations.append(dict(zscale=zscale,threshold=threshold,negatives=neg))
        for year in (2024,2025):
            folder=g.OUT/'data'/f'daily_{year}';qq=np.load(folder/'original.npy');dd=np.load(folder/'dates.npy');ix=np.linspace(0,len(qq)-1,20,dtype=int);features={}
            for region in range(4):
                features[region]=[]
                for i in ix:
                    fp,count=old.fingerprint(qq[i].astype(float)*scale,coords,tr[region],mean,std/zscale);features[region].append(fp)
                    coverage.append(dict(zscale=zscale,year=year,region=region,date=str(dd[i]),covered_bins=int(np.count_nonzero(count))))
                saved[f'z{zscale}_{year}_r{region}']=np.array(features[region])
            for region in range(4):
                for j,i in enumerate(ix):
                    fp=features[region][j]
                    for kind,other in [('self',fp),('other_date',features[region][(j+1)%20]),('other_region',features[(region+1)%4][j])]:
                        score=old.nc(fp,other);rows.append(dict(zscale=zscale,year=year,region=region,date=str(dd[i]),kind=kind,score=score,paper_accepted=score>=.75,calibrated_accepted=score>=threshold,collision=bool(np.array_equal(fp,other))))
    g.dump(OUT/'calibration.json',calibrations);np.savez_compressed(OUT/'fingerprints.npz',**saved);g.write_csv(OUT/'detections.csv',rows);g.write_csv(OUT/'coverage.csv',coverage)
    summaries=[]
    for zscale in (.1,1.,10.):
        for kind in ('self','other_date','other_region'):
            rr=[r for r in rows if r['zscale']==zscale and r['kind']==kind];summaries.append(dict(zscale=zscale,kind=kind,n=len(rr),paper_accepted=sum(r['paper_accepted'] for r in rr),calibrated_accepted=sum(r['calibrated_accepted'] for r in rr),collisions=sum(r['collision'] for r in rr)))
    g.write_csv(OUT/'summary.csv',summaries);print(summaries,flush=True)

if __name__=='__main__':run()
