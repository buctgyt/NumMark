"""Prevent floating cosine roundoff from masquerading as TIN discrimination."""
import numpy as np
import tin_scale_boundary_v14 as t
g=t.g;OUT=t.OUT/'numerical_audit'

def nc(a,b):
    if np.array_equal(a,b):return 1.
    a=a.astype(float);b=b.astype(float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/den,0,1)) if den else 0.

if __name__=='__main__':
    g.dump(OUT/'protocol.json',dict(created_utc=g.base.now(),repair='Equal nonzero binary fingerprints have exact NC=1;clip cosine to[0,1]. Same fixed calibration and tests;no retuning of method/scale.',
        reason='Raw floating cosine sometimes above1 or below1 for identical vectors;nextafter of rawmax falsely distinguishes identical fingerprints.',source_sha256=g.sha(__file__),original_protocol_sha256=g.sha(t.OUT/'protocol.json')))
    old=t.old;previous=g.read(old.OUT/'TIN/calibration.json');coords=dict(np.load(g.core.REF/'coordinates.npz'));tr={r:old.triangles(coords,r) for r in range(4)}
    dates=np.load(g.core.REF/'dates.npy');q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r');cal=q[(dates>=np.datetime64('2009-01-01'))&(dates<np.datetime64('2010-01-01'))];scale=g.read(g.core.REF/'extraction.json')['scale_factor']
    saved=np.load(t.OUT/'fingerprints.npz');rows=[];calibrations=[];summaries=[]
    for zscale in (.1,1.,10.):
        cf={r:[old.fingerprint(np.asarray(cal[i],float)*scale,coords,tr[r],previous['mean'],previous['std']/zscale)[0] for i in np.linspace(0,len(cal)-1,20,dtype=int)] for r in range(4)}
        negatives=[nc(cf[r][i],cf[r][(i+1)%20]) for r in range(4) for i in range(20)];threshold=float(np.nextafter(max(negatives),np.inf));calibrations.append(dict(zscale=zscale,threshold=threshold,negatives=negatives))
        for year in (2024,2025):
            for r in range(4):
                fps=saved[f'z{zscale}_{year}_r{r}'];other=saved[f'z{zscale}_{year}_r{(r+1)%4}']
                for j in range(20):
                    for kind,fp in [('self',fps[j]),('other_date',fps[(j+1)%20]),('other_region',other[j])]:
                        score=nc(fps[j],fp);rows.append(dict(zscale=zscale,year=year,region=r,index=j,kind=kind,score=score,paper_accepted=score>=.75,calibrated_accepted=score>=threshold,collision=bool(np.array_equal(fps[j],fp))))
        for kind in ('self','other_date','other_region'):
            rr=[r for r in rows if r['zscale']==zscale and r['kind']==kind];summaries.append(dict(zscale=zscale,kind=kind,n=len(rr),paper_accepted=sum(r['paper_accepted'] for r in rr),calibrated_accepted=sum(r['calibrated_accepted'] for r in rr),collisions=sum(r['collision'] for r in rr)))
    g.dump(OUT/'calibration.json',calibrations);g.write_csv(OUT/'detections.csv',rows);g.write_csv(OUT/'summary.csv',summaries);print(summaries)
