"""Integration checks: original detector fixtures, geometry, and time completeness."""
import calibrate_detection_v3 as c
import evaluate_detection_science_v3 as s
import contextlib,io,json
import numpy as np
from datetime import date,timedelta
from pathlib import Path


def main():
    d=c.b.inputs();a=np.full((52,64800),np.nan);a[:,d['idx']]=d['x'].T;a=a.reshape(52,180,360)[:,::-1,:]
    emb=c.ST_MODULE('watermark_embedding_sst')
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        pts=emb.extract_candidate_points(a,d['lon'],d['lat'][::-1],None,d['mask'][::-1])
    pa,pb=c.fast_anchors(pts);old=json.loads((c.PILOT/'pilot_v1/st_reference.json').read_text())
    assert list(pa)==old['Pa'] and list(pb)==old['Pb']
    small=pts[::97];assert c.fast_anchors(small)==emb.find_Pa_Pb(small)
    fixture=c.PILOT/'pilot_v1/points/p027/candidate.nc'
    with c.b.netCDF4.Dataset(fixture) as nc:
        a=np.asarray(nc['sst'][:]);lat=np.asarray(nc['latitude'][:]);lon=np.asarray(nc['longitude'][:])
    # Fresh wrong public reference, not used by calibration or validation draws.
    pa,pb=[20.5,30.5],[200.5,-40.5];ext=c.ST_MODULE('watermark_extraction_sst')
    with (c.OUT/'native_extra_equivalence.log').open('w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        native=ext.qim_extract(str(c.PILOT/'pilot_v1/st_public_length.bin'),str(fixture),'sst',pa,pb,.1,str(c.OUT/'native_extra_equivalence.csv'))
    fast=c.st_decode(c.st_features(a,lat,lon),pa,pb,.1);assert fast.tolist()==native
    # Complete seasonal grouping must reject a missing Sunday, not pool by name.
    dates=[];day=date(2014,12,7)
    while day<date(2015,3,1):dates.append(day);day+=timedelta(days=7)
    z=np.zeros(len(dates));full=s.sup.seasonal_metrics(z,z,dates);assert full['complete_season_count']==1
    missing=s.sup.seasonal_metrics(z[1:],z[1:],dates[1:]);assert missing['complete_season_count']==0
    x=s.load_data(1305,1357);assert x['x'].shape==(44219,52)
    c.b.START,c.b.STOP=1305,1357;y=s.load_data(1253,1305);assert np.array_equal(y['x'],d['x'])
    c.b.START,c.b.STOP=1253,1305
    c.b.dump(c.OUT/'integration_tests.json',dict(status='PASS',checks=['full pilot anchors equal native saved anchors','subsample farthest-pair search equals native function','fresh wrong-reference ST bit equality','incomplete DJF rejected','extension field maps exactly to frozen Original anomalies']))
    print('Integration PASS',flush=True)

if __name__=='__main__':main()
