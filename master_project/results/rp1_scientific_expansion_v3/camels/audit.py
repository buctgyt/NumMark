"""Independent artifact checks; does not re-fit or change the frozen task."""
from pathlib import Path
import hashlib,json,sys,zlib
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.rp1 import prepare_camels_v3 as m
a=dict(np.load(m.DERIVED/'prepared.npz',allow_pickle=False))
model=dict(np.load(m.DERIVED/'model.npz',allow_pickle=False))
manifest=json.loads((m.RAW/'source_manifest.json').read_text())
for r in manifest['members']:
    data=(m.RAW/'members'/r['member']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==r['sha256']
    assert zlib.crc32(data)&0xffffffff==r['zip_crc32']
source={}
for r in manifest['selected_basins']:
    path=m.RAW/'members'/r['streamflow'];raw=np.loadtxt(path,dtype=str)
    area=float((m.RAW/'members'/r['forcing']).read_text().splitlines()[2])
    # Independently expressed conversion, as in the scientific loader: cfs->mm^3/s /m^2->mm/day.
    q=raw[:,4].astype(float)*28316846.592*86400/(area*1e6)
    dates=np.array([f'{int(y):04d}-{int(mo):02d}-{int(d):02d}' for y,mo,d in raw[:,1:4]])
    source[r['station_id']]=dict(zip(dates,q))
last={}
for i,s in enumerate(a['row_ids']):
    basin,start,end=str(s).split('/');start=np.datetime64(start);end=np.datetime64(end)
    assert int((end-start).astype(int))==32
    if basin in last:assert start>last[basin]
    last[basin]=end
    assert np.isclose(a['target'][i],source[basin][str(end)],rtol=1e-13)
    for j in range(32):assert np.isclose(a['values'][i,j,5],source[basin][str(start+np.timedelta64(j,'D'))],rtol=1e-13)
    boundary=[('1980-01-01','2000-01-01'),('2000-01-01','2005-01-01'),('2005-01-01','2010-01-01'),('2010-01-01','2015-01-01')][a['split'][i]]
    assert np.datetime64(boundary[0])<=start<=end<np.datetime64(boundary[1])
clean=m.evaluate();v=a['split']==3
f=m.features(a['values'][v]);z=np.c_[np.ones(v.sum()),(f-model['mean'])/model['scale']]
assert np.array_equal(clean['prediction'],np.maximum(z@model['weights'],0))
candidate=a['values'].copy();candidate[v,-1,5]+=.1
changed=m.evaluate(candidate_values=candidate)
assert not np.array_equal(clean['prediction'],changed['prediction'])
assert np.array_equal(m.evaluate(phase='calibration')['prediction'],m.evaluate(candidate_values=candidate,phase='calibration')['prediction'])
out={'all_checks_pass':True,'checks':['all original member SHA256/CRC','all 6706 next-day labels independently rejoined to original source','all 214592 input-flow observations independently unit-converted','within-basin 33-day input+label disjointness','all split time boundaries','stored fixed model predictions','candidate input affects recomputed task','validation-only mutation cannot change calibration predictions'],'source_members':len(manifest['members']),'windows':len(a['values']),'validation_basins':len(np.unique(a['basin_id'][v])),'changed_prediction_count':int((clean['prediction']!=changed['prediction']).sum())}
(m.OUT/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
