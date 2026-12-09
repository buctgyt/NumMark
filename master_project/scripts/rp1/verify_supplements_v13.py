#!/usr/bin/env python3
"""Offline replay of official uncertainty supplementation and separate pilots."""
from datetime import date, timedelta
from io import BytesIO
import gzip
import hashlib
import struct
import numpy as np
from scipy.io import FortranFile
import grouped_budget_v13 as g
import independent_branches_v13 as pilot


def uncertainty():
    out=g.OUT/'weekly2022_uncertainty';summary=g.read(out/'summary.json');s=g.load_state('weekly_2022')
    for p,h in g.read(out/'plan.json')['source_sha256'].items():assert g.sha(g.ROOT/p)==h
    assert g.sha(out/'verified_error.npz')==summary['verified_error_sha256']
    assert g.sha(out/'effective_constraints.json')==summary['effective_constraints_sha256']
    errors=[];ssts=[]
    for day,source in zip(s['dates'],summary['sources']):
        path=g.ROOT/source['path'];assert g.sha(path)==source['sha256']
        stream=BytesIO(gzip.decompress(path.read_bytes()));records=[]
        for dtype in ('>i4','>f4','>f4'):
            length=struct.unpack('>I',stream.read(4))[0];buf=stream.read(length)
            assert struct.unpack('>I',stream.read(4))[0]==length
            records.append(np.frombuffer(buf,dtype=dtype))
        # Weekly files also carry a fourth ancillary record. Check its framing
        # without using it as an uncertainty/SST value.
        ancillary=0
        while marker:=stream.read(4):
            length=struct.unpack('>I',marker)[0];assert len(stream.read(length))==length
            assert struct.unpack('>I',stream.read(4))[0]==length;ancillary+=1
        assert ancillary==1
        head,raw,err=records;dd=date.fromisoformat(str(day))
        assert date(*map(int,head[:3]))==dd and date(*map(int,head[3:6]))==dd+timedelta(days=6)
        ssts.append(raw.reshape(180,360)[::-1].ravel()[s['c']['indices']])
        errors.append(err.reshape(180,360)[::-1].ravel()[s['c']['indices']])
    error=np.asarray(errors,dtype=float).T;difference=abs(np.asarray(ssts,dtype=float).T-s['q']*s['scale'])
    missing=~np.isfinite(s['sigma']);mask=missing&np.isfinite(error)&(error>=0)&(error<=1)&(difference<.01001)
    with FortranFile(g.core.V9/'weekly/sources/guess-oi.stat','r',header_dtype='>u4') as f:
        assert f.read_record('u1').tobytes().decode().strip()=='fg stand deviation'
        fg=f.read_reals('>f4').astype(float).reshape(180,360)[::-1].ravel()[s['c']['indices']]
    expected=s['sigma'].copy();values=fg[:,None]*np.sqrt(np.maximum(error,0));expected[mask]=values[mask]
    saved=np.load(out/'verified_error.npz')
    for key,value in [('sigma_C',expected),('recovered',mask),('binary_normalized_error',error),('SST_difference_C',difference)]:np.testing.assert_array_equal(saved[key],value)
    np.testing.assert_array_equal(saved['sigma_C'][~missing],s['sigma'][~missing])
    rows=g.read(out/'effective_constraints.json');assert len(rows)==81
    for row in rows:
        path=g.OUT/'runs/weekly_2022'/row['point']/f'r{row["repeat"]:03d}'
        assert g.sha(path/'metrics.json')==row['original_metrics_sha256'];old=g.read(path/'metrics.json')
        q=g.base.load_candidate(path,s['q']);changed=q!=s['q'];delta=abs(q.astype(np.int64)-s['q'].astype(np.int64))*s['scale']
        unknown=np.count_nonzero(changed&~np.isfinite(expected));violate=np.count_nonzero(changed&np.isfinite(expected)&(delta>=expected))
        assert unknown==row['missing_uncertainty_modified'] and violate==row['uncertainty_violations']
        ok=not(unknown or violate or old['invalid_range']);gate=bool(ok and old['detected'] and not old['correct_Original_accept'] and not old['null_accepted'])
        assert ok==row['input_constraints_met'] and gate==row['observed_gate']
        assert (old['observed_gate'],old['missing_uncertainty_modified'],old['uncertainty_violations'])==(row['initial_gate'],row['initial_missing'],row['initial_violations'])
    result=dict(status='VERIFIED',official_files=52,artifact_constraints=81,previous_valid_unchanged=True,recovered=int(mask.sum()),remaining_missing=int(np.count_nonzero(~np.isfinite(expected))),initial_gate=sum(r['initial_gate'] for r in rows),effective_gate=sum(r['observed_gate'] for r in rows))
    g.dump(out/'verification.json',result);return result


def pilots():
    for name in ('TIN','MUSE'):
        for p,h in g.read(pilot.OUT/name/'protocol.json')['source_sha256'].items():assert g.sha(g.ROOT/p)==h
    out=pilot.OUT/'TIN';cal=g.read(out/'calibration.json');coords=dict(np.load(g.core.REF/'coordinates.npz'));fp=np.load(out/'fingerprints.npz')
    scale=g.read(g.core.REF/'extraction.json')['scale_factor'];count=0
    for year in (2024,2025):
        raw=np.load(g.OUT/f'data/daily_{year}/original.npy');idx=np.linspace(0,len(raw)-1,20,dtype=int)
        for region in range(4):
            tri=pilot.triangles(coords,region)
            for j,i in enumerate(idx):
                feature,bins=pilot.fingerprint(raw[i].astype(float)*scale,coords,tri,cal['mean'],cal['std'])
                np.testing.assert_array_equal(feature,fp[f'{year}_r{region}'][j]);count+=1
    detections=g.core.rows(out/'detections.csv');assert len(detections)==480
    for r in detections:
        year,region=int(r['year']),int(r['region']);dates=np.load(g.OUT/f'data/daily_{year}/dates.npy');idx=np.linspace(0,len(dates)-1,20,dtype=int);j=list(dates[idx].astype(str)).index(r['date'])
        a=fp[f'{year}_r{region}'][j]
        b=a if r['kind']=='self' else fp[f'{year}_r{region}'][(j+1)%20] if r['kind']=='other_date' else fp[f'{year}_r{(region+1)%4}'][j]
        score=pilot.nc(a,b);assert score==float(r['score'])
        assert str(score>=.75)==r['paper_threshold_accept'] and str(score>=cal['threshold'])==r['calibrated_accept']
    out=pilot.OUT/'MUSE';generator=np.load(out/'generator.npz');ch=np.linalg.cholesky(generator['covariance']);cal=g.read(out/'calibration.json')
    def draw(seed,n):return np.rint((np.random.default_rng(seed).standard_normal((n,30))@ch.T+generator['mean'])/.01).astype(np.int16)
    for i,score in enumerate(cal['scores']):
        key=hashlib.sha256(f'v13/MUSE/cal/{i}'.encode()).digest();assert float(pilot.muse_score(draw(13000+i,512),key).mean())==score
    rows=g.core.rows(out/'results.csv')
    for m in (2,4):
        for i in range(3):
            data=np.load(out/f'm{m}_r{i}.npz');pool=draw(23000+i,512*m).reshape(512,m,30);np.testing.assert_array_equal(data['candidate_pool'],pool)
            key=hashlib.sha256(f'v13/MUSE/test/{i}'.encode()).digest();scores=pilot.muse_score(pool.reshape(-1,30),key).reshape(512,m)
            rng=np.random.default_rng(34000+i);chosen=np.array([rng.choice(np.flatnonzero(r==r.max())) for r in scores])
            np.testing.assert_array_equal(chosen,data['selected_indices']);np.testing.assert_array_equal(data['marked'],pool[np.arange(512),chosen]);np.testing.assert_array_equal(data['unmarked'],pool[:,0])
            for r in (r for r in rows if int(r['candidates'])==m and int(r['repeat'])==i):
                a=data['unmarked'] if r['kind']=='generated_unmarked' else data['marked'];k=hashlib.sha256(key+b'wrong').digest() if r['kind']=='wrong_key' else key
                score=float(pilot.muse_score(a,k).mean());assert score==float(r['score']) and str(score>=cal['threshold'])==r['accepted']
                assert int(np.count_nonzero((a<-300)|(a>4500)))==int(r['invalid_temperature_values'])
                assert float(a.mean()*.01)==float(r['mean_C']) and float(a.std()*.01)==float(r['std_C'])
                assert float(np.sqrt(np.mean(np.diff(a.astype(float)*.01,axis=1)**2)))==float(r['lag1_difference_RMS_C'])
    result=dict(status='VERIFIED',TIN_fingerprint_replays=count,TIN_detection_replays=480,MUSE_pool_and_selection_replays=6,MUSE_detection_replays=18,MUSE_calibration_replays=20,scope='mechanism pilots only; full annual science not evaluated')
    g.dump(g.OUT/'remaining10/pilot_verification.json',result);return result


if __name__=='__main__':
    print('uncertainty',uncertainty(),flush=True)
    print('pilots',pilots(),flush=True)
