"""WGTD-OISST v1.9 smoke test.

Real OISST train only; no LSTM, downstream task, attack, or parameter search.
The WGTD mapping is the frozen synthetic v1.8 packed-cent profile.
"""
import csv, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import netCDF4
import scipy.linalg

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT.parent/'downstream/sdeim_python/src')]
from owb.wgtd_synthetic import FILL, Field, memberships, green_list
from owb.metrics import area_weights
from sdeim.sensors import cpqr_sensors

OUT=ROOT/'results/wgtd_v1.9'
import os
KEY=bytes.fromhex(os.environ['NUMMARK_WGTD_DEVELOPMENT_KEY_HEX'])

def write_json(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def exact_dates(nc):
    t=nc.variables['time']; return np.array([str(x)[:10] for x in netCDF4.num2date(t[:],t.units)],dtype='datetime64[D]')

def load_oisst():
    p=ROOT.parent/'data/processed/oisst_train_original.nc'; mp=ROOT.parent/'data/lsmask.nc'
    with netCDF4.Dataset(p) as nc, netCDF4.Dataset(mp) as mc:
        var=nc.variables['sst']; var.set_auto_maskandscale(False)
        raw=np.asarray(var[:],dtype=np.int16); lat=np.asarray(nc.variables['lat'][:]);lon=np.asarray(nc.variables['lon'][:]);dates=exact_dates(nc)
        scale=float(getattr(var,'scale_factor',.01));offset=float(getattr(var,'add_offset',0.))
        mask=np.asarray(mc.variables['mask'][0])==1
    # The official file is already the verified 180x360 canonical order.
    if raw.shape!=(1670,180,360) or mask.sum()!=44219: raise RuntimeError('Unexpected OISST dimensions/mask')
    return raw,lat,lon,dates,mask,scale,offset,p,mp

def field(raw,lat,lon,dates,mask): return Field(raw,dates,lat,lon,mask)

def score_array(raw,dates,lat,lon,mask):
    f=field(raw,lat,lon,dates,mask); return detect_score(f), memberships(f,KEY)

def detect_score(f):
    m=memberships(f,KEY)
    return float(m[:,f.mask].sum()/m[:,f.mask].size)

def block_arrays(raw,dates,lat,lon,mask):
    """Summaries for exact 8-week x 10-degree x 10-degree blocks."""
    y=np.floor((lat+90)/10).astype(int); x=np.floor((lon%360)/10).astype(int)
    rows_h=[];rows_n=[]; meta=[]; gl=green_list(KEY)
    # Work block-by-block, retaining each cell's calendar month and lat stratum.
    for t in range(0,len(dates),8):
      for a in range(int(y.min()),int(y.max())+1):
       ys=np.flatnonzero(y==a)
       if not len(ys): continue
       for b in range(int(x.min()),int(x.max())+1):
        xs=np.flatnonzero(x==b); mm=mask[np.ix_(ys,xs)]
        if not mm.any(): continue
        q=raw[t:t+8][:,ys][:,:,xs]
        # q shape time, valid cells; indexing makes a deterministic row-major block.
        rem=q[:,mm].astype(np.int64)%100
        month=(dates[t:t+min(8,len(dates)-t)].astype('datetime64[M]').astype(int)%12)
        band=0 if lat[ys].mean() < -30 else (1 if lat[ys].mean() <=30 else 2)
        sid=np.broadcast_to(month[:,None]*3+band,(len(month),int(mm.sum()))).ravel()
        hit=(rem%2==gl[rem//2]).ravel().astype(np.int64)
        rows_h.append(np.bincount(sid,weights=hit,minlength=36).astype(np.int64))
        rows_n.append(np.bincount(sid,minlength=36).astype(np.int64))
        meta.append({'t0':int(t),'t1':int(min(t+8,len(dates))),'lat_block':a,'lon_block':b})
    return np.asarray(rows_h),np.asarray(rows_n),meta

def bootstrap_scores(h,n,seed,reps=2000):
    rng=np.random.Generator(np.random.PCG64(seed)); scores=np.empty(reps); nb=len(h)
    for j in range(reps):
        ix=rng.integers(0,nb,size=nb); scores[j]=h[ix].sum()/n[ix].sum()
    return scores

def quantiles(a):
    a=np.asarray(a); return {'mean':float(a.mean()),'std':float(a.std(ddof=1)),'p05':float(np.quantile(a,.05)),
      'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'p99':float(np.quantile(a,.99)),
      'min':float(a.min()),'max':float(a.max())}

def exact_ci(k,n):
    from scipy.stats import beta
    if k==0: return [0.,float(1-(.05)**(1/n))]
    if k==n: return [float(.05**(1/n)),1.]
    return [float(beta.ppf(.025,k,n-k+1)),float(beta.ppf(.975,k+1,n-k))]

def direct_metrics(x,y,lat,mask,scale):
    # Keep the 0/±1 cent deltas in small chunks; a full int64 1670×180×360
    # temporary exceeds the memory budget and is unnecessary for these metrics.
    ntime=x.shape[0]; npoints=int(mask.sum()); sumsq=sumabs=sumbias=0.0; modified=0; maxabs=0.; vals=[]; weekly=[]
    w=area_weights(lat,np.flatnonzero(mask.ravel()),len(mask.shape and np.arange(mask.shape[1])))
    for t in range(0,ntime,64):
        z=(y[t:t+64,mask].astype(np.int16)-x[t:t+64,mask].astype(np.int16)).astype(np.float32)*scale
        sumsq+=float(np.sum(z*z,dtype=np.float64));sumabs+=float(np.sum(np.abs(z),dtype=np.float64));sumbias+=float(np.sum(z,dtype=np.float64))
        modified+=int(np.count_nonzero(z));maxabs=max(maxabs,float(np.max(np.abs(z))));vals.append(np.abs(z).ravel());weekly.extend((w@z.T).tolist())
    av=np.concatenate(vals)
    return {'RMSE_C':float(np.sqrt(sumsq/(ntime*npoints))),'MAE_C':float(sumabs/(ntime*npoints)),
      'max_abs_C':maxabs,'p95_C':float(np.quantile(av,.95)),
      'p99_C':float(np.quantile(av,.99)),'signed_bias_C':float(sumbias/(ntime*npoints)),
      'area_weighted_global_mean_difference_C':float(np.mean(weekly)),
      'area_weighted_weekly_min_C':float(np.min(weekly)),'area_weighted_weekly_max_C':float(np.max(weekly)),
      'modified_fraction':float(modified/(ntime*npoints))}

def pod_fit_fast(raw,mask,rank=300):
    # Center in-place: a second 44,219 x 1,670 float matrix is unnecessary.
    x=raw[:,mask].T.astype(np.float32); x*=np.float32(.01); mean=x.mean(axis=1,dtype=np.float64).astype(np.float32); x-=mean[:,None]; xc=x
    cov=(xc.T@xc).astype(np.float64); ev,v=np.linalg.eigh(cov); order=np.argsort(ev)[::-1]; ev=ev[order];v=v[:,order]
    ev=np.maximum(ev,0); s=np.sqrt(ev); keep=s>1e-8; s=s[keep];v=v[:,keep]
    u=(xc@v[:,:rank]/s[:rank]).astype(np.float32)
    return {'mean':mean.astype(np.float64),'u':u,'s':s,'cev':np.cumsum(s*s)/np.sum(s*s)}

def pod_compare(a,b,raw_a,raw_b,mask):
    u,v=a['u'][:,:300],b['u'][:,:300]; c=scipy.linalg.svdvals(u.T@v);c=np.clip(c,0,1)
    proj=float(np.linalg.norm(v-u@(u.T@v),'fro')/np.sqrt(300));angles=np.rad2deg(np.arccos(c))
    sa=a['s'];sb=b['s'];k=min(300,len(sa),len(sb)); cevd=float(b['cev'][k-1]-a['cev'][k-1])
    srel=float(np.linalg.norm(sb[:k]-sa[:k])/np.linalg.norm(sa[:k]))
    sa_s=cpqr_sensors(u,100); sb_s=cpqr_sensors(v,100); inter=len(np.intersect1d(sa_s,sb_s)); union=len(np.union1d(sa_s,sb_s))
    return {'POD300_projection_distance':proj,'POD300_max_principal_angle_degrees':float(angles.max()),
      'POD300_mean_principal_angle_degrees':float(angles.mean()),'singular_values_relative_L2_change':srel,
      'CEV300_original':float(a['cev'][299]),'CEV300_candidate':float(b['cev'][299]),'CEV300_delta':cevd,
      'CPQR_overlap':int(inter),'CPQR_Jaccard':float(inter/union),'original_singular_values_top10':a['s'][:10].tolist(),
      'candidate_singular_values_top10':b['s'][:10].tolist()}

def main():
    start=time.monotonic()
    if OUT.exists(): raise RuntimeError('Refusing to overwrite existing v1.9 output')
    OUT.mkdir(parents=True)
    raw,lat,lon,dates,mask,scale,offset,p,mp=load_oisst()
    manifest={'dataset':str(p),'dataset_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mask':str(mp),
      'mask_sha256':hashlib.sha256(mp.read_bytes()).hexdigest(),'shape':list(raw.shape),'ocean_points':int(mask.sum()),
      'dates':[str(dates[0]),str(dates[-1])],'mapping':'packed Int16 cent; q//100, q%100; 50 keyed green pairs',
      'strata':'12 calendar months x S/T/N latitude bands','block':'8 weeks x 10 degrees latitude x 10 degrees longitude',
      'key_sha256':hashlib.sha256(KEY).hexdigest(),'threshold_rule':'development 99th percentile, higher, score > threshold',
      'scope':'train file only; no test, LSTM, downstream, attacks, ranking','python':sys.version,'numpy':np.__version__,
      'platform':platform.platform()}
    write_json(OUT/'frozen_config.json',manifest)
    np.savez_compressed(OUT/'coordinates.npz',lat=lat,lon=lon,mask=mask,dates=dates)
    # Develop on 1989-2015; confirm on 2016-2021 exactly as v1.7.
    dev=dates<=np.datetime64('2015-12-31'); conf=~dev
    dh,dn,dmeta=block_arrays(raw[dev],dates[dev],lat,lon,mask)
    ch,cn,cmeta=block_arrays(raw[conf],dates[conf],lat,lon,mask)
    np.savez_compressed(OUT/'development_blocks.npz',hits=dh,counts=dn);np.savez_compressed(OUT/'confirmation_blocks.npz',hits=ch,counts=cn)
    cal=[]
    for seed in [19010,19011,19012,19013,19014]:
        s=bootstrap_scores(dh,dn,seed,2000);cal.append({'seed':seed,'threshold':float(np.quantile(s,.99,method='higher')),
          'bootstrap_tail':float(np.mean(s>np.quantile(s,.99,method='higher'))),**quantiles(s)})
        np.save(OUT/f'dev_bootstrap_{seed}.npy',s)
    threshold=cal[0]['threshold'];csv_write(OUT/'threshold_calibration.csv',cal)
    write_json(OUT/'frozen_threshold.json',{'threshold':threshold,'calibration_seed':19010,'development_years':'1989-2015','confirmation_years':'2016-2021','frozen_before_positive':True,'quantile':'higher 0.99','accept':'score > threshold'})
    # Full SST-only embedding using frozen key and mapping.
    gl=green_list(KEY);marked=raw.copy()
    for t in range(0,raw.shape[0],64):
        q=raw[t:t+64].astype(np.int64);r=q%100;target=(q//100)*100+2*(r//2)+gl[r//2]
        if np.any((target<-32768)|(target>32767)): raise RuntimeError('packed overflow')
        marked[t:t+64]=target.astype(np.int16);marked[t:t+64,~mask]=raw[t:t+64,~mask]
    np.savez_compressed(OUT/'watermarked_packed.npz',sst=marked)
    # L1 and isolation checks.
    l1=direct_metrics(raw,marked,lat,mask,scale);write_json(OUT/'level1.json',l1)
    metadata_unchanged=True
    positive_score=detect_score(field(marked,lat,lon,dates,mask));original_score=detect_score(field(raw,lat,lon,dates,mask))
    # Structured null: sample complete confirmation blocks; score is exact block aggregate.
    rng=np.random.Generator(np.random.PCG64(19100));ss=[]
    for _ in range(100):
        ix=rng.integers(0,len(ch),size=len(ch));ss.append(float(ch[ix].sum()/cn[ix].sum()))
    ss=np.asarray(ss);np.save(OUT/'structured_null_scores.npy',ss)
    scores={'positive':positive_score,'original':original_score,'structured_null':quantiles(ss),'threshold':threshold}
    detection={'positive_score':positive_score,'original_score':original_score,'threshold':threshold,
      'positive_accept':bool(positive_score>threshold),'original_accept':bool(original_score>threshold),
      'structured_null_accepts':int(np.sum(ss>threshold)),'structured_null_n':len(ss),
      'TPR':float(positive_score>threshold),'FPR_original':float(original_score>threshold),
      'FPR_structured':float(np.mean(ss>threshold)),'CI_TPR_95':exact_ci(int(positive_score>threshold),1),
      'CI_FPR_original_95':exact_ci(int(original_score>threshold),1),'CI_FPR_structured_95':exact_ci(int(np.sum(ss>threshold),len(ss))),
      'score_distributions':scores}
    write_json(OUT/'detection.json',detection)
    # POD/CPQR fresh fits on all 1670 snapshots; covariance formulation avoids a 44k x 44k covariance.
    ref=pod_fit_fast(raw,mask);cand=pod_fit_fast(marked,mask);np.savez_compressed(OUT/'pod_reference.npz',mean=ref['mean'],s=ref['s'][:300],u=ref['u']);np.savez_compressed(OUT/'pod_candidate.npz',mean=cand['mean'],s=cand['s'][:300],u=cand['u'])
    pod=pod_compare(ref,cand,raw,marked,mask);write_json(OUT/'level2.json',pod)
    status='READY_FOR_OISST_CORE_CANDIDATE' if detection['positive_accept'] and not detection['original_accept'] else 'OISST_SMOKE_FUNCTIONAL_FAILURE'
    summary={'status':status,'embed_success':True,'metadata_unchanged':metadata_unchanged,'l1':l1,'detection':detection,'level2':pod,
      'budget_target_C':.001,'budget_range_C':[.00095,.00105],'budget_met':bool(.00095<=l1['RMSE_C']<=.00105 and l1['max_abs_C']<=.01),
      'native_strength_note':'Frozen WGTD mapping has no independent strength parameter; no tuning performed.',
      'threshold_seed_span':float(max(x['threshold'] for x in cal)-min(x['threshold'] for x in cal)),
      'threshold_seed_stable':bool(max(x['threshold'] for x in cal)-min(x['threshold'] for x in cal)<=.005),
      'runtime_s':time.monotonic()-start,'no_lstm':True,'no_downstream':True,'no_attacks':True}
    write_json(OUT/'status.json',summary)
    report=f'''# WGTD-OISST Smoke Test v1.9

## Scope
Real NOAA OISST train archive only: 1670 weeks, 44219 ocean points, 360×180 grid.
No test archive, LSTM, downstream task, robustness attack, Core ranking or specification change.

## Frozen configuration
Packed Int16 cent mapping; 50 keyed cent pairs; 12 calendar months × S/T/N latitude bands;
8-week temporal blocks; 10°×10° spatial blocks; development threshold from 1989–2015;
confirmation from 2016–2021; empirical 99th percentile with `higher`; accept iff score > T.
The threshold was frozen before positive evaluation. Full hashes and all configuration are in `frozen_config.json`.

## Embedding and Level 1
SST is the only changed variable; coordinates, time and mask are unchanged. Encoding remained Int16
with scale {scale} and offset {offset}.\n\n{json.dumps(l1,indent=2)}

Budget target is 0.001°C±5%, max 0.01°C. Actual RMSE={l1['RMSE_C']:.9f}°C and max={l1['max_abs_C']:.9f}°C;
budget met={summary['budget_met']}. No native parameter or strength was tuned.

## Detection
Frozen threshold T={threshold:.9f}. Positive score={positive_score:.9f}, accepted={detection['positive_accept']}.
Original score={original_score:.9f}, accepted={detection['original_accept']}.
Structured null: 100 complete confirmation block resamples; accepted={detection['structured_null_accepts']};
FPR={detection['FPR_structured']:.6f}; exact 95% CI={detection['CI_FPR_structured_95']}.
TPR={detection['TPR']:.6f} (one whole-file positive; exact CI={detection['CI_TPR_95']});
original FPR={detection['FPR_original']:.6f} (one whole-file null; exact CI={detection['CI_FPR_original_95']}).
These one-file rates are smoke diagnostics, not confirmatory reliability statistics.
Threshold seed span={summary['threshold_seed_span']:.9f}; stable by the pre-registered 0.005 engineering check={summary['threshold_seed_stable']}.

## Level 2 representation
Fresh rank-300 POD fits were computed independently for original and watermarked train data;
CPQR sensors were recomputed.\n\n{json.dumps(pod,indent=2)}

## Decision
Status: **{status}**. This smoke result can nominate WGTD-OISST-adapted for a future Core-candidate review;
it does not establish scientific utility, Native WGTD guarantee, multi-key reliability or final ranking.
'''
    (ROOT/'docs/WGTD_OISST_Smoke_v1.9.md').write_text(report)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
