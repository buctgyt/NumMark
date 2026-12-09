#!/usr/bin/env python3
"""First science expansion: all nine existing candidates; no new watermark fit."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='4'
import csv,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import expand_regions_events_v3 as m
import science_extensions_v5 as s

b=m.b;OUT=m.ROOT/'results/rp1_science_extensions_v5';REG=m.ROOT/'configs/rp1/rp1_science_extensions_v5.json'


def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True);assert not REG.exists(),'Preserve completed or partial experiment'
    source=m.OUT/'Original_reference.json';ref=m.read(source)
    catalog=m.read(m.ROOT/'results/rp1_method_science_v4/saved_candidates.json')
    points=list(dict.fromkeys(r['point_id'] for r in catalog));dates=np.array(ref['dates']);weeks=np.array(ref['iso_weeks'])
    cfg=dict(created_utc=m.stamp(),reference_sha256=b.sha(source),candidate_catalog_sha256=b.sha(m.ROOT/'results/rp1_method_science_v4/saved_candidates.json'),points=points,
        eval_indices=[1253,1617],DMI='Frozen existing 1991-2020 ISO-week anomalies, symmetric >=.4/<=-.4, at least 8 consecutive weeks. Report retrospective labels and causal confirmation separately. BOM-inspired adaptation, not official IOD declarations; no gap filling.',
        relative_nino='Niño3.4 anomaly minus cosine-area-weighted 20S-20N tropical ocean anomaly; common frozen 1991-2020 ISO-week climate. Single scale sd(Niño)/sd(relative) fitted on 1990-2009. Weekly adapted index only, no RONI persistence claim.',
        PDO='OISST adaptation: equal mean of weekly sample dates per calendar month, not true daily-weighted monthly SST. Study North Pacific rectangle 20N-65N,110E-260E. Remove training calendar-month climatology and global mean anomaly; cosine-area EOF1 fitted 1990-2009. Freeze EOF and training PC SD, project later data; no candidate refit.',
        monthly_comparison='2014-02 through 2020-11 inclusive, only months whose represented weekly samples all fall within watermark coverage',
        temporal='Frozen regional weekly anomalies; lag1/4/8 correlation, demeaned unwindowed FFT energy shares in 2-8,8-52,>52 week bands. Diagnostic, not official climate metric.',
        local='pooled unweighted field |delta| q95/q99/q99.9, modified-cell RMS, maximum; existing field RMS remains distinct',
        acceptance='DMI label/confirmation changes explicitly counted; no invented continuous-index/PDO tolerance. No overall RP1 verdict from these diagnostics alone.',
        source_data_sha256=b.sha(m.ROOT/'data/processed/oisst_train_original.nc'),
        scripts={str(Path(p).relative_to(m.ROOT)):b.sha(p) for p in [__file__,s.__file__]},RP2=False)
    b.dump(REG,cfg)
    idx=np.load(b.ARRAYS/'ocean_indices.npy')
    with b.netCDF4.Dataset(m.ROOT/'data/processed/oisst_train_original.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False);x=np.asarray(v[:len(dates)]).reshape(len(dates),-1)[:,idx].astype(float)*.01
        lat=np.asarray(nc['lat'][:])[idx//360];lon=np.asarray(nc['lon'][:])[idx%360]
    w=np.cos(np.deg2rad(lat)).astype(float);trop=abs(lat)<=20;wt=w[trop]/w[trop].sum();tropical=x[:,trop]@wt
    train=(dates>='1990-01-01')&(dates<'2010-01-01');climate=(dates>='1991-01-01')&(dates<'2021-01-01')
    tc={int(k):float(tropical[climate&(weeks==k)].mean()) for k in np.unique(weeks)}
    ta=tropical-np.array([tc[int(k)] for k in weeks]);na=np.array(ref['regions']['nino34']['anomaly'])
    scale=float(na[train].std()/(na[train]-ta[train]).std());relative=scale*(na-ta)
    months=np.array([d[:7] for d in dates]);umonths=np.unique(months);groups=[np.flatnonzero(months==mth) for mth in umonths]
    monthly=np.stack([x[g].mean(axis=0) for g in groups]);mt=(umonths>='1990-01')&(umonths<'2010-01');calendar=np.array([int(k[5:])-1 for k in umonths])
    clim=np.stack([monthly[mt&(calendar==i)].mean(axis=0) for i in range(12)])
    anomaly=monthly-clim[calendar];anomaly-=((anomaly@w)/w.sum())[:,None]
    north=(lat>=20)&(lat<=65)&(lon>=110)&(lon<=260);wn=w[north];aw=anomaly[:,north]*np.sqrt(wn)
    gram=aw[mt]@aw[mt].T;vals,vec=eigh(gram,subset_by_index=[int(mt.sum())-1,int(mt.sum())-1]);mode=(aw[mt].T@vec[:,0])/np.sqrt(vals[0])
    # Deterministic sign only; cannot claim the sign agrees with an official series.
    if mode[np.argmax(abs(mode))]<0:mode=-mode
    pc=aw@mode;pc_scale=pc[mt].std();pc/=pc_scale
    projection=np.zeros(len(idx));projection[north]=np.sqrt(wn)*mode/pc_scale
    global_factor=projection.sum()
    valid_months=(umonths>='2014-02')&(umonths<='2020-11')
    assert all(np.all((g>=1253)&(g<1617)) for g,valid in zip(groups,valid_months) if valid)
    np.savez_compressed(OUT/'Original_models_and_indices.npz',dates=dates,months=umonths,relative_nino34=relative,relative_scale=scale,tropical_climatology=np.array([tc[int(k)] for k in range(1,54)]),pdo=pc,pdo_mode=mode,pdo_north_mask=north,pdo_train_month_mask=mt,pdo_scale=pc_scale,pdo_monthly_climatology_C=clim,pdo_projection=projection,pdo_global_factor=global_factor)
    dmi=np.array(ref['regions']['wtio']['anomaly'])-np.array(ref['regions']['setio']['anomaly'])
    ol,oc,oe=s.sustained_dmi(dmi);evslice=slice(1253,1617)
    zl,zc,_=s.sustained_dmi(dmi+np.zeros_like(dmi));assert np.array_equal(zl,ol) and np.array_equal(zc,oc)
    def event_dates(events):
        return [dict(**r,start_date=str(dates[r['start']]),end_date=str(dates[r['end']]),confirmed_date=str(dates[r['confirmed_at']])) for r in events if r['end']>=1253 and r['start']<1617]
    b.dump(OUT/'Original_DMI_events.json',event_dates(oe))
    rows=[];temporal=[];changed=[];events=[];local=[]
    for pid in points:
        series={name:np.array(r['series']).copy() for name,r in ref['regions'].items()};ct=tropical.copy();weekly_projection=np.zeros(len(dates));deltas=[]
        for row in [r for r in catalog if r['point_id']==pid]:
            start,stop=row['host'];d=m.old.load_data(start,stop);path=m.ROOT/row['file'];assert b.sha(path)==row['sha256']
            saved=b.read_nc(path,d);delta=saved-d['x'];deltas.append(delta.ravel())
            for rr in m.REGIONS:
                sel,rw=m.weights(d,rr);series[rr['id']][start:stop]+=rw@delta[sel]
            ct[start:stop]+=wt@delta[trop]
            weekly_projection[start:stop]=projection@delta-global_factor*(w@delta)/w.sum()
        ca={name:series[name]-np.array([r['climatology'][str(int(k))] for k in weeks]) for name,r in ref['regions'].items()}
        cdmi=ca['wtio']-ca['setio'];cl,cc,ce=s.sustained_dmi(cdmi)
        cr=scale*(ca['nino34']-(ct-np.array([tc[int(k)] for k in weeks])))
        cpc=pc+np.array([weekly_projection[g].mean() for g in groups])
        dr=cr[evslice]-relative[evslice];dp=cpc[valid_months]-pc[valid_months]
        rows.append(dict(point_id=pid,dmi_retrospective_label_changes=int(np.sum(cl[evslice]!=ol[evslice])),dmi_confirmation_changes=int(np.sum(cc[evslice]!=oc[evslice])),
            relative_nino34_mae_C=float(abs(dr).mean()),relative_nino34_max_C=float(abs(dr).max()),pdo_score_mae_train_sd=float(abs(dp).mean()),pdo_score_max_train_sd=float(abs(dp).max()),pdo_months=int(valid_months.sum()),continuous_verdict='容差待确定'))
        for label,a,z in [('retrospective',ol,cl),('confirmed',oc,cc)]:
            for i in np.flatnonzero(a[evslice]!=z[evslice])+1253:
                changed.append(dict(point_id=pid,kind=label,date=dates[i],original=int(a[i]),candidate=int(z[i]),original_dmi_C=float(dmi[i]),candidate_dmi_C=float(cdmi[i])))
        events.append(dict(point_id=pid,events=event_dates(ce)))
        for name,r in ref['regions'].items():
            original=s.temporal_diagnostics(np.array(r['anomaly'])[evslice]);candidate=s.temporal_diagnostics(ca[name][evslice])
            for metric,value in original.items():temporal.append(dict(point_id=pid,region=name,metric=metric,original=value,candidate=candidate[metric],difference=candidate[metric]-value))
        dd=np.concatenate(deltas);modified=dd!=0
        q=np.quantile(abs(dd),[.95,.99,.999]);local.append(dict(point_id=pid,q95_abs_C=float(q[0]),q99_abs_C=float(q[1]),q999_abs_C=float(q[2]),max_abs_C=float(abs(dd).max()),modified_fraction=float(modified.mean()),modified_only_rms_C=float(np.sqrt(np.mean(dd[modified]**2))) if modified.any() else 0.))
        np.savez_compressed(OUT/f'{pid}_indices.npz',DMI=cdmi,DMI_labels=cl,DMI_confirmed=cc,relative_nino34=cr,PDO=cpc)
        print(pid,rows[-1],flush=True)
    write_csv(OUT/'parameter_results.csv',rows);write_csv(OUT/'temporal_results.csv',temporal);write_csv(OUT/'local_distortion.csv',local)
    b.dump(OUT/'changed_DMI_labels.json',changed);b.dump(OUT/'candidate_DMI_events.json',events)
    b.dump(OUT/'verification.json',dict(status='COMPLETE',config_sha256=b.sha(REG),candidates=points,candidate_files_checked=63,Original_DMI_events=len(event_dates(oe)),DMI_label_change_rows=len(changed),Original_self_delta_zero=True,PDO_train_only=True,relative_scale_train_only=True,new_watermark_generated=False,daily_tasks=False,RP2=False))


if __name__=='__main__':run()
