"""Event-only RP1 extensions: relative-Nino persistent states and weekly grid events."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='2'
import json,csv
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import expand_regions_events_v3 as prior
from science_extensions_v5 import sustained_dmi
b=prior.b;ROOT=prior.ROOT;OUT=ROOT/'results/rp1_event_state_completion_v1';REG=ROOT/'configs/rp1/rp1_event_state_completion_v1.json'
START,STOP=1253,1617

def dump(p,x):b.dump(p,x)
def savecsv(p,rows):
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rolling(x,n):
    out=np.full(x.shape,np.nan,dtype=float)
    # Direct window summation avoids cumulative roundoff shifting exact threshold ties.
    out[n-1:]=sum(x[i:len(x)-n+1+i] for i in range(n))/n
    return out

def state_metrics(a,z):
    valid=np.isfinite(a)&np.isfinite(z);a=np.asarray(a)[valid];z=np.asarray(z)[valid]
    out=dict(samples=int(len(a)),changes=int(np.sum(a!=z)),change_fraction=float(np.mean(a!=z)),
        original_event_samples=int(np.sum(a!=0)),original_non_event_samples=int(np.sum(a==0)),
        false_event_samples=int(np.sum((a==0)&(z!=0))),missed_event_samples=int(np.sum((a!=0)&(z==0))),
        opposite_sign_samples=int(np.sum(a*z<0)))
    out['false_event_rate']=out['false_event_samples']/out['original_non_event_samples'] if out['original_non_event_samples'] else None
    out['missed_event_rate']=out['missed_event_samples']/out['original_event_samples'] if out['original_event_samples'] else None
    out['label_status']='证据不足' if not out['original_event_samples'] or not out['original_non_event_samples'] else '满足' if out['changes']==0 else '不满足'
    return out

def spatial_components(states,indices,areas):
    """4-connected patches; periodic longitude, no latitude wrapping."""
    grid=np.zeros((180,360),bool);grid.flat[indices]=states
    labels,n=label(grid);parent=np.arange(n+1)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,z in zip(labels[:,0],labels[:,-1]):
        if a and z:parent[root(int(z))]=root(int(a))
    mapping=np.array([root(i) for i in range(n+1)])
    cell_ids=mapping[labels.ravel()[indices]];sums=np.bincount(cell_ids,weights=areas,minlength=n+1);sums[0]=0
    return int(np.count_nonzero(sums)),float(sums.max(initial=0))

def run():
    OUT.mkdir(exist_ok=True);assert not REG.exists(),'Do not overwrite the recorded experiment'
    ref=prior.read(prior.OUT/'Original_reference.json');dates=np.array(ref['dates']);weeks=np.array(ref['iso_weeks']);cat=prior.read(ROOT/'results/rp1_method_science_v4/saved_candidates.json')
    points=list(dict.fromkeys(r['point_id'] for r in cat));idx=np.load(b.ARRAYS/'ocean_indices.npy')
    cfg=dict(points=points,source='existing weekly OISST, native 1 degree ocean grid; same 63 archived files, no new watermark',
        eval_indices=[START,STOP],new_continuous_metrics=False,RP2=False,
        relative_state=dict(source='https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/',
            definition='Monthly Nino3.4 anomaly minus 20S-20N tropical anomaly, centered three-month mean, scaled by std(three-month Nino)/std(three-month relative) in 1991-2020 Original. >=+.5 / <=-.5; >=5 successive overlapping seasons. No rounding before comparison.',
            adaptation='OISST weekly samples averaged by calendar month, fixed 1991-2020 climate/scale; not ERSSTv6 official RONI or coupled atmosphere diagnosis.',
            context='Outside marked 2014-2020 coverage uses Original. Primary label comparisons only Jul2014-Jun2020, whose +/-4 centers and 3-month dependencies lie fully within marked complete months Feb2014-Nov2020. Event endpoint differences only for complete interior episodes.',
            confirmation='Retrospective labels use future persistence. Causal confirmed state begins on fifth season; center-month season only available after following month ends.'),
        grid_state=dict(definition='Per-cell Original 1991-2020 ISO-week climatology; trailing 4-week anomaly > Original same-ISO-week q90 of trailing values. All ocean cells, all weeks. Study-defined weekly diagnostic, not Hobday MHW.',
            context='First 3 trailing windows retain unmarked Original history; report pure-marked weeks separately.',components='4-neighbor connectivity, periodic longitude; area from exact 1-degree spherical latitude bounds.',
            decision='Strict label equality; false-event rate denominator Original non-event cells, miss rate denominator Original event cells; area/patch size ancillary, no new continuous tolerance.'),
        candidate_catalog_sha256=b.sha(ROOT/'results/rp1_method_science_v4/saved_candidates.json'),source_sha256=b.sha(ROOT/'data/processed/oisst_train_original.nc'),script_sha256=b.sha(__file__))
    dump(REG,cfg)
    with b.netCDF4.Dataset(ROOT/cfg['source'].split(',')[0]) if False else b.netCDF4.Dataset(ROOT/'data/processed/oisst_train_original.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False);x=np.asarray(v[:]).reshape(len(dates),-1)[:,idx].astype(float)*.01
        lat=np.asarray(nc['lat'][:],float)[idx//360];lon=np.asarray(nc['lon'][:],float)[idx%360]
    climate=(dates>='1991-01-01')&(dates<'2021-01-01');weights=np.cos(np.deg2rad(lat));trop=abs(lat)<=20;nino=(abs(lat)<=5)&(lon>=190)&(lon<=240)
    series=np.column_stack([x[:,nino]@weights[nino]/weights[nino].sum(),x[:,trop]@weights[trop]/weights[trop].sum()])
    months=np.array([d[:7] for d in dates]);unique=np.unique(months);groups=[np.flatnonzero(months==s) for s in unique];mm=np.array([series[g].mean(axis=0) for g in groups]);monthid=np.array([int(d[5:])-1 for d in unique]);base=(unique>='1991-01')&(unique<='2020-12')
    clim_month=np.array([mm[base&(monthid==k)].mean(axis=0) for k in range(12)])
    aa=mm-clim_month[monthid];tri=rolling(aa,3)[2:];centers=unique[1:-1];raw=tri[:,0]-tri[:,1];bb=(centers>='1991-01')&(centers<='2020-12')
    scale=float(tri[bb,0].std()/raw[bb].std());original_relative=raw*scale
    ol,oc,oe=sustained_dmi(original_relative,.5,5);eligible=(centers>='2014-07')&(centers<='2020-06')
    def event_dates(events):
        return [dict(**e,start_season_center=str(centers[e['start']]),end_season_center=str(centers[e['end']]),confirmed_season_center=str(centers[e['confirmed_at']]),
             fully_marked_interval=bool(centers[e['start']]>'2014-03' and centers[e['end']]<'2020-10')) for e in events if centers[e['end']]>='2014-07' and centers[e['start']]<='2020-06']
    dump(OUT/'Original_relative_events.json',event_dates(oe));np.savez(OUT/'relative_reference.npz',months=unique,centers=centers,climatology=clim_month,scale=scale,relative=original_relative,labels=ol,confirmed=oc,eligible=eligible,monthly=mm)
    clim=np.array([x[climate&(weeks==k)].mean(axis=0) for k in range(1,54)]);anomaly=x-clim[weeks-1];roll=rolling(anomaly,4)
    threshold=np.array([np.quantile(roll[climate&(weeks==k)],.9,axis=0) for k in range(1,54)])
    original=roll[START:STOP]>threshold[weeks[START:STOP]-1]
    areas=6371.0088**2*np.deg2rad(1)*(np.sin(np.deg2rad(lat+.5))-np.sin(np.deg2rad(lat-.5)))
    np.savez_compressed(OUT/'grid_reference.npz',climatology=clim,threshold=threshold,labels=original,indices=idx,lat=lat,lon=lon,areas_km2=areas)
    original_components=[spatial_components(a,idx,areas) for a in original]
    grid_rows=[];relative_rows=[];event_rows=[];change_rows=[];dmi_rows=[]
    for pid in points:
        delta=np.zeros((STOP-START,len(idx)));dn=np.zeros_like(series)
        for r in [r for r in cat if r['point_id']==pid]:
            a,z=r['host'];d=prior.old.load_data(a,z);path=ROOT/r['file'];assert b.sha(path)==r['sha256'];yy=b.read_nc(path,d);diff=(yy-d['x']).T;delta[a-START:z-START]=diff
            dn[a:z,0]=diff[:,nino]@weights[nino]/weights[nino].sum();dn[a:z,1]=diff[:,trop]@weights[trop]/weights[trop].sum()
        dm=np.array([dn[g].mean(axis=0) for g in groups]);ctri=rolling(aa+dm,3)[2:];cv=(ctri[:,0]-ctri[:,1])*scale;ll,cc,events=sustained_dmi(cv,.5,5)
        for typ,a,z in [('retrospective',ol,ll),('confirmed',oc,cc)]:
            relative_rows.append(dict(point=pid,kind=typ,**state_metrics(a[eligible],z[eligible])))
            for i in np.flatnonzero(eligible&(a!=z)):change_rows.append(dict(point=pid,kind=typ,center=str(centers[i]),Original=int(a[i]),candidate=int(z[i]),Original_relative=float(original_relative[i]),candidate_relative=float(cv[i])))
        event_rows.append(dict(point=pid,events=event_dates(events)))
        np.savez_compressed(OUT/f'{pid}_relative.npz',relative=cv,labels=ll,confirmed=cc,monthly_delta=dm)
        # Exactly the same original context, climate and four-week windows.
        buffer=np.zeros((3+len(delta),len(idx)));buffer[3:]=delta;candidate_roll=roll[START:STOP]+rolling(buffer,4)[3:]
        labels=candidate_roll>threshold[weeks[START:STOP]-1];comps=[spatial_components(a,idx,areas) for a in labels]
        np.savez_compressed(OUT/f'{pid}_grid.npz',labels=labels,component_count=np.array(comps)[:,0],largest_component_area_km2=np.array(comps)[:,1])
        for reg in [dict(id='global',lat=[-90,90],lon=[0,360])]+prior.REGIONS:
            sel=(lat>=reg['lat'][0])&(lat<=reg['lat'][1])&prior.lonmask(lon,reg['lon'])
            a=original[:,sel];z=labels[:,sel];oarea=a@areas[sel];carea=z@areas[sel]
            stats=state_metrics(a.ravel().astype(int),z.ravel().astype(int))
            grid_rows.append(dict(point=pid,region=reg['id'],cells=int(sel.sum()),**stats,pure_marked_changes=int(np.sum(a[3:]!=z[3:])),
                event_area_mean_absolute_change_km2=float(np.mean(abs(carea-oarea))),event_area_max_change_km2=float(np.max(abs(carea-oarea)))))
        # Existing DMI state, now with event/non-event denominators, no index expansion.
        old=np.load(ROOT/f'results/rp1_science_extensions_v5/{pid}_indices.npz');orig=np.array(ref['regions']['wtio']['anomaly'])-np.array(ref['regions']['setio']['anomaly'])
        do,dc,_=sustained_dmi(orig);dmi_rows.append(dict(point=pid,**state_metrics(do[START:STOP],old['DMI_labels'][START:STOP])))
        print(pid,'relative changes',relative_rows[-2]['changes'],'grid changes',grid_rows[-8]['changes'],flush=True)
    savecsv(OUT/'relative_state_results.csv',relative_rows);savecsv(OUT/'grid_state_results.csv',grid_rows);savecsv(OUT/'DMI_state_results.csv',dmi_rows)
    dump(OUT/'relative_label_changes.json',change_rows);dump(OUT/'relative_candidate_events.json',event_rows)
    np.savez(OUT/'Original_grid_components.npz',component_count=np.array(original_components)[:,0],largest_component_area_km2=np.array(original_components)[:,1])
    dump(OUT/'completion.json',dict(status='COMPLETE',candidates=points,files_checked=63,relative_months=int(eligible.sum()),grid_weeks=364,grid_cells=len(idx),
        relative_state_original_support=state_metrics(ol[eligible],ol[eligible]),relative_changes=len(change_rows),config_sha256=b.sha(REG),script_sha256=b.sha(__file__),
        detection_scope='Existing detection only; rcv03 has one failed annual block; no fresh detection or false-positive claim.',new_continuous_metrics=False,RP2=False))
if __name__=='__main__':run()
