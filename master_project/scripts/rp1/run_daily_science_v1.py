"""Original MHW -> marked MHW -> same-candidate DHW; no re-fitting to marked SST."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,csv,sys
from pathlib import Path
import numpy as np
import netCDF4
from prepare_daily_mhw_dhw_v1 import OUT,REG,ROOT,sha,dump
from run_daily_watermarks_v1 import load
import daily_mhw_dhw_v1 as m

def savecsv(path,rows):
    if not rows:return
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evrange(dates):return (dates>=np.datetime64('2014-01-01'))&(dates<=np.datetime64('2020-12-31'))

def original():
    if (OUT/'original_mhw.json').exists():raise RuntimeError('Original stage already completed')
    cfg,ex,dates,packed,x,c=load();all_dates=np.load(OUT/'dates.npy');all_x=np.load(OUT/'original_packed.npy').astype(float)*ex['scale_factor']
    mu,th=m.mhw_climatology(all_dates,all_x);np.savez(OUT/'mhw_climatology.npz',seasonal=mu,threshold=th)
    membership,category,events=m.mhw_events(dates,x,mu,th);ev=evrange(dates);areas=m.cell_area(c['lat']);rows=[]
    for ri,reg in enumerate(cfg['regions']):
        ci=c['region_id']==ri;a=membership[ev][:,ci];cat=category[ev][:,ci]
        ee=[e for e in events if ci[e['cell']] and e['start']<='2020-12-31' and e['end']>='2014-01-01']
        rows.append(dict(region=reg['id'],cells=int(ci.sum()),evaluation_days=int(ev.sum()),cell_days=int(a.size),
            area_km2=float(areas[ci].sum()),event_cell_days=int(a.sum()),non_event_cell_days=int((~a).sum()),
            events_overlap_evaluation=len(ee),complete_events=sum(not e['censored'] for e in ee),censored_events=sum(e['censored'] for e in ee),
            min_duration=min(e['duration_days'] for e in ee),max_duration=max(e['duration_days'] for e in ee),
            max_category=max(e['category'] for e in ee),maximum_daily_event_area_fraction=float((a@areas[ci]/areas[ci].sum()).max())))
        assert a.any() and (~a).any() and len(ee)>0
    np.savez_compressed(OUT/'original_mhw_arrays.npz',membership=membership,category=category)
    dump(OUT/'original_events.json',events);savecsv(OUT/'original_events.csv',events)
    dump(OUT/'original_mhw.json',dict(status='COMPLETE',regions=rows,total_evaluation_events=sum(r['events_overlap_evaluation'] for r in rows),
        climate_reference=[1982,2011],config_sha256=sha(REG),climate_sha256=sha(OUT/'mhw_climatology.npz'),events_sha256=sha(OUT/'original_events.json'),
        module_sha256=sha(m.__file__),scope='All native-grid ocean cells in four fixed study boxes; grid-cell events are spatially correlated, not independent regional disasters.'))
    print(json.dumps(rows,ensure_ascii=False),flush=True)

def candidate(point):
    manifest=[r for r in json.loads((OUT/'candidates.json').read_text()) if r['point']==point]
    assert len(manifest)==9
    arrays=[]
    for r in sorted(manifest,key=lambda r:r['year']):
        path=ROOT/r['path'];assert sha(path)==r['sha256']
        with netCDF4.Dataset(path) as d:arrays.append(np.asarray(d['sst'][:]))
    return np.concatenate(arrays)

def mhw_compare():
    if (OUT/'mhw_comparison.json').exists():raise RuntimeError('MHW comparison already completed')
    cfg,ex,dates,_,x,c=load();original_info=json.loads((OUT/'original_mhw.json').read_text())
    assert original_info['config_sha256']==sha(REG)
    det={p['id']:p for p in json.loads((OUT/'detection.json').read_text())['points']}
    cl=np.load(OUT/'mhw_climatology.npz');o=np.load(OUT/'original_mhw_arrays.npz');oe=json.loads((OUT/'original_events.json').read_text())
    ev=evrange(dates);areas=m.cell_area(c['lat']);_,_,doy=m.calendar(dates);rows=[];summary=[]
    for p in cfg['points']:
        pid=p['id'];folder=OUT/'mhw'/pid;folder.mkdir(parents=True,exist_ok=True)
        y=candidate(pid);a,cat,events=m.mhw_events(dates,y,cl['seasonal'],cl['threshold'])
        dump(folder/'events.json',events);np.savez_compressed(folder/'arrays.npz',membership=a,category=cat)
        changed_examples=[]
        for ri,reg in enumerate(cfg['regions']):
            ci=c['region_id']==ri;sel=np.flatnonzero(ci);oo=o['membership'][ev][:,ci];aa=a[ev][:,ci]
            oc=o['category'][ev][:,ci];ca=cat[ev][:,ci];delta=(y-x)[ev][:,ci]
            oe_reg=[e for e in oe if ci[e['cell']]];ce_reg=[e for e in events if ci[e['cell']]]
            cs,pairs,lost,new=m.compare_catalog(oe_reg,ce_reg,'2014-01-01','2020-12-31')
            savecsv(folder/f"{reg['id']}_matched_events.csv",pairs)
            dump(folder/f"{reg['id']}_unmatched_events.json",dict(disappeared=lost,new=new))
            diff=aa!=oo;oc_area=oo@areas[ci];a_area=aa@areas[ci]
            r=dict(point=pid,method=p['method'],region=reg['id'],detected_blocks=det[pid]['positive_blocks'],total_blocks=9,
                rms_C=float(np.sqrt(np.mean(delta**2))),area_weighted_rms_C=float(np.sqrt(np.average(np.mean(delta**2,axis=0),weights=areas[ci]))),
                max_abs_C=float(abs(delta).max()),modified_fraction=float(np.mean(delta!=0)),
                event_label_changed_cell_days=int(diff.sum()),event_label_change_rate=float(diff.mean()),
                false_event_cell_days=int((aa&~oo).sum()),missed_event_cell_days=int((oo&~aa).sum()),
                daily_category_changed_cell_days=int((oc!=ca).sum()),event_area_MAE_km2=float(np.mean(abs(a_area-oc_area))),
                event_area_max_change_km2=float(np.max(abs(a_area-oc_area))),event_area_max_change_fraction=float(np.max(abs(a_area-oc_area))/areas[ci].sum()),**cs)
            r['membership_status']='满足' if r['event_label_changed_cell_days']==0 else '不满足'
            r['event_category_status']='满足' if not (cs['new'] or cs['disappeared'] or cs['original_split'] or cs['candidate_merged'] or cs['one_to_one_category_changed'] or cs['original_censored'] or cs['candidate_censored']) else '不满足' if not(cs['original_censored'] or cs['candidate_censored']) else '证据不足'
            r['continuous_status']='证据不足：尚无用途支持的合格容差'
            rows.append(r)
            # Deterministic earliest changes, not selected for severity.
            for ti,local in np.argwhere(diff)[:5]:
                t=np.flatnonzero(ev)[ti];cell=int(sel[local])
                changed_examples.append(dict(point=pid,region=reg['id'],date=str(dates[t]),cell=cell,lat=float(c['lat'][cell]),lon=float(c['lon'][cell]),
                    original_C=float(x[t,cell]),marked_C=float(y[t,cell]),threshold_C=float(cl['threshold'][doy[t],cell]),
                    original_distance_to_threshold_C=float(x[t,cell]-cl['threshold'][doy[t],cell]),
                    original_event=bool(o['membership'][t,cell]),marked_event=bool(a[t,cell]),original_daily_category=int(o['category'][t,cell]),marked_daily_category=int(cat[t,cell])))
        dump(folder/'label_change_examples.json',changed_examples)
        rr=[r for r in rows if r['point']==pid];delta=(y-x)[ev]
        summary.append(dict(point=pid,method=p['method'],detected_blocks=det[pid]['positive_blocks'],rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),
            modified_fraction=float(np.mean(delta!=0)),label_changed_cell_days=sum(r['event_label_changed_cell_days'] for r in rr),daily_category_changed_cell_days=sum(r['daily_category_changed_cell_days'] for r in rr),
            new_events=sum(r['new'] for r in rr),disappeared_events=sum(r['disappeared'] for r in rr),split_events=sum(r['original_split'] for r in rr),merged_events=sum(r['candidate_merged'] for r in rr),
            matched_boundary_changed=sum(r['one_to_one_boundary_changed'] for r in rr),matched_category_changed=sum(r['one_to_one_category_changed'] for r in rr)))
        print('MHW',summary[-1],flush=True)
    savecsv(OUT/'mhw_by_region.csv',rows);savecsv(OUT/'mhw_summary.csv',summary)
    dump(OUT/'mhw_comparison.json',dict(status='COMPLETE',summary=summary,rows=rows,config_sha256=sha(REG),module_sha256=sha(m.__file__),script_sha256=sha(__file__)))

def dhw_compare():
    assert (OUT/'mhw_comparison.json').exists(),'DHW begins only after MHW comparison finishes'
    if (OUT/'dhw_comparison.json').exists():raise RuntimeError('DHW already completed')
    cfg,ex,dates,_,x,c=load();all_dates=np.load(OUT/'dates.npy');all_x=np.load(OUT/'original_packed.npy').astype(float)*ex['scale_factor']
    mmm,monthly,slopes=m.crw_mmm(all_dates,all_x);np.savez(OUT/'dhw_climatology.npz',mmm=mmm,monthly=monthly,slopes=slopes)
    hs,dhw,level,level7=m.dhw_metrics(x,mmm);ev=evrange(dates);areas=m.cell_area(c['lat']);rows=[];summaries=[];originals=[]
    np.savez_compressed(OUT/'original_dhw_arrays.npz',hotspot=hs,dhw=dhw,level=level,level7=level7)
    for ri,reg in enumerate(cfg['regions']):
        if not reg['dhw']:continue
        ci=c['region_id']==ri;de=dhw[ev][:,ci];le=level[ev][:,ci]
        originals.append(dict(region=reg['id'],cells=int(ci.sum()),cell_days=int(de.size),max_DHW_C_weeks=float(de.max()),max_level=int(le.max()),
            no_stress_cell_days=int((le==0).sum()),watch_cell_days=int((le==1).sum()),warning_cell_days=int((le==2).sum()),alert_cell_days=int((le>=3).sum()),
            DHW_ge4_cell_days=int((de>=4).sum()),DHW_ge8_cell_days=int((de>=8).sum())))
    dump(OUT/'original_dhw.json',dict(status='COMPLETE',regions=originals))
    for p in cfg['points']:
        pid=p['id'];y=candidate(pid);hh,dd,ll,l7=m.dhw_metrics(y,mmm);folder=OUT/'dhw'/pid;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'arrays.npz',hotspot=hh,dhw=dd,level=ll,level7=l7)
        examples=[]
        for ri,reg in enumerate(cfg['regions']):
            if not reg['dhw']:continue
            ci=c['region_id']==ri;cells=np.flatnonzero(ci);od=dhw[ev][:,ci];nd=dd[ev][:,ci];ol=level[ev][:,ci];nl=ll[ev][:,ci];diff=nl!=ol
            r=dict(point=pid,method=p['method'],region=reg['id'],DHW_MAE_C_weeks=float(abs(nd-od).mean()),DHW_max_change_C_weeks=float(abs(nd-od).max()),
                hotspot_MAE_C=float(abs(hh[ev][:,ci]-hs[ev][:,ci]).mean()),hotspot_ge1_changed_cell_days=int(((hh[ev][:,ci]>=1)!=(hs[ev][:,ci]>=1)).sum()),
                DHW_ge4_changed_cell_days=int(((nd>=4)!=(od>=4)).sum()),DHW_ge8_changed_cell_days=int(((nd>=8)!=(od>=8)).sum()),
                single_day_level_changed_cell_days=int(diff.sum()),single_day_level_change_rate=float(diff.mean()),
                seven_day_level_changed_cell_days=int((l7[ev][:,ci]!=level7[ev][:,ci]).sum()),
                level_increased_cell_days=int((nl>ol).sum()),level_decreased_cell_days=int((nl<ol).sum()),
                alert_area_max_change_km2=float(abs((nl>=3)@areas[ci]-(ol>=3)@areas[ci]).max()))
            r['level_status']='满足' if r['single_day_level_changed_cell_days']==0 and r['seven_day_level_changed_cell_days']==0 else '不满足'
            r['continuous_status']='证据不足：尚无用途支持的合格容差';rows.append(r)
            for ti,local in np.argwhere(diff)[:5]:
                t=np.flatnonzero(ev)[ti];cell=int(cells[local]);examples.append(dict(point=pid,region=reg['id'],date=str(dates[t]),cell=cell,
                    lat=float(c['lat'][cell]),lon=float(c['lon'][cell]),original_C=float(x[t,cell]),marked_C=float(y[t,cell]),MMM_C=float(mmm[cell]),
                    original_hotspot_C=float(hs[t,cell]),marked_hotspot_C=float(hh[t,cell]),original_DHW=float(dhw[t,cell]),marked_DHW=float(dd[t,cell]),
                    original_level=int(level[t,cell]),marked_level=int(ll[t,cell])))
        dump(folder/'level_change_examples.json',examples)
        rr=[r for r in rows if r['point']==pid];tropical=np.isin(c['region_id'],[i for i,r in enumerate(cfg['regions']) if r['dhw']]);delta=(dd-dhw)[ev][:,tropical]
        summaries.append(dict(point=pid,DHW_MAE_C_weeks=float(abs(delta).mean()),DHW_max_change_C_weeks=float(abs(delta).max()),
            level_changed_cell_days=sum(r['single_day_level_changed_cell_days'] for r in rr),seven_day_level_changed_cell_days=sum(r['seven_day_level_changed_cell_days'] for r in rr),
            DHW_ge4_changed_cell_days=sum(r['DHW_ge4_changed_cell_days'] for r in rr),DHW_ge8_changed_cell_days=sum(r['DHW_ge8_changed_cell_days'] for r in rr)))
        print('DHW',summaries[-1],flush=True)
    savecsv(OUT/'dhw_by_region.csv',rows);savecsv(OUT/'dhw_summary.csv',summaries)
    dump(OUT/'dhw_comparison.json',dict(status='COMPLETE',summary=summaries,rows=rows,config_sha256=sha(REG),module_sha256=sha(m.__file__),script_sha256=sha(__file__),
        scope='OISST adaptation, tropical boxes not reef masks; not official bleaching observation/forecast. Same 135 watermarked NetCDF files as MHW.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['original','mhw','dhw']);a=p.parse_args()
    {'original':original,'mhw':mhw_compare,'dhw':dhw_compare}[a.stage]()
