"""MHW/DHW from final native packed hosts, fixed Original scientific references."""
import native_precision_v9 as n
import numpy as np
from concurrent.futures import ProcessPoolExecutor
b=n.b;OUT=n.OUT;S=b.science

def init():
    global CL,DC,O,OD,OE,REGIONS
    n.setup();CL=dict(np.load(b.REF/'mhw_climatology.npz'));DC=dict(np.load(b.REF/'dhw_climatology.npz'))
    O=dict(np.load(b.REF/'original_mhw_arrays.npz'));OD=dict(np.load(b.REF/'original_dhw_arrays.npz'));OE=b.read(b.REF/'original_events.json')
    REGIONS=b.read(n.ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json')['regions']

def one(r):
    pid=r['point'];folder=OUT/'science'/pid;record=folder/'summary.json'
    if record.exists():return b.read(record)
    y=np.concatenate([n.read_packed(OUT/'candidates'/pid/f'{yr}.nc') for yr in range(2013,2022)]).astype(float)*n.Q
    a,cat,ce=S.mhw_events(n.DATES,y,CL['seasonal'],CL['threshold']);hh,dd,ll,l7=S.dhw_metrics(y,DC['mmm']);rows=[];regions=[]
    trop=np.isin(n.C['region_id'],[2,3]);delta=y-n.X
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'arrays.npz',membership=a,category=cat,dhw=dd,level=ll,level7=l7)
    b.dump(folder/'events.json',ce)
    for label,first,last in [('selection','2014-01-01','2020-12-31'),('temporal_check','2021-01-01','2021-12-24')]:
        ev=(n.DATES>=np.datetime64(first))&(n.DATES<=np.datetime64(last));rs=[]
        for ri,reg in enumerate(REGIONS):
            ci=n.C['region_id']==ri;om=O['membership'][ev][:,ci];nm=a[ev][:,ci]
            oe=[e for e in OE if ci[e['cell']] and e['start']<=last and e['end']>=first];ee=[e for e in ce if ci[e['cell']] and e['start']<=last and e['end']>=first]
            oe,ee,no,nc=b.complete_catalogs(oe,ee);cs,pairs,lost,new=S.compare_catalog(oe,ee,first,last)
            row=dict(point=pid,method=r['method'],period=label,region=reg['id'],MHW_changes=int((om!=nm).sum()),MHW_denominator=int(om.size),
                MHW_false_positive=int((nm&~om).sum()),MHW_false_negative=int((om&~nm).sum()),MHW_category_changes=int((O['category'][ev][:,ci]!=cat[ev][:,ci]).sum()),
                Original_event_days=int(om.sum()),Original_non_event_days=int((~om).sum()),excluded_original=no,excluded_candidate=nc,**cs)
            if reg['dhw']:
                od=OD['dhw'][ev][:,ci];nd=dd[ev][:,ci]
                row.update(DHW_changes=int((OD['level'][ev][:,ci]!=ll[ev][:,ci]).sum()),DHW_denominator=int(od.size),
                    DHW7_changes=int((OD['level7'][ev][:,ci]!=l7[ev][:,ci]).sum()),DHW_ge4_changes=int(((od>=4)!=(nd>=4)).sum()),DHW_ge8_changes=int(((od>=8)!=(nd>=8)).sum()))
            rs.append(row);b.dump(folder/f'{label}_{ri}_catalog_changes.json',dict(matched=pairs,disappeared=lost,new=new))
        sr=dict(point=pid,method=r['method'],cohort=r['cohort'],period=label,input_RMS_C=float(np.sqrt(np.mean(delta[ev]**2))),
            input_max_C=float(abs(delta[ev]).max()),MHW_changes=int((a[ev]!=O['membership'][ev]).sum()),MHW_denominator=int(a[ev].size),
            MHW_category_changes=int((cat[ev]!=O['category'][ev]).sum()),DHW_changes=int((ll[ev][:,trop]!=OD['level'][ev][:,trop]).sum()),DHW_denominator=int(ll[ev][:,trop].size),
            DHW_MAE_C_weeks=float(np.mean(abs(dd[ev][:,trop]-OD['dhw'][ev][:,trop]))))
        for name in ['new','disappeared','original_split','candidate_merged','one_to_one_boundary_changed','one_to_one_category_changed','excluded_original','excluded_candidate','DHW7_changes','DHW_ge4_changes','DHW_ge8_changes']:sr[name]=sum(z.get(name,0) for z in rs)
        sr['MHW_rate']=sr['MHW_changes']/sr['MHW_denominator'];sr['DHW_rate']=sr['DHW_changes']/sr['DHW_denominator'];sr['worst_label_rate']=max(sr['MHW_rate'],sr['DHW_rate'])
        sr['MHW_membership_status']='满足' if sr['MHW_changes']==0 else '不满足';sr['DHW_status']='满足' if sr['DHW_changes']==sr['DHW7_changes']==0 else '不满足'
        sr['all_event_state_unchanged']=not any(sr[k] for k in ['MHW_changes','MHW_category_changes','DHW_changes','DHW7_changes','new','disappeared','one_to_one_boundary_changed','one_to_one_category_changed'])
        rows.append(sr);regions.extend(rs)
    out=dict(rows=rows,regions=regions,inputs={str((OUT/'candidates'/pid/f'{yr}.nc').relative_to(n.ROOT)):b.sha(OUT/'candidates'/pid/f'{yr}.nc') for yr in range(2013,2022)})
    b.dump(record,out);return out

def run():
    init();table=[r for r in b.rows(OUT/'detection_summary.csv') if r['eligible']=='True'];rr=[];regions=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r,res in zip(table,pool.map(one,table)):
            rr.extend(res['rows']);regions.extend(res['regions']);print('native science',r['point'],[(v['MHW_changes'],v['DHW_changes']) for v in res['rows']],flush=True)
    b.savecsv(OUT/'scientific_results.csv',rr);b.savecsv(OUT/'scientific_regions.csv',regions)
    groups={}
    for r in rr:
        if r['period']=='selection':groups.setdefault((r['method'],r['cohort']),[]).append(r)
    selected=[]
    for key,rows in groups.items():
        p=min(rows,key=lambda r:(r['worst_label_rate'],r['input_RMS_C'],r['point']))
        selected.append(dict(method=key[0],cohort=key[1],point=p['point'],scanned_eligible=len(rows),pareto=sorted(b.nondominated(rows,['MHW_rate','DHW_rate','input_RMS_C']))))
    ids={r['point'] for r in selected};b.savecsv(OUT/'selected_results.csv',[r for r in rr if r['point'] in ids]);b.dump(OUT/'selection.json',dict(status='COMPLETE_EXPLORATORY_COMPARISON',selected=selected,eligible=len(table),selection_only_2014_2020=True,temporal_check_not_independent=True,config_sha256=b.sha(n.REG)))
    print('selected',selected,flush=True)

if __name__=='__main__':run()
