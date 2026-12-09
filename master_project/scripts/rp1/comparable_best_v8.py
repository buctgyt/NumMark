"""Explicit comparable cohorts, scan selection, and a later-year event comparison.

Old experiments are read-only. Selection is completed and hashed before reading
2021 scientific outcomes. No claims of optimality beyond the scanned grid.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[n]='1'
import csv, json, hashlib, argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import netCDF4
from scipy.stats import beta
import daily_mhw_dhw_v1 as science

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_comparable_best_v8'
REG=ROOT/'configs/rp1/rp1_comparable_best_v8.json'
REF=ROOT/'results/rp1_daily_mhw_dhw_v1'
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p): return list(csv.DictReader(Path(p).open()))
def savecsv(p,rr):
    if not rr:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def cp_upper(k,n): return float(beta.ppf(.95,k+1,n-k)) if k<n else 1.

def metadata(method,p):
    bits=p.get('payload_bits')
    side='公开算法参数及坐标/时间，无逐文件数据辅助表'; original=False
    if method in ['QIM','RCV-adapted','PKF-adapted']:bits=64
    if method=='Shehab-sparse-adapted':bits=16;side='逐文件T_star辅助信息'
    if method=='HGW-OISST-adapted':side='逐文件预测器、直方图参数及可逆恢复信息'
    if method=='GAHSW-OISST-adapted':side='逐文件盐、预测器、峰位、列选择与跳过位置表'
    if method=='SCPW-OISST-adapted':side='逐文件盐及公开上下文'
    if method=='Farfoura-PEE-OISST-adapted':side='逐文件可嵌入位置表及公开上下文'
    if method=='ST-Mark':side='公开几何参考点；负例为错误参考点，非秘密密钥';cohort=f'public_reference_message_{bits}'
    elif method=='TabularMark':original=True;cohort='presence_with_Original';side='Original完整数据及算法参数'
    elif method in ['AK','WGTD-float-adapted','B2Mark-numeric-presence-adapted']:bits=0;cohort='presence_without_Original'
    elif method=='HGW-OISST-adapted' and bits>64:cohort=f'message_64_repeated_{bits}'
    else:cohort=f'message_{bits}'
    return dict(cohort=cohort,payload_bits=bits,distinct_message_bits=min(bits,64) if method=='HGW-OISST-adapted' else bits,
                original_required=original,side_information=side)

def parameters():
    result={}
    for fn in ['rp1_daily_mhw_dhw_v1.json','rp1_daily_remaining_v2.json','rp1_daily_ss_pkf_v3.json','rp1_three_adapted_daily_v4.json']:
        for p in read(ROOT/'configs/rp1'/fn)['points']:result[p['id']]=p
    return result

def daily_detection(branch):
    folder=ROOT/'results'/branch
    if branch=='rp1_daily_mhw_dhw_v1':
        s=read(folder/'detection.json'); rr=[]
        for p in s['points']:
            rr.append(dict(point=p['id'],positive=p['positive_blocks'],hosts=p['total_blocks'],original=p['original_correct_key_accepts'],false=p['wrong_key_false_families'],n=p['wrong_key_families'],threshold=p['threshold']))
    else:
        f=folder/'detection'/('short/summary.json' if branch=='rp1_daily_remaining_v2' else 'summary.json')
        s=read(f);rr=[dict(point=p['id'],positive=p['positive_blocks'],hosts=p['total_blocks'],original=p['Original_false_accepts'],false=p['validation_false_families'],n=s['validation_families'],threshold=p['threshold']) for p in s['points']]
    return {r['point']:r for r in rr}

def nondominated(rr,columns):
    return {r['point'] for r in rr if not any(all(float(s[c])<=float(r[c]) for c in columns) and any(float(s[c])<float(r[c]) for c in columns) for s in rr)}

def select():
    OUT.mkdir(exist_ok=True)
    if (OUT/'selection.json').exists():
        s=read(OUT/'selection.json');assert s['protocol_sha256']==sha(REG)
        return s
    pp=parameters(); rr=rows(ROOT/'results/rp1_current_baseline_scope_v1/daily_point_results.csv');cache={};manifests={};table=[]
    for r in rr:
        branch=r['branch'];pid=r['point']
        if branch not in cache:cache[branch]=daily_detection(branch);manifests[branch]=read(ROOT/'results'/branch/'candidates.json')
        d=cache[branch][pid];u=cp_upper(d['false'],d['n']);eligible=d['positive']==d['hosts']==9 and d['original']==0 and u<=.05
        source=[z for z in manifests[branch] if z['point']==pid]
        aux=[len(json.dumps(z.get('side',{}),sort_keys=True,separators=(',',':')).encode())+int(z.get('aux_bytes',0)) for z in source]
        m=read(ROOT/'results'/branch/'mhw_comparison.json');mh=next(z for z in m['summary'] if z['point']==pid)
        dh=next(z for z in read(ROOT/'results'/branch/'dhw_comparison.json')['summary'] if z['point']==pid)
        table.append(dict(**r,**metadata(r['method'],pp[pid]),parameters=json.dumps(pp[pid],sort_keys=True),eligible=eligible,
            original_false_accepts=d['original'],null_families=d['n'],false_families=d['false'],false_upper95=u,threshold=d['threshold'],
            side_json_plus_aux_bytes_min=min(aux),side_json_plus_aux_bytes_max=max(aux),
            worst_label_rate=max(float(r['MHW_change_rate']),float(r['DHW_change_rate'])),
            new_events=mh['new_events'],disappeared_events=mh['disappeared_events'],split_events=mh['split_events'],merged_events=mh['merged_events'],
            boundary_changed=mh['matched_boundary_changed'],event_category_changed=mh['matched_category_changed'],
            DHW_ge4_changes=dh['DHW_ge4_changed_cell_days'],DHW_ge8_changes=dh['DHW_ge8_changed_cell_days']))
    assert len(table)==45 and len({r['method'] for r in table})==13
    groups={}
    for r in table:
        if r['eligible']:groups.setdefault((r['method'],r['cohort']),[]).append(r)
    selections=[]
    for (method,cohort),rs in groups.items():
        chosen=min(rs,key=lambda r:(r['worst_label_rate'],float(r['rms_C']),r['point']))
        pareto=nondominated(rs,['MHW_change_rate','DHW_change_rate','rms_C'])
        alternatives={c:min(rs,key=lambda r:(float(r[c]),r['point']))['point'] for c in ['MHW_change_rate','DHW_change_rate','rms_C']}
        selections.append(dict(method=method,cohort=cohort,point=chosen['point'],branch=chosen['branch'],tested=len(rs),pareto=sorted(pareto),individual_minima=alternatives))
    primary={r['point'] for r in selections}
    for r in table:
        r['primary_selected']=r['point'] in primary
        peers=[s for s in table if s['eligible'] and s['cohort']==r['cohort']]
        r['cohort_pareto']=r['eligible'] and r['point'] in nondominated(peers,['MHW_change_rate','DHW_change_rate','rms_C'])
    s=dict(created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(REG),source_daily_sha256=sha(ROOT/'results/rp1_current_baseline_scope_v1/daily_point_results.csv'),
        selections=selections,point_count=45,eligible_count=sum(r['eligible'] for r in table),main_64bit_points=[r['point'] for r in selections if r['cohort']=='message_64'],
        status='FROZEN_BEFORE_2021_SCIENTIFIC_SUMMARY',not_fully_independent='2021 was already used in old detection, and whole-series scientific arrays already exist; no new 2021 outcomes used for this parameter selection.')
    assert len(s['main_64bit_points'])==4
    savecsv(OUT/'daily_all_configurations.csv',table);savecsv(OUT/'daily_selected_2014_2020.csv',[r for r in table if r['primary_selected']]);dump(OUT/'selection.json',s)
    print('selected',len(selections),'profiles from',s['eligible_count'],'eligible configurations;64bit',s['main_64bit_points'],flush=True)
    return s

def load_daily():
    dates=np.load(REF/'dates.npy');x=np.load(REF/'original_packed.npy');ex=read(REF/'extraction.json')
    sel=(dates>=np.datetime64('2013-01-01'))&(dates<=np.datetime64('2021-12-31'))
    return dates[sel],x[sel].astype(float)*ex['scale_factor'],dict(np.load(REF/'coordinates.npz'))

def candidate(sel):
    rs=[r for r in read(ROOT/'results'/sel['branch']/'candidates.json') if r['point']==sel['point']]
    assert len(rs)==9;arr=[]
    for r in sorted(rs,key=lambda r:r['year']):
        assert sha(ROOT/r['path'])==r['sha256']
        with netCDF4.Dataset(ROOT/r['path']) as ds:arr.append(np.asarray(ds['sst'][:]))
    return np.concatenate(arr)

def complete_catalogs(oe,ce):
    """Drop connected overlap components touching either end of the saved host.
    Keep all label-day observations; this affects only whole-event statistics.
    """
    bad_o={i for i,e in enumerate(oe) if e['censored']};bad_c={i for i,e in enumerate(ce) if e['censored']}
    by_o={};by_c={}
    for i,e in enumerate(oe):by_o.setdefault(e['cell'],[]).append(i)
    for i,e in enumerate(ce):by_c.setdefault(e['cell'],[]).append(i)
    edges=[(i,j) for cell in by_o for i in by_o[cell] for j in by_c.get(cell,[]) if oe[i]['start']<=ce[j]['end'] and ce[j]['start']<=oe[i]['end']]
    while True:
        old=(len(bad_o),len(bad_c))
        for i,j in edges:
            if i in bad_o or j in bad_c:bad_o.add(i);bad_c.add(j)
        if old==(len(bad_o),len(bad_c)):break
    return [e for i,e in enumerate(oe) if i not in bad_o],[e for i,e in enumerate(ce) if i not in bad_c],len(bad_o),len(bad_c)

def confirm():
    s=select();locked=sha(OUT/'selection.json');dates,x,c=load_daily();cfg=read(REF.parent.parent/'configs/rp1/rp1_daily_mhw_dhw_v1.json')
    first,last=read(REG)['confirmation_dates'];ev=(dates>=np.datetime64(first))&(dates<=np.datetime64(last));assert ev.sum()==358
    clim=np.load(REF/'mhw_climatology.npz');dhcl=np.load(REF/'dhw_climatology.npz');o=np.load(REF/'original_mhw_arrays.npz');od=np.load(REF/'original_dhw_arrays.npz');oe=read(REF/'original_events.json')
    _,_,doy=science.calendar(dates);trop=np.isin(c['region_id'],[i for i,r in enumerate(cfg['regions']) if r['dhw']]);summary=[];regional=[];examples=[];support=[]
    for i,r in enumerate(cfg['regions']):
        ci=c['region_id']==i;om=o['membership'][ev][:,ci];ee=[e for e in oe if ci[e['cell']] and e['start']<=last and e['end']>=first]
        support.append(dict(region=r['id'],days=int(ev.sum()),cells=int(ci.sum()),event_cell_days=int(om.sum()),non_event_cell_days=int((~om).sum()),complete_events=sum(not e['censored'] for e in ee),censored_events=sum(e['censored'] for e in ee)))
    for sel in s['selections']:
        pid=sel['point'];out=OUT/'confirmation'/pid;out.mkdir(parents=True,exist_ok=True)
        if (out/'summary.json').exists():
            saved=read(out/'summary.json');assert saved['selection_sha256']==locked;summary.append(saved['summary']);regional.extend(saved['regions']);examples.extend(saved['examples']);continue
        y=candidate(sel);a,cat,ce=science.mhw_events(dates,y,clim['seasonal'],clim['threshold']);hh,dd,ll,l7=science.dhw_metrics(y,dhcl['mmm'])
        # Recompute from saved candidate, then compare the pre-existing arrays.
        old=ROOT/'results'/sel['branch'];ma=np.load(old/'mhw'/pid/'arrays.npz');da=np.load(old/'dhw'/pid/'arrays.npz')
        np.testing.assert_array_equal(a,ma['membership']);np.testing.assert_array_equal(cat,ma['category']);np.testing.assert_array_equal(ll,da['level']);np.testing.assert_array_equal(l7,da['level7'])
        region_rows=[];ee=[]
        for ri,reg in enumerate(cfg['regions']):
            ci=c['region_id']==ri;om=o['membership'][ev][:,ci];nm=a[ev][:,ci];delta=(y-x)[ev][:,ci]
            oo=[e for e in oe if ci[e['cell']] and e['start']<=last and e['end']>=first];cc=[e for e in ce if ci[e['cell']] and e['start']<=last and e['end']>=first]
            oo,cc,no,nc=complete_catalogs(oo,cc);cs,pairs,lost,new=science.compare_catalog(oo,cc,first,last)
            savecsv(out/f"{reg['id']}_matched_events.csv",pairs);dump(out/f"{reg['id']}_unmatched_events.json",dict(disappeared=lost,new=new))
            rr=dict(point=pid,method=sel['method'],cohort=sel['cohort'],region=reg['id'],MHW_changes=int((om!=nm).sum()),MHW_denominator=int(om.size),
                false_event_cell_days=int((nm&~om).sum()),missed_event_cell_days=int((om&~nm).sum()),MHW_category_day_changes=int((o['category'][ev][:,ci]!=cat[ev][:,ci]).sum()),
                input_RMS_C=float(np.sqrt(np.mean(delta**2))),excluded_censored_component_original=no,excluded_censored_component_candidate=nc,**cs)
            if reg['dhw']:
                ol=od['level'][ev][:,ci];nl=ll[ev][:,ci];origdh=od['dhw'][ev][:,ci];newdh=dd[ev][:,ci]
                rr.update(DHW_changes=int((ol!=nl).sum()),DHW_denominator=int(ol.size),DHW7_changes=int((od['level7'][ev][:,ci]!=l7[ev][:,ci]).sum()),DHW_ge4_changes=int(((origdh>=4)!=(newdh>=4)).sum()),DHW_ge8_changes=int(((origdh>=8)!=(newdh>=8)).sum()),
                    DHW_level_up=int((nl>ol).sum()),DHW_level_down=int((nl<ol).sum()),DHW_MAE_C_weeks=float(np.mean(abs(newdh-origdh))))
            region_rows.append(rr)
            for ti,cj in np.argwhere(om!=nm)[:3]:
                t=np.flatnonzero(ev)[ti];cell=np.flatnonzero(ci)[cj]
                ee.append(dict(point=pid,region=reg['id'],date=str(dates[t]),lat=float(c['lat'][cell]),lon=float(c['lon'][cell]),Original_C=float(x[t,cell]),watermarked_C=float(y[t,cell]),Original_margin_to_MHW_threshold_C=float(x[t,cell]-clim['threshold'][doy[t],cell]),Original_event=bool(o['membership'][t,cell]),watermarked_event=bool(a[t,cell])))
        sr=dict(point=pid,method=sel['method'],cohort=sel['cohort'],days=int(ev.sum()),input_RMS_C=float(np.sqrt(np.mean((y[ev]-x[ev])**2))),
            MHW_changes=int((a[ev]!=o['membership'][ev]).sum()),MHW_denominator=int(a[ev].size),DHW_changes=int((ll[ev][:,trop]!=od['level'][ev][:,trop]).sum()),DHW_denominator=int(ll[ev][:,trop].size),
            MHW_rate=float(np.mean(a[ev]!=o['membership'][ev])),DHW_rate=float(np.mean(ll[ev][:,trop]!=od['level'][ev][:,trop])))
        for name in ['new','disappeared','original_split','candidate_merged','one_to_one_boundary_changed','one_to_one_category_changed','excluded_censored_component_original','excluded_censored_component_candidate','DHW_ge4_changes','DHW_ge8_changes','DHW7_changes']:
            sr[name]=sum(r.get(name,0) for r in region_rows)
        summary.append(sr);regional.extend(region_rows);examples.extend(ee);dump(out/'summary.json',dict(selection_sha256=locked,summary=sr,regions=region_rows,examples=ee,recomputed_saved_arrays_exact=True))
        print('2021',pid,'MHW',sr['MHW_changes'],'DHW',sr['DHW_changes'],flush=True)
    assert sha(OUT/'selection.json')==locked
    savecsv(OUT/'confirmation_2021.csv',summary);savecsv(OUT/'confirmation_regions_2021.csv',regional);savecsv(OUT/'confirmation_examples_2021.csv',examples);savecsv(OUT/'Original_2021_support.csv',support)
    dump(OUT/'confirmation_complete.json',dict(status='COMPLETE',selection_sha256=locked,profiles=len(summary),days=int(ev.sum()),all_recomputed_arrays_exact=True,protocol_sha256=sha(REG)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['select','confirm']);args=ap.parse_args();globals()[args.stage]()
