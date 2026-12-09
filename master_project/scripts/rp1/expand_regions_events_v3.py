#!/usr/bin/env python3
"""RP1 geographical/event expansion with Original-only selection and old outputs preserved."""
from __future__ import annotations
import argparse,json,csv,sys
from pathlib import Path
from datetime import date,datetime,timezone
import evaluate_detection_science_v3 as old
import numpy as np
b=old.b;sup=old.sup;cal=old.cal
ROOT=b.ROOT;PRIOR=cal.OUT;OUT=ROOT/'results/rp1_regions_events_v3'
REGISTRY=ROOT/'configs/rp1/rp1_regions_events_registry_v3.json'
START,STOP=1253,1617
REGIONS=[
 dict(id='nino34',name='赤道中东太平洋 Niño3.4',lat=[-5,5],lon=[190,240],source='cpc',use='ENSO 区域海温异常监测；本研究周指标不等于官方 ONI'),
 dict(id='nino12',name='赤道东太平洋 Niño1+2',lat=[-10,0],lon=[270,280],source='cpc',use='南美沿岸附近海温异常监测，与中部太平洋作空间对照'),
 dict(id='nino4',name='赤道中西太平洋 Niño4',lat=[-5,5],lon=[160,210],source='cpc',use='太平洋中西部海温异常监测；与 Niño3.4 有重叠，不能视为独立重复'),
 dict(id='wtio',name='热带西印度洋',lat=[-10,10],lon=[50,70],source='jamstec',use='印度洋东西海温异常差的西部区域'),
 dict(id='setio',name='赤道东南印度洋',lat=[-10,0],lon=[90,110],source='jamstec',use='印度洋东西海温异常差的东部区域'),
 dict(id='tna',name='热带北大西洋',lat=[5,25],lon=[305,345],source='oopc_tna',use='NOAA OOPC TNA 区域海温监测；采用 OOPC 55°W–15°W、5°N–25°N 定义'),
 dict(id='tsa',name='热带南大西洋',lat=[-20,0],lon=[330,10],source='oopc_tsa',use='几内亚湾及东部热带南大西洋海温监测；区域跨越 0° 经线'),
]
SOURCES=dict(cpc='https://www.cpc.ncep.noaa.gov/products/CDB/Tropics/table2.shtml',
 jamstec='https://www.jamstec.go.jp/aplinfo/sintexf/iod/dipole_mode_index.html',
 oopc_tna='https://stateoftheocean.osmc.noaa.gov/sur/atl/tna.php',
 oopc_tsa='https://stateoftheocean.osmc.noaa.gov/sur/atl/tsa.php')

def read(p):return json.loads(Path(p).read_text())
def stamp():return datetime.now(timezone.utc).isoformat()
def points():return read(REGISTRY)['points']
def lonmask(lon,bounds):
    a,z=bounds;return (lon>=a)&(lon<=z) if a<=z else (lon>=a)|(lon<=z)
def weights(d,r):
    lat=d['lat'].astype(float)[d['idx']//360];lon=d['lon'][d['idx']%360]
    sel=(lat>=r['lat'][0])&(lat<=r['lat'][1])&lonmask(lon,r['lon'])
    w=np.cos(np.deg2rad(lat[sel]));w/=w.sum();return sel,w
def segments(labels,dates):
    labels=np.asarray(labels,dtype=bool);runs=[];i=0
    while i<len(labels):
        if not labels[i]:i+=1;continue
        end=i+1
        while end<len(labels) and labels[end]:end+=1
        runs.append(dict(start=i,stop=end,start_date=str(dates[i]),end_date=str(dates[end-1]),duration_weeks=end-i,
                         complete=bool(i>0 and end<len(labels)),left_censored=i==0,right_censored=end==len(labels)))
        i=end
    return runs

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if REGISTRY.exists():
        assert b.sha(REGISTRY)==(OUT/'registry.sha256').read_text().strip()
        if (OUT/'prepared.json').exists():return
    # Record all prior evidence before reading any new candidate scientific result.
    if not (OUT/'prior_preservation_manifest.json').exists():
        prior_paths=[p for root in [cal.PILOT,PRIOR] for p in root.rglob('*') if p.is_file()]
        b.dump(OUT/'prior_preservation_manifest.json',{str(p.relative_to(ROOT)):b.sha(p) for p in sorted(prior_paths)})
    selected=[dict(point_id=p['point_id'],method=p['method'],parameters=p['parameters']) for p in read(PRIOR/'detection_summary.json')['points'] if p['eligible']]
    reg=dict(created_at_utc=stamp(),status='FIXED_BEFORE_NEW_CANDIDATE_SCIENTIFIC_SCORING',regions=REGIONS,sources=SOURCES,
        points=selected,source='data/processed/oisst_train_original.nc',source_sha256=b.sha(ROOT/'data/processed/oisst_train_original.nc'),
        eval_indices=[START,STOP],new_blocks=[[i,i+52] for i in range(1409,STOP,52)],
        inclusion='all 364 consecutive weeks of the existing 2014-2020 evaluation interval, all seven regions, all complete Original runs and all non-event weeks; no result-based selection',
        reference='Original-only 1991-2020 ISO-week climatology; rolling4 above Original seasonal q90; retrospective, includes evaluation years',
        event_definition='maximal contiguous positive runs, including one-week runs; complete only if observed non-event before and after within scored interval; duration >=4 reported separately, not a new admission rule',
        event_uncertainty='region/event pairs can overlap in time and share climate forcing; no iid week/event population confidence claim',
        regional_tolerance=dict(mae_C=.05,abs_bias_C=.05,correlation_min=.99),seasonal_tolerance=dict(mae_C=.05,abs_bias_C=.05),
        regional_state='retain +/-0.5 C weekly state only for old nino34 proxy; do not transfer that ENSO-related threshold to other regions',
        event_tolerance=read(ROOT/'configs/rp1/rp1_confirmation_registry_v2.json')['tasks']['T3_warm_episode']['pass'],
        tolerance_scope='same study-specific 0.05 C comparison tolerance extended to added regional means; not a NOAA/JAMSTEC approved safety bound; regional and seasonal max errors also reported',
        dmi='secondary continuous west-minus-east anomaly comparison, same 0.05 C study tolerance; no official IOD event declaration',
        threshold_source_sha256=b.sha(ROOT/'configs/rp1/rp1_confirmation_registry_v2.json'),
        detection_thresholds=read(PRIOR/'thresholds.json'),detection_thresholds_sha256=b.sha(PRIOR/'thresholds.json'),
        detection_scope='reuse fixed pilot calibration; native positive and Original/wrong spot checks on new hosts; not a fresh 60-draw FPR bound for new years',
        SRP_rule='generate one 676-week candidate ending at 1617, evaluate its last 364 weeks coherently; frozen rank-300 basis; no stitched overlapping SRP versions',
        other_series='seven independently marked and verified 52-week files; reuse first three files; same method parameters and embed_001',
        context='first 3 rolling windows use unchanged Original before index 1253',
        new_LSTM=False,new_embedding_keys=False,RP2=False,test_access=False,old_spatial_gate=False,
        implementation_sha256=b.sha(Path(__file__)),prior_detection_sha256=b.sha(PRIOR/'detection_summary.json'))
    if not REGISTRY.exists():
        b.dump(REGISTRY,reg);(OUT/'registry.sha256').write_text(b.sha(REGISTRY)+'\n')
    x,lat,lon,dates=old.ev.load_original();weeks=sup.iso_weeks(dates);d=old.load_data(START,STOP);refs={};catalog=[];support=[]
    # Coastal SST files can contain finite interpolated land values; all
    # candidates contain only the common frozen 44,219-cell ocean mask.
    x[:,~d['mask']]=np.nan
    for r in REGIONS:
        lm=lonmask(lon,r['lon'])
        series=sup.regional_mean(x[:,:,lm],lat,lon[lm],tuple(r['lat']),(0,360))
        sel,w=weights(d,r);assert np.max(abs(w@d['x'][sel]-series[START:STOP]))<1e-12
        clim=sup.weekly_climatology(series,weeks,dates);anom=sup.anomalies(series,weeks,clim)
        sup.START,sup.STOP=START,STOP;t=old.ev.episode_details(sup.episode_metrics(anom,anom,dates,weeks),dates[START:STOP])
        runs=segments(t['original_event_labels'],dates[START:STOP]);complete=[a for a in runs if a['complete']]
        season=sup.seasonal_metrics(anom[START:STOP],anom[START:STOP],dates[START:STOP]);assert season['complete_season_count']==27
        refs[r['id']]=dict(series=series,anomaly=anom,climatology=clim,Original_event_metrics=t,complete_seasons=season,events=runs,ocean_cells=int(sel.sum()))
        catalog.extend(dict(region=r['id'],**a) for a in runs)
        rr=dict(region=r['id'],name=r['name'],ocean_cells=int(sel.sum()),positive_weeks=t['original_positive_support'],non_event_weeks=t['non_event_weeks_original'],
                complete_events=len(complete),complete_events_at_least4weeks=sum(a['duration_weeks']>=4 for a in complete),boundary_incomplete_events=len(runs)-len(complete),complete_seasons=27)
        support.append(rr);print(json.dumps(rr,ensure_ascii=False),flush=True)
    # Old Nino3.4 reference must remain byte-identical as numerical lists.
    prior=read(PRIOR/'scientific_reference.json');assert refs['nino34']['series'].tolist()==prior['series']
    b.dump(OUT/'Original_reference.json',dict(created_at_utc=stamp(),dates=[d.isoformat() for d in dates],iso_weeks=weeks,regions=refs,registry_sha256=b.sha(REGISTRY)))
    b.dump(OUT/'Original_event_catalog.json',catalog);b.dump(OUT/'Original_support.json',support)
    del x
    b.dump(OUT/'prepared.json',dict(status='PASS',time=stamp(),reference_sha256=b.sha(OUT/'Original_reference.json'),candidate_metrics_read=False))

def protocol(folder,pp,host):
    folder.mkdir(parents=True,exist_ok=True);path=folder/'protocol.json'
    if path.exists():assert b.sha(path)==(folder/'protocol.sha256').read_text().strip();return
    b.dump(path,dict(created_at_utc=stamp(),points=pp,grid_sha256=b.sha(b.GRID),host=host,
        registry_sha256=b.sha(REGISTRY),reference_sha256=b.sha(OUT/'Original_reference.json'),source_sha256=b.sha(Path(__file__)),
        old_generation_source_sha256=b.sha(Path(old.__file__)),baseline_source_sha256=b.sha(Path(b.__file__)),RP2=False))
    (folder/'protocol.sha256').write_text(b.sha(path)+'\n')

def generate(start,kind):
    assert read(OUT/'prepared.json')['status']=='PASS';assert b.sha(REGISTRY)==(OUT/'registry.sha256').read_text().strip()
    if kind=='short':
        assert start in range(1409,STOP,52);pp=[p for p in points() if p['method']!='SRP-WM'];d=old.load_data(start,start+52)
        folder=OUT/f'block_{start}_{start+52}';protocol(folder,pp,[start,start+52])
        b.OUT=folder;b.START,b.STOP=start,start+52;b.grid=lambda:pp;b.inputs=lambda:d
        b.write_nc(folder/'original.nc',d['x'],d);b.write_nc(folder/'original_ascending.nc',d['x'],d,ascending=True)
        b.st.module=old.accelerated_st_module;b.scan()
    else:
        old.START,old.STOP=STOP-52,STOP;old.EXT=OUT/'srp_final_676';old.eligible=lambda:points();old.extension_protocol=protocol
        old.generate_long()

def source(p,start):
    if start==1253:return cal.PILOT/'pilot_v1/points'/p['point_id']
    if start<1409:return PRIOR/f'extension_{start}_{start+52}/short/points'/p['point_id']
    return OUT/f'block_{start}_{start+52}/points'/p['point_id']

def read_candidate(p,start,d):
    folder=source(p,start);r=read(folder/'result.json');assert r['status']=='COMPLETE' and r['roundtrip_exact']
    assert b.sha(folder/'candidate.nc')==r['candidate_sha256']
    before=b.START,b.STOP;b.START,b.STOP=start,start+52
    try:z=b.read_nc(folder/'candidate.nc',d,p['method'] in ['AK','HGW-OISST-adapted'],p['method']=='ST-Mark')
    finally:b.START,b.STOP=before
    if p['method'] in ['AK','HGW-OISST-adapted']:z=z.astype(float)*.01
    alpha=read(REGISTRY)['detection_thresholds']['AK_alpha']
    pos=r['detection']['marked'];ok=pos['native_p']<alpha if p['method']=='AK' else pos['claim_accept']
    return z,r,bool(ok)

def event_comparison(t,runs,dates):
    o=np.array(t['original_event_labels'],bool);c=np.array(t['candidate_event_labels'],bool);cruns=segments(c,dates)
    matched=[]
    for a in [r for r in runs if r['complete']]:
        overlaps=[z for z in cruns if z['start']<a['stop'] and z['stop']>a['start']]
        z=overlaps[0] if len(overlaps)==1 else None
        matched.append(dict(original=a,candidate_overlaps=overlaps,single_candidate_overlap=len(overlaps)==1,
          start_shift_weeks=None if z is None else z['start']-a['start'],end_shift_weeks=None if z is None else z['stop']-a['stop'],
          exact_interval=bool(z and z['start']==a['start'] and z['stop']==a['stop']),
          label_flips_inside_original=int(np.sum(o[a['start']:a['stop']]!=c[a['start']:a['stop']]))))
    return dict(complete_original_events=len(matched),exactly_preserved_complete_events=sum(m['exact_interval'] for m in matched),
        events=matched,candidate_events=cruns,non_event_false_positive_weeks=int(np.sum(~o&c)),event_false_negative_weeks=int(np.sum(o&~c)))

def region_metrics(ref,cand_series,dates,weeks,reg,r):
    series=np.array(ref['series']);anom=np.array(ref['anomaly']);clim={int(k):v for k,v in ref['climatology'].items()}
    ca=sup.anomalies(cand_series,weeks,clim);sup.START,sup.STOP=START,STOP
    t2=sup.index_metrics(series[START:STOP],cand_series[START:STOP],anom[START:STOP],ca[START:STOP],weeks[START:STOP])
    # +/-0.5 C is only the previously registered Nino3.4-like state proxy.
    if r['id']!='nino34':t2.pop('warm_neutral_cold_state_disagreement')
    t2['max_abs_error_C']=float(np.max(abs(ca[START:STOP]-anom[START:STOP])))
    t3=old.ev.episode_details(sup.episode_metrics(anom,ca,dates,weeks),dates[START:STOP])
    t3.pop('clopper_pearson_95_iid_reference_only',None)
    t3['uncertainty_limitation']='serially correlated weeks; overlapping regional events; descriptive counts, no iid interval'
    t4=sup.seasonal_metrics(anom[START:STOP],ca[START:STOP],dates[START:STOP]);assert t4['complete_season_count']==27
    t4['max_abs_season_error_C']=max(a['mae'] for s in t4['by_season'].values() for a in s['complete_seasons'])
    t2ok=t2['regional_anomaly_mae']<=.05 and abs(t2['regional_anomaly_bias'])<=.05 and t2['regional_anomaly_correlation']>=.99
    if r['id']=='nino34':t2ok=t2ok and t2['warm_neutral_cold_state_disagreement']==0
    t4ok=t4['seasonal_anomaly_mae']<=.05 and abs(t4['seasonal_anomaly_bias'])<=.05
    ep=reg['event_tolerance'];ec=event_comparison(t3,ref['events'],dates[START:STOP])
    if ec['complete_original_events']==0 or t3['non_event_weeks_original']==0:status3='证据不足'
    else:
        eventok=(t3['disagreement']<=ep['state_disagreement_max'] and t3['jaccard']>=ep['jaccard_min'] and t3['f1']>=ep['f1_min'] and
            abs(sum(t3['episode_durations_original'])-sum(t3['episode_durations_candidate']))<=ep['duration_difference_max_weeks'] and t3['episode_intensity_mae_on_original_event_weeks']<=ep['intensity_mae_max_degree_C'])
        status3='满足' if eventok else '不满足'
    return dict(regional=t2,seasonal=t4,event=t3,event_intervals=ec,
        statuses=dict(regional='满足' if t2ok else '不满足',seasonal='满足' if t4ok else '不满足',event=status3))

def evaluate():
    reg=read(REGISTRY);reference=read(OUT/'Original_reference.json');dates=[date.fromisoformat(s) for s in reference['dates']];weeks=np.array(reference['iso_weeks'])
    ds={a:old.load_data(a,a+52) for a in range(START,STOP,52)};d=ds[START];ww={r['id']:weights(d,r) for r in REGIONS};rows=[];dmis=[];identity=[]
    for r in REGIONS:
        ref=reference['regions'][r['id']];rr=region_metrics(ref,np.array(ref['series']),dates,weeks,reg,r)
        assert rr['regional']['regional_anomaly_mae']==rr['seasonal']['seasonal_anomaly_mae']==rr['event']['label_disagreement_count']==0
        identity.append(dict(region=r['id'],statuses=rr['statuses'],zero_change=True))
    b.dump(OUT/'identity_check.json',identity)
    for p in points():
        delta={r['id']:np.zeros(STOP-START) for r in REGIONS};sources=[];oks=[]
        if p['method']=='SRP-WM':
            folder=OUT/'srp_final_676/long/points'/p['point_id'];rec=read(folder/'result.json')
            assert b.sha(folder/'candidate_676.nc')==rec['full_host_sha256']
            with b.netCDF4.Dataset(folder/'candidate_676.nc') as nc:z=np.asarray(nc['sst'][-364:]).reshape(364,-1)[:,d['idx']].T
            original=np.concatenate([ds[a]['x'] for a in ds],axis=1)
            for rid,(sel,w) in ww.items():delta[rid]=w@(z[sel]-original[sel])
            sources=[dict(file=str((folder/'candidate_676.nc').relative_to(ROOT)),sha256=rec['full_host_sha256'])];oks=[bool(rec['detection']['marked']['claim_accept'])]
        else:
            for start,dd in ds.items():
                z,rec,ok=read_candidate(p,start,dd);sources.append(dict(file=str((source(p,start)/'candidate.nc').relative_to(ROOT)),sha256=rec['candidate_sha256']));oks.append(ok)
                for rid,(sel,w) in ww.items():delta[rid][start-START:start-START+52]=w@(z[sel]-dd['x'][sel])
        candidate_anoms={}
        for r in REGIONS:
            ref=reference['regions'][r['id']];cs=np.array(ref['series']);cs[START:STOP]+=delta[r['id']]
            rr=region_metrics(ref,cs,dates,weeks,reg,r);candidate_anoms[r['id']]=np.array(rr['regional']['candidate_anomaly'])
            row=dict(p,region=r['id'],detectable=all(oks),detection_by_host=oks,source_files=sources,**rr)
            rows.append(row);b.dump(OUT/'points'/p['point_id']/(r['id']+'.json'),row)
        oa=np.array(reference['regions']['wtio']['anomaly'])[START:STOP]-np.array(reference['regions']['setio']['anomaly'])[START:STOP]
        ca=candidate_anoms['wtio']-candidate_anoms['setio'];err=ca-oa
        season=sup.seasonal_metrics(oa,ca,dates[START:STOP])
        dm=dict(p,detectable=all(oks),mae_C=float(np.mean(abs(err))),bias_C=float(np.mean(err)),max_abs_C=float(np.max(abs(err))),correlation=float(np.corrcoef(oa,ca)[0,1]),
                sign_change_weeks=int(np.sum(np.sign(oa)!=np.sign(ca))),seasonal=season,official_IOD_event_classification=False)
        dm['continuous_status']='满足' if dm['mae_C']<=.05 and abs(dm['bias_C'])<=.05 and dm['correlation']>=.99 and season['seasonal_anomaly_mae']<=.05 and abs(season['seasonal_anomaly_bias'])<=.05 else '不满足'
        dmis.append(dm);print(p['point_id'],p['method'],'detected',all(oks),'event flips', {r['region']:r['event']['label_disagreement_count'] for r in rows[-7:]},flush=True)
    b.dump(OUT/'scientific_summary.json',dict(status='COMPLETE',rows=rows,DMI=dmis,weeks=364,regions=7,complete_seasons_per_region=27,RP2=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','short','long','evaluate']);ap.add_argument('--start',type=int,default=1409);args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='evaluate':evaluate()
    else:generate(args.start,args.stage)
