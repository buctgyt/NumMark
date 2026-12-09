#!/usr/bin/env python3
"""Extend calibrated pilot points to the Original-selected warm-event block.

No RP2, new model fit, spatial admission budget, or output amplification. Regions,
climatology, complete-season rule and tolerances are reused from existing RP1.
"""
from __future__ import annotations
import calibrate_detection_v3 as cal
b=cal.b
import argparse,contextlib,io,json,sys,hashlib
from pathlib import Path
from datetime import date,datetime,timezone
import numpy as np
import evaluate_independent_confirmation_v1 as ev
import run_supplement_v1 as sup
OUT=cal.OUT
EXT=OUT/'extension_1305_1357'
START,STOP=1305,1357
SCI_STOP=1409
ORIGINAL_MODULE=cal.ST_MODULE


def load_data(start=None,stop=None):
    start=START if start is None else start;stop=STOP if stop is None else stop
    previous=(b.START,b.STOP);b.START,b.STOP=1253,1305
    try:d=BASE_INPUTS()
    finally:b.START,b.STOP=previous
    with b.netCDF4.Dataset(b.ROOT/'data/processed/oisst_train_original.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False)
        d['packed']=np.ascontiguousarray(np.asarray(v[start:stop]).reshape(stop-start,-1)[:,d['idx']].T)
        d['x']=d['packed'].astype(float)*.01;d['times']=np.asarray(nc['time'][start:stop])
    if start>=1253 and stop<=1617:
        expected=np.load(b.ARRAYS/'eval_anomalies.npy',mmap_mode='r')[:,start-1253:stop-1253]
        assert np.array_equal(d['x']-np.load(b.ARRAYS/'train_mean.npy')[:,None],expected)
    return d


BASE_INPUTS=b.inputs


def eligible():
    d=json.loads((OUT/'detection_summary.json').read_text())
    return [dict(point_id=p['point_id'],method=p['method'],parameters=p['parameters']) for p in d['points'] if p['eligible']]


def prepare():
    cal.protocol();x,lat,lon,dates=ev.load_original();series=sup.regional_mean(x,lat,lon,(-5,5),(190,240));del x
    weeks=sup.iso_weeks(dates);clim=sup.weekly_climatology(series,weeks,dates);anom=sup.anomalies(series,weeks,clim)
    supports=[];selected=None
    for a in range(1305,1617,52):
        sup.START,sup.STOP=a,a+52;r=sup.episode_metrics(anom,anom,dates,weeks)
        supports.append(dict(indices=[a,a+52],positive=r['positive_weeks_original'],negative=r['valid_weeks']-r['positive_weeks_original']))
        if selected is None and supports[-1]['positive'] and supports[-1]['negative']:selected=[a,a+52]
    assert selected==[START,STOP]
    sup.START,sup.STOP=1253,SCI_STOP
    full=sup.episode_metrics(anom,anom,dates,weeks)
    assert full['positive_weeks_original']==53 and full['episode_durations_original']==[53]
    assert not full['original_positive_support']==0 and not (np.array(full['rolling_anomaly_original'])>np.array(full['frozen_threshold']))[-1]
    seasons=sup.seasonal_metrics(anom[1253:SCI_STOP],anom[1253:SCI_STOP],dates[1253:SCI_STOP]);assert seasons['complete_season_count']==11
    OUT.mkdir(exist_ok=True)
    b.dump(OUT/'scientific_reference.json',dict(Original_only_selection=supports,selected=selected,
        region=dict(lat=[-5,5],lon_east=[190,240]),series=series,anomaly=anom,iso_weeks=weeks,
        dates=[d.isoformat() for d in dates],climatology=clim,complete_seasons=seasons,
        threshold_source='Original-only 1991-2020 seasonal quantiles; retrospective reference includes evaluation years',
        task='weekly regional warm-anomaly episode; not official ONI or a daily marine-heatwave definition'))
    print('Original-only full-event support and 11 complete seasons confirmed',flush=True)


def accelerated_st_module(name,res=1.0):
    m=ORIGINAL_MODULE(name,res)
    if name=='watermark_embedding_sst':m.find_Pa_Pb=cal.fast_anchors
    else:
        cache={}
        def extract(sentinel,path,var,pa,pb,delta,log_csv):
            assert len(Path(sentinel).read_bytes())==27
            if path not in cache:
                with b.netCDF4.Dataset(path) as nc:
                    a=np.asarray(nc[var][:]);lat=np.asarray(nc['latitude'][:]);lon=np.asarray(nc['longitude'][:])
                cache[path]=cal.st_features(a,lat,lon)
            bits=cal.st_decode(cache[path],pa,pb,delta)
            Path(log_csv).write_text('bit_index,decoded_bit\n'+''.join(f'{i},{int(v)}\n' for i,v in enumerate(bits)))
            return bits
        m.qim_extract=extract
    return m


def extension_protocol(folder,points,host):
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/'protocol.json'
    if p.exists():assert b.sha(p)==(folder/'protocol.sha256').read_text().strip();return
    r=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),points=points,grid_sha256=b.sha(b.GRID),
        kind='scientific_extension_after_detection_calibration',data_indices=[START,STOP],embedding_detection_indices=host,
        original_reference_sha256=b.sha(OUT/'scientific_reference.json'),detection_summary_sha256=b.sha(OUT/'detection_summary.json'),
        fixed_thresholds_sha256=b.sha(OUT/'thresholds.json'),embedding_key='embed_001',parameters_unchanged_from_pilot=True,
        scientific_thresholds_unchanged=True,no_new_downstream_model_training=True,source_sha256=b.sha(Path(__file__)),
        ST_acceleration='same ordered farthest-pair search and published bit votes; exact fixtures checked before use',
        rp2=False,test_access=False)
    b.dump(p,r);(folder/'protocol.sha256').write_text(b.sha(p)+'\n')


def generate_short():
    points=[p for p in eligible() if p['method']!='SRP-WM'];d=load_data()
    folder=EXT/'short';extension_protocol(folder,points,[START,STOP])
    b.OUT=folder;b.grid=lambda:points;b.START,b.STOP=START,STOP;b.inputs=lambda:d
    if not (folder/'original.nc').exists():
        b.write_nc(folder/'original.nc',d['x'],d);b.write_nc(folder/'original_ascending.nc',d['x'],d,ascending=True)
    b.st.module=accelerated_st_module
    b.scan()


def generate_long():
    points=[p for p in eligible() if p['method']=='SRP-WM'];folder=EXT/'long'
    extension_protocol(folder,points,[STOP-676,STOP]);short=load_data();d=load_data(STOP-676,STOP)
    def save_long(path,y):
        b.START,b.STOP=STOP-676,STOP
        try:b.write_nc(path,y,d);out=b.read_nc(path,d);assert np.array_equal(out,y);return out
        finally:b.START,b.STOP=START,STOP
    if not (folder/'original_676.nc').exists():save_long(folder/'original_676.nc',d['x'])
    cfg=dict(basis=np.load(b.ARRAYS/'Phi_300.npy',mmap_mode='r'),singular=np.load(b.ARRAYS/'singular_values.npy'),indices=d['idx'],lat=d['lat'],nlon=360,indices_path=str(b.ARRAYS/'ocean_indices.npy'))
    key=b.manifest_key(b.read_hex_root(b.ROOT/'keys/watermark_v1.key'),'embed_001');method=b.Legacy('SRP-WM')
    for p in points:
        out=folder/'points'/p['point_id'];out.mkdir(parents=True,exist_ok=True)
        if (out/'result.json').exists():continue
        cfg.update(p['parameters']);y=method.embed(d['x'],b.PAYLOAD,key,cfg)
        z=save_long(out/'candidate_676.nc',y);w=z[:,-52:].copy();b.write_nc(out/'candidate.nc',w,short)
        assert np.array_equal(b.read_nc(out/'candidate.nc',short),w)
        det=b.detection_summary(method.detect(out/'candidate_676.nc',key,cfg),b.PAYLOAD)
        r=dict(p,status='COMPLETE',roundtrip_exact=True,candidate_sha256=b.sha(out/'candidate.nc'),full_host_sha256=b.sha(out/'candidate_676.nc'),
            detection=dict(marked=det),distortion=b.metrics(w,short),detection_host_weeks=676)
        b.dump(out/'result.json',r);print(p['point_id'],'extension correct claim',det['claim_accept'],flush=True)


def candidate(p,start):
    if start==1253:
        folder=cal.PILOT/('srp_long_host_v1' if p['method']=='SRP-WM' else 'pilot_v1')/'points'/p['point_id']
    else:folder=OUT/f'extension_{start}_{start+52}'/('long' if p['method']=='SRP-WM' else 'short')/'points'/p['point_id']
    rec=json.loads((folder/'result.json').read_text());assert rec['status']=='COMPLETE'
    assert b.sha(folder/'candidate.nc')==rec['candidate_sha256']
    d=load_data(start,start+52);previous=(b.START,b.STOP);b.START,b.STOP=start,start+52
    try:z=b.read_nc(folder/'candidate.nc',d,p['method'] in ('AK','HGW-OISST-adapted'),p['method']=='ST-Mark')
    finally:b.START,b.STOP=previous
    if p['method'] in ('AK','HGW-OISST-adapted'):z=z.astype(float)*.01
    alpha=json.loads((OUT/'thresholds.json').read_text())['AK_alpha'];det=rec['detection']['marked']
    detectable=det['native_p']<alpha if p['method']=='AK' else det['claim_accept']
    return z,rec,detectable


def scientific_status(t2,t3,t4,tol):
    ip=tol['T2_regional_weekly_anomaly']['pass'];ep=tol['T3_warm_episode']['pass'];sp=tol['T4_seasonal_monitor']['pass']
    tests2=[t2['regional_anomaly_mae']<=ip['mae_max_degree_C'],abs(t2['regional_anomaly_bias'])<=ip['abs_bias_max_degree_C'],t2['regional_anomaly_correlation']>=ip['correlation_min']-1e-12,t2['warm_neutral_cold_state_disagreement']<=ip['state_disagreement_max']]
    if not t3['original_positive_support'] or not t3['non_event_weeks_original']:status3='证据不足'
    else:
        tests3=[t3['disagreement']<=ep['state_disagreement_max'],t3['jaccard']>=ep['jaccard_min'],t3['f1']>=ep['f1_min'],abs(sum(t3['episode_durations_original'])-sum(t3['episode_durations_candidate']))<=ep['duration_difference_max_weeks'],t3['episode_intensity_mae_on_original_event_weeks']<=ep['intensity_mae_max_degree_C']]
        status3='满足' if all(tests3) else '不满足'
    tests4=[t4['complete_season_count']==11,t4['seasonal_anomaly_mae']<=sp['mae_max_degree_C'],abs(t4['seasonal_anomaly_bias'])<=sp['abs_bias_max_degree_C']]
    return dict(regional='满足' if all(tests2) else '不满足',event=status3,complete_seasons='满足' if all(tests4) else '不满足')


def evaluate():
    stop=SCI_STOP
    ref=json.loads((OUT/'scientific_reference.json').read_text());dates=[date.fromisoformat(s) for s in ref['dates']]
    series=np.array(ref['series']);anom=np.array(ref['anomaly']);weeks=np.array(ref['iso_weeks']);clim={int(k):v for k,v in ref['climatology'].items()}
    tol=json.loads((b.ROOT/'configs/rp1/rp1_confirmation_registry_v2.json').read_text())['tasks']
    d=load_data();idx=d['idx'];lats=d['lat'].astype(np.float64)[idx//360];lons=d['lon'][idx%360];sel=(lats>=-5)&(lats<=5)&(lons>=190)&(lons<=240)
    w=np.cos(np.deg2rad(lats[sel]));w/=w.sum();sup.START,sup.STOP=1253,SCI_STOP
    original1=load_data(1253,1305)['x'];original2=load_data(1305,1357)['x'];original3=load_data(1357,1409)['x']
    assert np.max(np.abs(w@original1[sel]-series[1253:1305]))<1e-12
    assert np.max(np.abs(w@original2[sel]-series[1305:1357]))<1e-12
    assert np.max(np.abs(w@original3[sel]-series[1357:1409]))<1e-12
    identity2=sup.index_metrics(series[1253:SCI_STOP],series[1253:SCI_STOP],anom[1253:SCI_STOP],anom[1253:SCI_STOP],weeks[1253:SCI_STOP])
    identity3=ev.episode_details(sup.episode_metrics(anom,anom,dates,weeks),dates[1253:SCI_STOP]);identity4=sup.seasonal_metrics(anom[1253:SCI_STOP],anom[1253:SCI_STOP],dates[1253:SCI_STOP])
    assert identity3['original_positive_support']==53 and identity3['non_event_weeks_original']==103
    assert identity4['complete_season_count']==11 and identity4['seasonal_anomaly_mae']==0
    b.dump(OUT/'scientific_identity.json',dict(T2=identity2,T3=identity3,T4=identity4,status='PASS'))
    rows=[]
    for p in eligible():
        z1,r1,ok1=candidate(p,1253);z2,r2,ok2=candidate(p,1305);z3,r3,ok3=candidate(p,1357)
        scientific_source='three verified 52-week files'
        if p['method']=='SRP-WM':
            full=OUT/'extension_1357_1409/long/points'/p['point_id']/'candidate_676.nc'
            assert b.sha(full)==r3['full_host_sha256']
            with b.netCDF4.Dataset(full) as nc:
                common=np.asarray(nc['sst'][-156:]).reshape(156,-1)[:,idx].T
            z1,z2,z3=common[:,:52],common[:,52:104],common[:,104:]
            scientific_source=dict(file=str(full.relative_to(b.ROOT)),sha256=r3['full_host_sha256'],indices=[1253,1409],rule='one coherent long-host candidate')
        # Apply the linear regional change to the SAME frozen Original series.
        # An identical field gives exactly zero, avoiding aggregation roundoff
        # being mistaken for a changed threshold label.
        cand=series.copy();cand[1253:1305]+=w@(z1[sel]-original1[sel]);cand[1305:1357]+=w@(z2[sel]-original2[sel]);cand[1357:1409]+=w@(z3[sel]-original3[sel])
        ca=sup.anomalies(cand,weeks,clim)
        t2=sup.index_metrics(series[1253:SCI_STOP],cand[1253:SCI_STOP],anom[1253:SCI_STOP],ca[1253:SCI_STOP],weeks[1253:SCI_STOP])
        t3=ev.episode_details(sup.episode_metrics(anom,ca,dates,weeks),dates[1253:SCI_STOP])
        t4=sup.seasonal_metrics(anom[1253:SCI_STOP],ca[1253:SCI_STOP],dates[1253:SCI_STOP])
        assert t4['complete_season_count']==11
        states=scientific_status(t2,t3,t4,tol)
        row=dict(p,calibrated_pilot_eligible=True,extension_detectable=bool(ok2 and ok3),extension_block_detection=[bool(ok2),bool(ok3)],scientific_evidence_eligible=bool(ok1 and ok2 and ok3),
                 statuses=states,T2=t2,T3=t3,T4=t4,series_windows=[[1253,1305],[1305,1357],[1357,1409]],
                 extension_source_sha256=[r2['candidate_sha256'],r3['candidate_sha256']],scientific_source=scientific_source,original_context_before_1253=True)
        b.dump(OUT/'science_points'/(p['point_id']+'.json'),row);rows.append(row)
        print(p['point_id'],p['method'],'extension detected',[ok2,ok3],states,flush=True)
    b.dump(OUT/'scientific_summary.json',dict(status='COMPLETE',points=rows,weeks=156,complete_seasons=11,original_warm_weeks=53,original_non_warm_weeks=103,
         task_scope='fixed Nino3.4 weekly proxy, retrospective climate reference; not official ONI or daily marine heatwave',
         boundary_scope='Original warm event returns to non-event within the evaluation window; full observed duration is 53 weeks; one event does not establish cross-event generalization',
         no_new_spatial_gate=True,rp2=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','short','long','evaluate']);parser.add_argument('--block-start',type=int,choices=[1305,1357],default=1305);args=parser.parse_args();a=args.stage
    START=args.block_start;STOP=START+52;EXT=OUT/f'extension_{START}_{STOP}'
    {'prepare':prepare,'short':generate_short,'long':generate_long,'evaluate':evaluate}[a]()
