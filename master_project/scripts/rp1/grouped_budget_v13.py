#!/usr/bin/env python3
"""Source-bound grouped budget development and subsequent temporal tests.

No frozen v9-v12 code or results are edited. Budget failure never clips a result.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from datetime import date
import hashlib
import hmac
import json
from pathlib import Path
import time
import traceback
import sys
import numpy as np
import netCDF4
from scipy.stats import beta
import run_expanded_panel_v9 as base
import panel_adapters_v9 as a9
import panel_adapters_v11 as a11
import panel_adapters_v12_final as a12
from repair_panel_runtime_v12 import plain

ROOT=base.ROOT
OUT=ROOT/'results/rp1_grouped_budget_v13'
CFG=ROOT/'configs/rp1/grouped_budget_v13/protocol.json'
read,dump,sha,write_csv=base.read,base.dump,base.sha,base.write_csv
core,science=base.core,base.science
NEW={a12.NSHGW,a12.ONTOLOGY,a12.MEDICAL,a12.SION,a12.ENERGY,a12.PHYSICS}
V11={'DatasetDWT-aligned-real-OISST-adapted','WATERMILL-pairing-OISST-adapted'}
BUDGETS=[dict(id='B1',rms_C=.001,max_C=.01),dict(id='B2',rms_C=.01,max_C=.05),dict(id='B3',rms_C=.05,max_C=.1)]


def points():
    pp=[]
    def add(method,stem,bits,settings,**common):
        for i,kw in enumerate(settings):
            pp.append(dict(id=f'{stem}_{i}',method=method,information_bits=bits,**common,**kw))
    add('AK','ak',0,[dict(gamma=10001),dict(gamma=1001)])
    add('HGW-OISST-adapted','hgw',64,[dict(profile='A'),dict(profile='B')])
    add('ST-Mark','st',16,[dict(delta=.02),dict(delta=.04)])
    add('QIM','qim',64,[dict(strength=.006),dict(strength=.012)])
    add('TabularMark','tabular',0,[dict(p=.01),dict(p=.02)],nw=300,k=2)
    add('RCV-adapted','rcv',64,[dict(n_pairs=100),dict(n_pairs=400)],group_days=13)
    add('WGTD-float-adapted','wgtd',0,[dict(m=20),dict(m=40)])
    add('Shehab-sparse-adapted','shehab',16,[dict(bound_C=.05),dict(bound_C=.1)],n_selected=8192)
    add('B2Mark-numeric-presence-adapted','b2',0,[dict(k=10000),dict(k=1000)],g=10,bounds=[-3.,45.])
    add('PKF-adapted','pkf',0,[dict(amplitude=.01),dict(amplitude=.03)],width=.05)
    add('SCPW-OISST-adapted','scpw',48,[dict(residual_fraction=.01),dict(residual_fraction=.03)])
    add('GAHSW-OISST-adapted','gahsw',64,[dict()])
    add('Farfoura-PEE-OISST-adapted','farfoura',48,[dict(gamma=1001),dict(gamma=101)])
    add('TAB-DRW-numeric-adapted','tabdrw',0,[dict(fraction=.1),dict(fraction=.3)],attenuation=.1)
    add('SDHSW-OISST-adapted','sdhsw',64,[dict(groups=16),dict(groups=48)],frequency=2)
    add('DatasetDWT-aligned-real-OISST-adapted','dwt',64,[dict(ratio=1.0005),dict(ratio=1.002)],reference_base=.001,coefficient_frame=3,max_cells=2048)
    add('WATERMILL-pairing-OISST-adapted','watermill',64,[dict(max_bit=0),dict(max_bit=1)],max_pairs_per_group=32,valid_min_C=-3.,valid_max_C=40.)
    add(a12.NSHGW,'nshgw',64,[dict()])
    add(a12.SION,'sion',64,[dict(bound_C=.05),dict(bound_C=.1)],group_length=8,max_groups=2048,confidence=.9,vfalse=.2,vtrue=.3,valid_min_C=-3.,valid_max_C=40.,search_iterations=32)
    add(a12.ONTOLOGY,'ontology',16,[dict(bound_C=.05),dict(bound_C=.1)],circle_ticks=5001,rotation_ticks=1,max_iterations=64)
    add(a12.MEDICAL,'medical',16,[dict(beta_scale=.5),dict(beta_scale=1.)],max_frames=1024)
    add(a12.PHYSICS,'physics',100,[dict(residual_scale=.5),dict(residual_scale=1.)],max_patches=512,model_tags=read(ROOT/'results/rp1_expanded_panel_v12/development/physics_selection.json')['model_tags'],variable_payload=False)
    add(a12.ENERGY,'energy',16,[dict(bound_C=.05),dict(bound_C=.1)],max_frames=1024)
    return pp


def adapter(p):
    return a12 if p['method'] in NEW else a11 if p['method'] in V11 else a9


def key_for(s,domain,i):
    return hmac.new(s['root'],f'RP1-v13/{s["dataset"]}/{domain}/{i}'.encode(),hashlib.sha256).digest()


def adjust_references(s):
    # v12's weekly relation lookup assumed the final 52 weeks of its old data.
    # Supply the actual dates for v13; source algorithm and climate are unchanged.
    if s['branch']=='weekly':
        rep=np.load(core.POD/'representation.npz')
        refs=[(rep['climatology_C'][s['iso_weeks']-1].T/.01,False)]
        import panel_adapters_v12 as old
        old._REFERENCES[('weekly',int(s['c']['time_ids'][0]),s['q'].shape[1])]=(refs,['weekly SST>fixed training seasonal climatology; date-aligned v13'])


def initialize():
    if CFG.exists():raise FileExistsError(CFG)
    groups=core.rows(ROOT/'results/rp1_expanded_panel_v12/method_grouped_comparison.csv')
    sources={}
    for version in ('v9','v11','v12'):
        p=ROOT/f'results/rp1_expanded_panel_{version}/protocol.json'
        cfg=read(p)
        for name,h in cfg['source_sha256'].items():
            if sha(ROOT/name)!=h:raise ValueError('Historical source changed '+name)
            sources[name]=h
    for p in [Path(__file__),ROOT/'scripts/rp1/panel_adapters_v12_final.py',ROOT/'scripts/rp1/repair_panel_runtime_v12.py']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    cfg=dict(id='rp1_grouped_budget_v13',created_utc=base.now(),points=points(),methods=23,
        authorization='User requested grouped budget comparison, new test data, progress on remaining10 entries',
        stage='development comparison then selection frozen before temporal testing',
        development=dict(daily='2020 full year; previously explored data',weekly='1565:1617; previously explored data'),
        calibration=dict(daily='2009 full year',weekly='1152:1204; prior training/development data',keys=20),
        test=dict(daily_years=[2024,2025],weekly_years=[2022],
            prior_contact='2022 weekly used in historical work incl RP2; temporal transfer for current frozen configs, not a globally untouched test set. Daily2024/2025 raw import/QA may exist; training of current neural models ends by2013.'),
        budgets=BUDGETS,budget_meaning='Joint upper ceilings on whole-array native RMS and max absolute change; research comparison budgets, not operational tolerances; no clipping; changed-cell RMS and density also reported',
        development_repeats=3,test_repeats=3,null_families_r0=20,
        selection='Per method/product/budget, require all three development trials computed and within both budget ceilings; minimize false-accept families, then maximize exact/presence detection count, then mean RMS, then id. Select union across budgets; if none fit, keep lowest-RMS computed configuration as explicitly outside-budget failure control. No scientific outcome used for selection.',
        payload='64bits for QIM/RCV/DWT/Sion/HGW/GAHSW/NSHGW/SDHSW/WATERMILL;48bits SCPW/Farfoura;16bits ST/Shehab/Ontology/Medical/Energy;fixed100 Physics;presence0. Paired key/message per dataset/repeat; truncate actual payload bytes before HGW embedding.',
        groups=groups,calibration_rule='Presence: max of method floor and nextafter(max of20 Original-key scores,+inf), frozen before development embeddings; test never recalibrates; exact decoded message otherwise.',
        comparison_limits='Same budget ceilings do not imply identical realized distortions or secret-key functions. Auxiliary bytes, Original access, labels, trained-model cost and payload separate. At most2 settings per method, one for GAHSW/NSHGW; no optimum claim. Old16bit DWT/Sion/WATERMILL evidence kept separately.',
        inference='Three repeats per fixed dataset; counts/ranges descriptive, not population success rates. No additional training seeds; trained checkpoint comparison conditional on current weights.',
        native='int16 ties-to-even; same source scale; fixed per-point uncertainty check; unavailable error remains unknown',
        actual_use_status='not_evaluated_no_sourced_operational_requirement',source_sha256=sources)
    dump(CFG,cfg);dump(OUT/'protocol.json',cfg)
    print('Frozen',len(cfg['points']),'settings,23methods',flush=True)


def extract_daily(year):
    folder=OUT/'data'/f'daily_{year}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():return
    coords=dict(np.load(core.REF/'coordinates.npz'));ids=coords['indices']
    dates=np.arange(f'{year}-01-01',f'{year+1}-01-01',dtype='datetime64[D]')
    if year==2026:dates=dates[dates<=np.datetime64('2026-06-18')]
    q=np.empty((len(dates),len(ids)),np.int16);err=q.copy();records=[]
    scale=read(core.REF/'extraction.json')['scale_factor']
    for i,day in enumerate(dates):
        path=ROOT/f'data/raw/oisst_v2_1_daily/{year}/oisst-avhrr-v02r01.{str(day).replace("-", "")}.nc'
        with netCDF4.Dataset(path) as ds:
            assert str(netCDF4.num2date(ds['time'][0],ds['time'].units))[:10]==str(day)
            np.testing.assert_array_equal(ds['lat'][:][ids//1440],coords['lat'])
            np.testing.assert_array_equal(ds['lon'][:][ids%1440],coords['lon'])
            for name,dest in [('sst',q),('err',err)]:
                v=ds[name];v.set_auto_maskandscale(False)
                assert v.dtype==np.dtype('int16') and float(v.scale_factor)==scale and float(v.add_offset)==0
                raw=np.asarray(v[:]).ravel()[ids]
                if name=='sst':assert not np.any(raw==v._FillValue)
                dest[i]=raw
        records.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),date=str(day)))
    np.save(folder/'original.npy',q);np.save(folder/'err.npy',err);np.save(folder/'dates.npy',dates)
    dump(folder/'manifest.json',dict(scale=scale,rows=len(dates),cells=len(ids),sources=records,
        arrays={p.name:sha(p) for p in folder.glob('*.npy')}))
    print('Extracted daily',year,len(dates),flush=True)


def daily_arrays(year):
    if year<=2021:
        dates=np.load(core.REF/'dates.npy');q=np.load(core.REF/'original_packed.npy',mmap_mode='r')
        keep=(dates>=np.datetime64(f'{year-1}-01-01'))&(dates<np.datetime64(f'{year+2}-01-01'))
        dates,q=dates[keep],np.array(q[keep]);ev=(dates>=np.datetime64(f'{year}-01-01'))&(dates<np.datetime64(f'{year+1}-01-01'))
        err=np.load(core.V9/'err_packed.npy',mmap_mode='r')
        ed=np.arange('2013-01-01','2022-01-01',dtype='datetime64[D]')
        ee=np.array(err[(ed>=np.datetime64(f'{year}-01-01'))&(ed<np.datetime64(f'{year+1}-01-01'))]).T if year>=2013 else None
    else:
        years=[year-1,year,year+1];dd=[];qq=[]
        for yr in years:
            folder=OUT/'data'/f'daily_{yr}'
            dd.append(np.load(folder/'dates.npy'));qq.append(np.load(folder/'original.npy'))
        dates,q=np.concatenate(dd),np.concatenate(qq);ev=(dates>=np.datetime64(f'{year}-01-01'))&(dates<np.datetime64(f'{year+1}-01-01'))
        ee=np.load(OUT/'data'/f'daily_{year}'/'err.npy').T
    return dates,q,ev,ee


def load_state(dataset):
    branch,token=dataset.split('_');cfg=read(CFG);root=base.read_hex_root(ROOT/'keys/watermark_v1.key')
    if branch=='daily':
        year=int(token);dates,q,ev,err=daily_arrays(year)
        scale=read(core.REF/'extraction.json')['scale_factor'];coords=dict(np.load(core.REF/'coordinates.npz'))
        c=dict(coords,nlon=1440,nlat=720,resolution=.25,time_ids=(dates[ev]-np.datetime64('1982-01-01')).astype(int),context=f'v13/{dataset}')
        x=q.astype(float)*scale;cl=dict(np.load(core.REF/'mhw_climatology.npz'));mmm=np.load(core.REF/'dhw_climatology.npz')['mmm']
        s=dict(dataset=dataset,branch=branch,year=year,cfg=cfg,root=root,scale=scale,c=c,q=np.ascontiguousarray(q[ev].T),err=err,dates=dates,ev=ev,full=x,cl=cl,mmm=mmm)
        return s
    ref=dict(np.load(core.POD/'evaluation_reference.npz'));idx=ref['ocean_flat_indices']
    source=ROOT/'data/sst.wkmean.1990-present.nc'
    with netCDF4.Dataset(source) as nc:
        dt=netCDF4.num2date(nc['time'][:],nc['time'].units)
        d=np.array([str(v)[:10] for v in dt],dtype='datetime64[D]')
        selected=np.arange(1565,1617) if token=='2020' else np.arange(1152,1204) if token=='cal' else np.flatnonzero((d>=np.datetime64(f'{token}-01-01'))&(d<np.datetime64(f'{int(token)+1}-01-01')))
        v=nc['sst'];v.set_auto_maskandscale(False);scale=float(v.scale_factor)
        q=np.asarray(v[selected]).reshape(len(selected),-1)[:,idx].T.copy()
        dates=d[selected];weeks=np.array([date.fromisoformat(str(d[i])).isocalendar()[1] for i in selected])
        source_lat=np.array(nc['lat'][:]);source_lon=np.array(nc['lon'][:])
    lat,lon=ref['coordinates'].T
    c=dict(indices=idx,lat=lat,lon=lon,region_id=np.zeros(len(lat),np.int8),nlon=360,nlat=180,resolution=1.,time_ids=selected,context=f'v13/{dataset}')
    if token=='2020':sigma=np.load(core.V9/'weekly/sigma_C.npy')[-52:].T
    else:
        from scipy.io import FortranFile
        folder=core.V9/'weekly/sources'
        with FortranFile(folder/'guess-oi.stat','r',header_dtype='>u4') as f:
            f.read_record('u1');fg=f.read_reals('>f4').astype(float).reshape(180,360)[::-1].ravel()[idx]
        with netCDF4.Dataset(folder/'err.complete.nc') as n:
            np.testing.assert_array_equal(n['lat'][:],source_lat)
            np.testing.assert_array_equal(n['lon'][:],source_lon)
            ep=n['err'];raw=np.ma.asarray(ep[selected]).reshape(len(selected),-1)[:,idx].filled(np.nan)
            ed=np.array([str(v)[:10] for v in netCDF4.num2date(n['time'][selected],n['time'].units)],dtype='datetime64[D]')
            np.testing.assert_array_equal(ed,dates)
            valid=np.isfinite(raw)&(raw>=0)&(raw<=1);sigma=np.where(valid,np.sqrt(np.maximum(raw,0))*fg,np.nan).T
    return dict(dataset=dataset,branch=branch,year=token,cfg=cfg,root=root,scale=scale,c=c,q=np.ascontiguousarray(q),sigma=sigma,dates=dates,iso_weeks=weeks,ref=ref)


def init_worker(dataset):
    global STATE
    STATE=load_state(dataset);adjust_references(STATE)
    if STATE['branch']=='daily':
        s=STATE;om,oc,oe=science.mhw_events(s['dates'],s['full'],s['cl']['seasonal'],s['cl']['threshold']);_,od,ol,ol7=science.dhw_metrics(s['full'],s['mmm'])
        s['original_science']=(om,oc,oe,od,ol,ol7)


def science_score(s,z,folder):
    x=s['full'];y=x.copy();y[s['ev']]=z.T*s['scale'];d=s['dates'];ev=s['ev'];trop=abs(s['c']['lat'])<=30
    om,oc,oe,od,ol,ol7=s['original_science']
    nm,nc,ne=science.mhw_events(d,y,s['cl']['seasonal'],s['cl']['threshold']);_,nd,nl,nl7=science.dhw_metrics(y,s['mmm'])
    aa,bb,_,_=core.old.complete_catalogs(oe,ne)
    start,end=f'{s["year"]}-01-01',f'{s["year"]}-12-31'
    cat,pairs,lost,new=science.compare_catalog(aa,bb,start,end)
    relevant=lambda e:e['start']<=end and e['end']>=start
    dh=nd[ev][:,trop]-od[ev][:,trop]
    r=dict(MHW_changes=int(np.count_nonzero(nm[ev]!=om[ev])),MHW_values=int(nm[ev].size),MHW_category_changes=int(np.count_nonzero(nc[ev]!=oc[ev])),MHW_context_changes=int(np.count_nonzero(nm[~ev]!=om[~ev])),
        MHW_excluded_original=sum(map(relevant,oe))-sum(map(relevant,aa)),MHW_excluded_candidate=sum(map(relevant,ne))-sum(map(relevant,bb)),
        DHW_max_C_weeks=float(abs(dh).max()),DHW_MAE_C_weeks=float(abs(dh).mean()),DHW_values=int(dh.size),**{'MHW_'+k:v for k,v in cat.items()})
    arrays={}
    for th in (4,8):r[f'DHW_ge{th}_changes']=int(np.count_nonzero((nd[ev][:,trop]>=th)!=(od[ev][:,trop]>=th)))
    for name,a,b,valid in [('MHW',om,nm,ev[:,None]),('DHW4',od>=4,nd>=4,ev[:,None]&trop),('DHW8',od>=8,nd>=8,ev[:,None]&trop)]:
        ti,ci=np.where((a!=b)&valid);arrays.update({name+'_time':ti,name+'_cell':ci,name+'_original':a[ti,ci],name+'_candidate':b[ti,ci]})
    np.savez_compressed(folder/'scientific_changes.npz',**arrays)
    dump(folder/'events.json',dict(summary=cat,pairs=pairs,lost=lost,new=new))
    return r


def calibration(p,branch):
    path=OUT/'calibration'/branch/(p['id']+'.json')
    if path.exists():return read(path)
    if p['method'] not in a9.PRESENCE:
        result=dict(threshold=1.,kind='exact known message',rows=[])
    else:
        s=load_state('daily_2009' if branch=='daily' else 'weekly_cal');x=s['q'].astype(float)*s['scale']
        det=a9.Detector(p,s['c'],s['scale'],{},{},x if p['method']=='TabularMark' else None);rows=[]
        for i in range(20):
            k=key_for(s,'calibration',i);r=det.decode(x,k,label='Original')
            rows.append(dict(index=i,score=float(r['score']),key_sha256=hashlib.sha256(k).hexdigest()))
        floor={'AK':3.719016,'TabularMark':4}.get(p['method'],-1e100)
        result=dict(threshold=max(floor,float(np.nextafter(max(r['score'] for r in rows),np.inf))),kind='separate-period Original-key calibration',dataset=s['dataset'],rows=rows,original_sha256=base.arrhash(s['q']))
    dump(path,result);return result


def trial_point(p):
    s=STATE;folder0=OUT/'runs'/s['dataset']/p['id'];x=s['q'].astype(float)*s['scale'];a=adapter(p)
    threshold=read(OUT/'calibration'/s['branch']/(p['id']+'.json'))['threshold'];rows=[]
    for i in range(3):
        folder=folder0/f'r{i:03d}'
        if (folder/'metrics.json').exists():rows.append(read(folder/'metrics.json'));continue
        folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
        k=key_for(s,'embedding',i);payload=key_for(s,'message',i)[:max(1,(p['information_bits']+7)//8)]
        if p['method']==a12.PHYSICS:payload=a12.neural.FIXED_PAYLOAD
        try:
            floating,side,aux,diag=a.embed(x,k,payload,p,s['c'],s['scale'])
            if not np.isfinite(floating).all():raise ValueError('Nonfinite candidate')
            q=np.rint(floating/s['scale']).astype(np.int64)
            if q.min()<=-32768 or q.max()>=32767:raise ValueError('Native overflow; no clipping')
            z=base.save_candidate(folder,s['q'],q.astype(np.int16));y=z.astype(float)*s['scale']
            dump(folder/'side.json',plain(side));np.savez_compressed(folder/'aux.npz',**aux)
            side=read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'))
            det=a.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
            decoded=det.decode(y,k,label='marked');original=det.decode(x,k,label='Original')
            draws=[dict(stage='positive',**base.evaluate(decoded,payload,p,threshold)),dict(stage='Original',**base.evaluate(original,payload,p,threshold))]
            if p['information_bits']:draws.append(dict(stage='wrong_single_bit_claim',**base.evaluate(decoded,bytes([payload[0]^128])+payload[1:],p,threshold)))
            null=[]
            for j in range(20 if i==0 else 1):
                nk=key_for(s,f'null/{i}',j);fam=[]
                for label,data in [('Original',x),('marked',y)]:
                    if p['method']==a12.PHYSICS:
                        claim=key_for(s,f'wrong_fixed_claim/{i}',j)[:13];result=base.evaluate(decoded if label=='marked' else original,claim,p,threshold);stage='wrong_fixed_claim'
                    else:
                        result=base.evaluate(det.decode(data,nk,label=label,wrong_reference=True),payload,p,threshold);stage='wrong_reference' if p['method']=='ST-Mark' else 'wrong_key'
                    draws.append(dict(stage=stage,dataset=label,family=j,**result));fam.append(result['accepted'])
                null.append(any(fam))
            restored=a.restoration(y,k,p,s['c'],s['scale'],side,aux);restored=None if restored is None else bool(np.array_equal(restored,s['q']))
            delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale'];changed=z!=s['q'];ticks=z.astype(np.int64)-s['q'].astype(np.int64)
            invalid=int(np.count_nonzero((z<(-300 if s['branch']=='daily' else -500))|(z>4500)))
            if s['branch']=='daily':
                missing=int(np.count_nonzero(changed&(s['err']<0)));violate=int(np.count_nonzero(changed&(s['err']>=0)&(abs(ticks)>=s['err'])))
            else:
                missing=int(np.count_nonzero(changed&~np.isfinite(s['sigma'])));violate=int(np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma'])))
            gate=not(invalid or missing or violate)
            row=dict(dataset=s['dataset'],branch=s['branch'],point=p['id'],method=p['method'],repeat=i,status='computed',information_bits=p['information_bits'],coded_bits=240 if p['method']=='QIM' else p['information_bits'],
                detected=draws[0]['accepted'],BER=draws[0]['BER'],correct_Original_accept=draws[1]['accepted'],null_accepted=sum(null),null_families=len(null),
                side_bytes=(folder/'side.json').stat().st_size+(folder/'aux.npz').stat().st_size,restoration_exact=restored,
                input_RMS_C=float(np.sqrt(np.mean(delta*delta))),input_max_C=float(abs(delta).max()),modified_values=int(changed.sum()),modified_fraction=float(changed.mean()),changed_RMS_C=float(np.sqrt(np.mean(delta[changed]**2))) if changed.any() else 0.,
                input_constraints_met=gate,invalid_range=invalid,missing_uncertainty_modified=missing,uncertainty_violations=violate,
                observed_gate=bool(gate and draws[0]['accepted'] and not draws[1]['accepted'] and not any(null)),
                actual_use_status='not_evaluated_no_sourced_operational_requirement')
            if s['branch']=='daily':row.update(science_score(s,z,folder))
            dump(folder/'detection.json',draws)
            dump(folder/'metadata.json',dict(parameters=p,dataset=s['dataset'],key_sha256=hashlib.sha256(k).hexdigest(),message_hex=payload.hex(),diagnostics=plain(diag),packed_sha256=base.arrhash(z),
                files_sha256={f.name:sha(f) for f in folder.glob('*') if f.is_file()},runtime_s=time.monotonic()-start))
        except Exception as exc:
            row=dict(dataset=s['dataset'],branch=s['branch'],point=p['id'],method=p['method'],repeat=i,status='runtime_failed',reason=str(exc),traceback=traceback.format_exc())
        dump(folder/'metrics.json',row);rows.append(row)
        print(s['dataset'],p['id'],i,row['status'],row.get('detected'),round(time.monotonic()-start,1),flush=True)
    return rows


def run(dataset,workers):
    cfg=read(CFG);pp=cfg['points']
    if dataset not in ('daily_2020','weekly_2020'):
        selected=read(OUT/'selection.json')['selected'][dataset.split('_')[0]]
        pp=[p for p in pp if p['id'] in selected]
    for p in pp:calibration(p,dataset.split('_')[0])
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(dataset,)) as pool:
        jobs=[pool.submit(trial_point,p) for p in pp]
        for f in as_completed(jobs):rows.extend(f.result())
    write_csv(OUT/'runs'/dataset/'metrics.csv',rows)


def budget_pass(r,b):
    return r.get('status')=='computed' and r['input_RMS_C']<=b['rms_C']+1e-12 and r['input_max_C']<=b['max_C']+1e-12


def select():
    if (OUT/'selection.json').exists():raise FileExistsError('Selection frozen')
    cfg=read(CFG);selected={};ledger=[];sources={}
    for branch in ('daily','weekly'):
        rows=[]
        for f in sorted((OUT/'runs'/f'{branch}_2020').glob('*/r*/metrics.json')):
            rows.append(read(f));sources[str(f.relative_to(ROOT))]=sha(f)
        assert len(rows)==len(cfg['points'])*3
        selected[branch]=[]
        for method in sorted({p['method'] for p in cfg['points']}):
            pp=[p for p in cfg['points'] if p['method']==method]
            def rr(p):return [r for r in rows if r['point']==p['id']]
            def rank(p):
                rs=rr(p)
                return (sum(r['null_accepted']+r['correct_Original_accept'] for r in rs),-sum(r['detected'] for r in rs),float(np.mean([r['input_RMS_C'] for r in rs])),p['id'])
            picked=[]
            for b in BUDGETS:
                good=[p for p in pp if len(rr(p))==3 and all(budget_pass(r,b) for r in rr(p))]
                winner=min(good,key=rank) if good else None
                ledger.append(dict(branch=branch,method=method,budget=b['id'],eligible_configurations=len(good),selected=None if winner is None else winner['id'],status='within_budget' if winner else 'no_tested_configuration_within_budget'))
                if winner:picked.append(winner['id'])
            if not picked:
                good=[p for p in pp if len(rr(p))==3 and all(r['status']=='computed' for r in rr(p))]
                if good:
                    fallback=min(good,key=lambda p:(np.mean([r['input_RMS_C'] for r in rr(p)]),p['id']))
                    picked=[fallback['id']];ledger.append(dict(branch=branch,method=method,budget='outside_budget_control',selected=fallback['id'],status='explicit_failure_control'))
                else:ledger.append(dict(branch=branch,method=method,budget='none',selected=None,status='runtime_failure_no_configuration'))
            selected[branch]+=sorted(set(picked))
    dump(OUT/'selection.json',dict(created_utc=base.now(),selected=selected,ledger=ledger,development_sha256=sources,rule=cfg['selection'],test_results_read=False))
    write_csv(OUT/'selection.csv',ledger);print('Frozen selection',selected,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','extract','run','select']);ap.add_argument('--dataset');ap.add_argument('--year',type=int);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=args.device
    if args.stage=='initialize':return initialize()
    if args.stage=='extract':return extract_daily(args.year)
    if args.stage=='select':return select()
    record=OUT/'execution'/f'{args.dataset}.json';dump(record,dict(status='RUNNING',pid=os.getpid(),started_utc=base.now()))
    try:
        run(args.dataset,args.workers);dump(record,dict(status='COMPLETE',finished_utc=base.now()))
    except Exception:
        dump(record,dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
