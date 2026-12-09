#!/usr/bin/env python3
"""Small RP1 native-parameter pilot. Never writes to historical result paths.

Run stages: prepare, scan, downstream, report. Failed detection is not exclusion.
The signed protocol is written before any watermark is generated. See protocol.json.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import argparse
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'SciWaterBench'),
               str(ROOT/'v2_srp_watermark/src'), str(ROOT/'scripts/rp1')]
sys.path.append('/home/gaoyutao/miniconda3/lib/python3.13/site-packages')
import numpy as np
import netCDF4
from owb.common import clean, sha
from owb.keys import manifest_key
from owb.payload import evaluate
from owb.methods import ScalarMethod, Legacy
from baselines_v07.methods import AK, TemporalDWT
from watermark.benchmark_contract.keys import read_hex_root
from watermark.hgw_adapter import core as hgw
from reproduction_phase1 import stmark_phase1 as st
import evaluate_independent_sdeim_v1 as ds
OUT = ROOT/'results/rp1_strength_study_v3/pilot_v1'
ARRAYS = ds.BASE/'original'
GRID = ROOT/'results/rp1_reorganization_v3/parameter_grid.csv'
START, STOP = 1253, 1305
PAYLOAD = bytes.fromhex('4f49535354563231')


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def grid():
    with GRID.open() as f:
        return [dict(point_id=f'p{i:03d}', method=r['method_id'],
                     parameters=json.loads(r['parameters_json']))
                for i, r in enumerate(csv.DictReader(f), 1)]


def inputs():
    idx = np.load(ARRAYS/'ocean_indices.npy')
    with netCDF4.Dataset(ROOT/'data/lsmask.nc') as nc:
        mask = np.asarray(nc['mask'][0]) == 1
    assert np.array_equal(np.flatnonzero(mask.ravel()), idx)
    with netCDF4.Dataset(ROOT/'data/processed/oisst_train_original.nc') as nc:
        v = nc['sst']; v.set_auto_maskandscale(False)
        packed = np.ascontiguousarray(np.asarray(v[START:STOP]).reshape(STOP-START,-1)[:,idx].T)
        lat, lon, times = [np.asarray(nc[k][:]) for k in ('lat','lon','time')]
        tunits, calendar = nc['time'].units, getattr(nc['time'], 'calendar', 'standard')
    x = packed.astype(np.float64)*0.01
    mean = np.load(ARRAYS/'train_mean.npy')
    truth = np.load(ARRAYS/'eval_anomalies.npy', mmap_mode='r')[:,:STOP-START]
    assert np.array_equal(x-mean[:,None], truth), 'Original decode/order differs from frozen model'
    return dict(idx=idx,mask=mask,packed=packed,x=x,lat=lat,lon=lon,times=times[START:STOP],tunits=tunits,calendar=calendar)


def write_nc(path, y, d, packed=False, ascending=False):
    """No lossy compression/repacking. ST needs an ascending coordinate view."""
    dtype = 'i2' if packed else ('f4' if y.dtype == np.float32 else 'f8')
    fill = 32767 if packed else np.nan
    a = np.full((STOP-START,180*360),fill,dtype=dtype)
    a[:,d['idx']] = y.T
    a = a.reshape(STOP-START,180,360)
    if ascending: a = a[:,::-1,:]
    with netCDF4.Dataset(path,'w') as nc:
        for n,k in zip(('time','latitude','longitude'),a.shape): nc.createDimension(n,k)
        for n,values in [('time',d['times']),('latitude',d['lat'][::-1] if ascending else d['lat']),('longitude',d['lon'])]:
            nc.createVariable(n,'f8',(n,))[:] = values
        nc['time'].units=d['tunits']; nc['time'].calendar=d['calendar']
        v=nc.createVariable('sst',dtype,('time','latitude','longitude'),fill_value=fill,zlib=True,complevel=1,
                            chunksizes=(1,180,360))
        v.units='degree_Celsius'
        if packed: v.scale_factor=np.float64(.01); v.add_offset=np.float64(0); v.set_auto_maskandscale(False)
        v[:] = a


def read_nc(path,d,packed=False,ascending=False):
    with netCDF4.Dataset(path) as nc:
        assert np.array_equal(nc['time'][:],d['times'])
        assert np.array_equal(nc['latitude'][:],d['lat'][::-1] if ascending else d['lat'])
        assert np.array_equal(nc['longitude'][:],d['lon'])
        v=nc['sst'];v.set_auto_maskandscale(False);a=np.asarray(v[:])
    if ascending: a=a[:,::-1,:]
    ocean = np.ascontiguousarray(a.reshape(STOP-START,-1)[:,d['idx']].T)
    assert np.isfinite(ocean).all()
    assert np.all(a[:,~d['mask']]==32767) if packed else np.all(np.isnan(a[:,~d['mask']]))
    return ocean


def prepare():
    if (OUT/'protocol.json').exists():
        verify_protocol(); print('Existing protocol verified; no overwrite',flush=True); return
    OUT.mkdir(parents=True,exist_ok=True)
    points=grid();assert len(points)==64
    frozen=json.loads((ds.BASE/'manifest.json').read_text())
    verified={}
    for p,h in frozen['artifacts'].items():
        assert sha(ROOT/p)==h, p
        verified[p]=h
    d=inputs()
    dates=netCDF4.num2date(d['times'][[0,-1]],d['tunits'],calendar=d['calendar'])
    protocol=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),kind='exploratory_pilot_not_independent_confirmation',
        points=points,grid_sha256=sha(GRID),fit_indices=[0,START],evaluation_indices=[START,STOP],
        date_range=[str(a) for a in dates],ocean_points=len(d['idx']),test_access=False,
        known_previously_observed_evaluation_period=True,embedding_key_id='embed_001',wrong_key_ids=['wrong_001'],
        negative_checks='one Original and one wrong key per point; ST Original and swapped Pa/Pb; not FPR certification',
        fixed_payload_hex=PAYLOAD.hex(),hgw_payload_rule='repeat fixed 8-byte payload then truncate to registered length',
        st_payload='pinned published watermark2.bin, 216 bits; source-defined NC >= 0.75 and separate exact-recovery check',
        precision='AK/HGW: native packed int16 at .01 C; ST: native float32; others: float64; NetCDF lossless compression only',
        detector_truth_access='no expected bits passed to decoder; known claim checked separately by evaluator; AK has no message',
        srp_basis='frozen train-only Phi_300 and singular values; native temporal embedding projection on pilot host',
        st_reference='native anchors calculated from pilot Original once; reference is allowed detector side information',
        downstream=dict(seeds=list(range(10)),device='cpu',mode='existing fixed-model CPU inference; no training',
            inclusion='all saved candidates with exact roundtrip, including detection failures; no distortion gate',
            metrics=['mean weekly relative reconstruction error against Original anomaly truth','paired task error difference',
                     'reconstruction output difference RMS and maximum, degree C'],
            inference_scope='descriptive exploration only; seed intervals are not independent temporal replication'),
        old_distortion_gate=False,post_embedding_rescale_or_clip=False,rounding_attacks=False,
        model_artifact_sha256=verified,source_runner_sha256=sha(Path(__file__)),
        runtime=dict(python=sys.version,numpy=np.__version__,torch=ds.torch.__version__,cuda_available=ds.torch.cuda.is_available()))
    dump(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    write_nc(OUT/'original.nc',d['x'],d)
    write_nc(OUT/'original_ascending.nc',d['x'],d,ascending=True)
    assert np.array_equal(read_nc(OUT/'original.nc',d),d['x'])
    dump(OUT/'preflight.json',dict(status='PASS',frozen_model_files_verified=len(verified),
        original_decode_and_readback_exact=True,original_sha256=sha(OUT/'original.nc')))
    print('Protocol and Original saved; all frozen model hashes and source identity passed',flush=True)


def verify_protocol():
    p=OUT/'protocol.json'
    assert sha(p)==(OUT/'protocol.sha256').read_text().strip()
    r=json.loads(p.read_text()); assert r['points']==grid() and r['grid_sha256']==sha(GRID)
    return r


def metrics(y,d):
    diff=y.astype(float)-d['x']; w=np.cos(np.deg2rad(d['lat'][d['idx']//360])); w/=w.sum()
    weekly=np.sqrt(w@np.square(diff))
    return dict(rms_C=np.sqrt(np.mean(diff**2)),area_weighted_weekly_rms_mean_C=weekly.mean(),
                area_weighted_rms_C=np.sqrt(np.mean(weekly**2)),max_abs_C=np.max(np.abs(diff)),
                p95_abs_C=np.quantile(np.abs(diff),.95),changed_fraction=np.mean(diff!=0),
                minimum_C=y.min(),maximum_C=y.max())


def detection_summary(result,payload):
    e=evaluate(result,payload)
    return {**result,**e,'native_accept':bool(result.get('native_accept',result.get('accept',False))),
            'claim_accept':bool(result.get('native_accept',result.get('accept',False)) and e['payload_recovered'])}


def scan():
    verify_protocol();d=inputs();x=d['x'];packed=d['packed']
    secret=read_hex_root(ROOT/'keys/watermark_v1.key')
    key=manifest_key(secret,'embed_001');wrong=manifest_key(secret,'wrong_001')
    ak=AK();dw=TemporalDWT(); srp=Legacy('SRP-WM');scalar={m:ScalarMethod(m) for m in ('SS','QIM')}
    akcfg=dict(lat_index=d['idx']//360,lon_index=d['idx']%360,time_start=START)
    akstate=None;dwstate=None;ststate=None
    srpcfg=dict(basis=np.load(ARRAYS/'Phi_300.npy',mmap_mode='r'),singular=np.load(ARRAYS/'singular_values.npy'),
                indices=d['idx'],lat=d['lat'],nlon=360,indices_path=str(ARRAYS/'ocean_indices.npy'))
    pk=(d['idx'][:,None]+np.arange(START,STOP)[None,:]*180*360).ravel()
    for point in grid():
        m=point['method'];p=point['parameters'];folder=OUT/'points'/point['point_id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():
            old=json.loads((folder/'result.json').read_text());assert old['parameters']==p and old['method']==m
            if old.get('candidate_sha256'):assert sha(folder/'candidate.nc')==old['candidate_sha256']
            print(point['point_id'],m,'already recorded',flush=True);continue
        start=time.monotonic();r=dict(point,status='RUNNING');dump(folder/'started.json',r)
        try:
            cfg=dict(p);side={};payload=PAYLOAD;integer=m in ('AK','HGW-OISST-adapted');ascending=m=='ST-Mark'
            if m=='AK':
                cfg.update(akcfg)
                if akstate is None: akstate=ak.prepare(packed,key,cfg)
                y,side=ak.embed_prepared(packed,akstate,cfg)
            elif m=='HGW-OISST-adapted':
                payload=(PAYLOAD*4)[:p['payload_bits']//8]
                out,side,diag=hgw.embed(packed.ravel(),pk,payload,key=key,profile=p['profile'])
                y=out.astype(np.int16).reshape(packed.shape);r['embedding_diagnostics']=diag
            elif m=='SRP-WM':
                cfg.update(srpcfg)
                # Native SRP projects out a temporal subspace. A short host may
                # leave no carrier dimension; never amplify roundoff into a mark.
                from srpwm.core import build_temporal_basis
                v=((x-x.mean(axis=1)[:,None]).T@cfg['basis'])/cfg['singular'][:300][None,:]
                _,qt=build_temporal_basis(v)
                r['temporal_projection']={'pair_dimension':x.shape[1]//2,'removed_rank':qt.shape[1]}
                if qt.shape[1]>=x.shape[1]//2:
                    raise ValueError('HOST_TOO_SHORT_FOR_NATIVE_SRP_RANK_300: temporal projection leaves zero carrier dimensions; do not normalize floating-point residue')
                y=srp.embed(x,payload,key,cfg)
            elif m in ('SS','QIM'):y=scalar[m].embed(x,payload,key,cfg)
            elif m=='TemporalDWT-QIM':
                if dwstate is None:dwstate=dw.prepare(x,key)
                y=dw.embed_prepared(x,payload,dwstate,cfg)
            elif m=='ST-Mark':
                if ststate is None:
                    sm=json.loads((st.OUT/'source_manifest.json').read_text())
                    for f in sm['files']:assert sha(st.SRC/f['file'])==f['sha256']
                    emb,ext=st.module('watermark_embedding_sst'),st.module('watermark_extraction_sst')
                    a=np.full((STOP-START,180*360),np.nan);a[:,d['idx']]=x.T;a=a.reshape(STOP-START,180,360)[:,::-1,:].copy()
                    with (OUT/'st_prepare.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        pts=emb.extract_candidate_points(a,d['lon'],d['lat'][::-1],None,d['mask'][::-1,:])
                        print('Computing native Pa/Pb',flush=True);pa,pb=emb.find_Pa_Pb(pts)
                    mark=np.asarray(emb.load_watermark(str(st.SRC/'watermark2.bin')),dtype=np.uint8)
                    assert len(mark)==216
                    (OUT/'st_public_length.bin').write_bytes(bytes(27))
                    dump(OUT/'st_reference.json',dict(Pa=pa,Pb=pb,points=len(pts),source_manifest_sha256=sha(st.OUT/'source_manifest.json')))
                    ststate=(emb,ext,a,pts,pa,pb,mark)
                emb,ext,a,pts,pa,pb,mark=ststate
                with (folder/'embedding.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    sy=emb.qim_embed(a,d['lon'],d['lat'][::-1],None,pts,pa,pb,mark,p['delta'],str(folder/'embedding.csv'))
                y=sy[:,::-1,:].reshape(STOP-START,-1)[:,d['idx']].T.copy();side=dict(Pa=pa,Pb=pb,public_length=216)
            else:raise ValueError(m)
            dump(folder/'side_information.json',side)
            r['side_information_bytes']=(folder/'side_information.json').stat().st_size
            r['payload_bits']=None if m=='AK' else (216 if m=='ST-Mark' else len(payload)*8)
            r['coded_bits']=240 if m in ('SRP-WM','SS','QIM','TemporalDWT-QIM') else r['payload_bits']
            r['payload_bits_per_host_value']=r['payload_bits']/x.size if r['payload_bits'] is not None else None
            path=folder/'candidate.nc';write_nc(path,y,d,integer,ascending)
            z=read_nc(path,d,integer,ascending);assert np.array_equal(z,y),'Serialization altered embedded numbers'
            physical=z.astype(float)*.01 if integer else z.astype(float)
            r.update(status='SAVED',roundtrip_exact=True,candidate_sha256=sha(path),dtype=str(z.dtype),distortion=metrics(physical,d))
            # Preserve readable candidates even if a detector raises; downstream still includes them.
            dump(folder/'saved.json',r)
            def detect(data,k,label,path_override=None):
                if m=='AK':
                    v=ak.detect(np.ascontiguousarray(data,dtype=np.int16),k,cfg);return {**v,'claim_accept':v['native_accept']}
                if m=='HGW-OISST-adapted':
                    v=hgw.extract(data.ravel(),pk,side,k);check=hgw.verify(v,payload)
                    return {**v,**check,'native_accept':check['accepted'],'claim_accept':check['accepted'],
                            'payload_BER_including_erasures':1-check['full_payload_accuracy']}
                if m=='ST-Mark':
                    ref=(pb,pa) if label=='wrong' else (pa,pb)
                    with (folder/(label+'.log')).open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        bits=np.asarray(ext.qim_extract(str(OUT/'st_public_length.bin'),str(path_override or path),'sst',*ref,p['delta'],str(folder/(label+'.csv'))),dtype=np.uint8)
                    v=st.score(bits,mark)
                    return {**v,'native_accept':v['paper_NC_ge_075'],'claim_accept':v['exact_recovery'],'bits':bits.tolist()}
                if m=='SRP-WM':v=srp.detect(path_override or path,k,cfg)
                elif m=='TemporalDWT-QIM':v=dw.detect(data,k,cfg)
                else:v=ScalarMethod(m).detect(data,k,cfg)  # separate decoder leaves embed maps unchanged
                return detection_summary(v,payload)
            r['detection']=dict(marked=detect(z,key,'marked'),original=detect(packed if integer else x,key,'original',OUT/('original_ascending.nc' if ascending else 'original.nc')),wrong=detect(z,wrong,'wrong'))
            if m=='HGW-OISST-adapted':
                restored=hgw.restore(z.ravel(),pk,side,key)
                r['restoration_exact']=bool(np.array_equal(restored,packed.ravel()));assert r['restoration_exact']
            r['status']='COMPLETE'
        except Exception as exc:
            r.update(status='DETECTOR_ERROR' if r.get('roundtrip_exact') else 'EMBED_OR_SAVE_ERROR',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
            if 'HOST_TOO_SHORT_FOR_NATIVE_SRP' in str(exc):r['status']='HOST_INCOMPATIBLE'
        r['executed_runner_sha256']=sha(Path(__file__))
        r['runtime_seconds']=time.monotonic()-start;dump(folder/'result.json',r)
        print(point['point_id'],m,r['status'],'claim=',r.get('detection',{}).get('marked',{}).get('claim_accept'),'rms=',r.get('distortion',{}).get('rms_C'),flush=True)


def downstream(require_complete=True):
    protocol=verify_protocol();d=inputs(); ds.torch.set_num_threads(4);ds.torch.use_deterministic_algorithms(True)
    for path,h in protocol['model_artifact_sha256'].items():assert sha(ROOT/path)==h
    train=np.load(ARRAYS/'train_anomalies.npy',mmap_mode='r');mean=np.load(ARRAYS/'train_mean.npy')
    phi=np.load(ARRAYS/'Phi_300.npy');bp=np.load(ARRAYS/'B_pseudoinverse.npy');z=np.load(ARRAYS/'Z.npy');sensors=np.load(ARRAYS/'cpqr_sensor_indices.npy')
    models=ds.load_models(ds.BASE,train,sensors);truth=d['x']-mean[:,None]
    def reconstruct(a,model):
        inp=a[sensors]
        xi=ds.denormalize(ds.predict_with_burn_in(model['model'],model['burn'],ds.normalize(inp,model['input_stats'])),model['target_stats'])
        return phi@(bp@inp+z@xi)
    original={s:reconstruct(truth,m) for s,m in models.items()}
    original_metrics={s:ds.reconstruction_metrics(a,truth) for s,a in original.items()}
    baseline=np.array([v['mean_relative_error'] for v in original_metrics.values()])
    # End-to-end identity, including source decode and paired CPU model inference.
    for s,m in models.items():assert np.array_equal(reconstruct(read_nc(OUT/'original.nc',d)-mean[:,None],m),original[s])
    dump(OUT/'downstream_original.json',dict(mean_relative_error=baseline.mean(),seed_sd=baseline.std(ddof=1),
         seed_rows=[dict(seed=s,**v) for s,v in original_metrics.items()],identity_exact_all_seeds=True))
    for point in grid():
        folder=OUT/'points'/point['point_id'];rp=folder/'result.json'
        if not rp.exists() and not require_complete:continue
        assert rp.exists(),'Finish all scan points before final downstream stage'
        r=json.loads(rp.read_text());target=folder/'downstream.json'
        if target.exists():continue
        if not r.get('roundtrip_exact'):
            dump(target,dict(status='NOT_EVALUABLE',reason=r.get('error')));continue
        assert sha(folder/'candidate.nc')==r['candidate_sha256']
        integer=point['method'] in ('AK','HGW-OISST-adapted')
        raw=read_nc(folder/'candidate.nc',d,integer,point['method']=='ST-Mark')
        a=raw.astype(float)*.01 if integer else raw.astype(float);a-=mean[:,None]
        rows=[]
        for seed,model in models.items():
            rec=reconstruct(a,model);sc=ds.reconstruction_metrics(rec,truth);diff=rec-original[seed]
            rows.append(dict(seed=seed,task_mean_relative_error=sc['mean_relative_error'],task_rmse_C=sc['rmse'],
                task_delta_relative_error=sc['mean_relative_error']-original_metrics[seed]['mean_relative_error'],
                output_difference_rms_C=np.sqrt(np.mean(diff**2)),output_difference_max_C=np.max(np.abs(diff))))
        delta=np.array([v['task_delta_relative_error'] for v in rows]);interval=ds.ci95(delta)
        dump(target,dict(status='COMPLETE',seed_rows=rows,task_error_mean=np.mean([v['task_mean_relative_error'] for v in rows]),
            task_delta_mean=delta.mean(),task_delta_seed_ci95=interval,
            output_difference_rms_mean_C=np.mean([v['output_difference_rms_C'] for v in rows]),
            output_difference_max_C=max(v['output_difference_max_C'] for v in rows),
            historical_margin_005_descriptive_only=bool(interval[0]>=-.005 and interval[1]<=.005),
            no_new_scientific_safe_threshold=True))
        print('downstream',point['point_id'],point['method'],'delta_RE',delta.mean(),flush=True)


def report():
    verify_protocol();rows=[]
    for point in grid():
        folder=OUT/'points'/point['point_id'];r=json.loads((folder/'result.json').read_text())
        task=json.loads((folder/'downstream.json').read_text())
        det=r.get('detection',{});pos=det.get('marked',{})
        row=dict(point_id=point['point_id'],method=point['method'],parameters=json.dumps(point['parameters'],sort_keys=True),
            status=r['status'],save_exact=r.get('roundtrip_exact',False),native_detect=pos.get('native_accept'),exact_claim=pos.get('claim_accept'),
            coded_BER=pos.get('coded_BER'),payload_BER=pos.get('payload_BER',pos.get('payload_BER_including_erasures')),
            original_native_accept=det.get('original',{}).get('native_accept'),wrong_native_accept=det.get('wrong',{}).get('native_accept'),
            original_exact_claim=det.get('original',{}).get('claim_accept'),wrong_exact_claim=det.get('wrong',{}).get('claim_accept'),
            **r.get('distortion',{}),downstream_status=task['status'],task_error=task.get('task_error_mean'),
            task_delta=task.get('task_delta_mean'),output_difference_rms_C=task.get('output_difference_rms_mean_C'),
            historical_margin_005_descriptive_only=task.get('historical_margin_005_descriptive_only'),error=r.get('error'))
        rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    dump(OUT/'summary.json',dict(status='COMPLETE',points=rows,scope='pilot; no final scientific pass/fail; negatives do not certify FPR'))
    print('Report:',OUT/'results.csv',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','scan','downstream','downstream-ready','report'])
    stage=parser.parse_args().stage
    if stage=='downstream-ready':downstream(require_complete=False)
    else:globals()[stage]()
