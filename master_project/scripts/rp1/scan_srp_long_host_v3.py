#!/usr/bin/env python3
"""Native SRP rank-300 supplement: 676-week embed/detect, shared 52-week task test.

A 52-week host leaves no temporal carrier dimensions. Do not turn roundoff into
watermark. Detection support differs from the other methods and is reported so.
"""
from __future__ import annotations
import scan_baseline_parameters_v3 as b
import numpy as np
import json,time,traceback
from pathlib import Path
from datetime import datetime,timezone

SHORT=b.OUT
OUT=b.ROOT/'results/rp1_strength_study_v3/srp_long_host_v1'
LONG_START,LONG_STOP=629,1305
ALL_POINTS=b.grid()
POINTS=[p for p in ALL_POINTS if p['method']=='SRP-WM']
b.OUT=OUT
b.grid=lambda:POINTS


def prepare():
    if (OUT/'protocol.json').exists():b.verify_protocol();return
    OUT.mkdir(parents=True,exist_ok=True)
    proto=json.loads((SHORT/'protocol.json').read_text())
    proto.update(created_at_utc=datetime.now(timezone.utc).isoformat(),points=POINTS,
        kind='exploratory_native_SRP_long_host_supplement',
        embedding_detection_indices=[LONG_START,LONG_STOP],evaluation_indices=[1253,1305],
        native_host_weeks=676,short_host_failure='26 paired-week dimensions removed by rank-300 temporal projection',
        support_caveat='676 weeks for embedding and detection, versus 52 for other methods; detection success is not directly comparable',
        selection_rule='13 complete 52-week blocks ending at shared pilot STOP; 38 temporal directions remain after rank 300. Not the minimum possible host length.',
        model_fit_unchanged=True,source_runner_sha256=b.sha(Path(__file__)))
    b.dump(OUT/'protocol.json',proto);(OUT/'protocol.sha256').write_text(b.sha(OUT/'protocol.json')+'\n')
    d=b.inputs();b.write_nc(OUT/'original.nc',d['x'],d)
    print('SRP supplementary protocol saved before embedding',flush=True)


def scan():
    b.verify_protocol();short=b.inputs();d=dict(short)
    with b.netCDF4.Dataset(b.ROOT/'data/processed/oisst_train_original.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False)
        d['packed']=np.ascontiguousarray(np.asarray(v[LONG_START:LONG_STOP]).reshape(676,-1)[:,d['idx']].T)
        d['x']=d['packed'].astype(float)*.01;d['times']=np.asarray(nc['time'][LONG_START:LONG_STOP])
    def write_long(path,y):
        b.START,b.STOP=LONG_START,LONG_STOP
        try:
            b.write_nc(path,y,d);z=b.read_nc(path,d);assert np.array_equal(y,z);return z
        finally:b.START,b.STOP=1253,1305
    original_path=OUT/'original_676.nc'
    if not original_path.exists():write_long(original_path,d['x'])
    secret=b.read_hex_root(b.ROOT/'keys/watermark_v1.key')
    key=b.manifest_key(secret,'embed_001');wrong=b.manifest_key(secret,'wrong_001')
    cfg=dict(basis=np.load(b.ARRAYS/'Phi_300.npy',mmap_mode='r'),singular=np.load(b.ARRAYS/'singular_values.npy'),indices=d['idx'],lat=d['lat'],nlon=360,indices_path=str(b.ARRAYS/'ocean_indices.npy'))
    from srpwm.core import build_temporal_basis
    v=((d['x']-d['x'].mean(axis=1)[:,None]).T@cfg['basis'])/cfg['singular'][:300][None,:]
    _,qt=build_temporal_basis(v);assert qt.shape[1]<338
    method=b.Legacy('SRP-WM');print('Preparing native SRP carrier; removed temporal rank',qt.shape[1],flush=True)
    method.prepare(d['x'],key,b.PAYLOAD,cfg)
    assert np.isfinite(method.raw).all() and np.sqrt(np.mean(method.raw**2))>1e-8
    b.dump(OUT/'carrier_diagnostic.json',dict(pair_dimension=338,removed_rank=qt.shape[1],remaining_dimension=338-qt.shape[1],projected_carrier_rms=np.sqrt(np.mean(method.raw**2))))
    for point in POINTS:
        folder=OUT/'points'/point['point_id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():continue
        t=time.monotonic();r=dict(point)
        try:
            cfg.update(point['parameters']);y=method.embed(d['x'],b.PAYLOAD,key,cfg)
            path=folder/'candidate_676.nc';z=write_long(path,y)
            r['embedding_detection_host_distortion']=b.metrics(z,d)
            window=z[:,-52:].copy();b.write_nc(folder/'candidate.nc',window,short)
            assert np.array_equal(b.read_nc(folder/'candidate.nc',short),window)
            r.update(roundtrip_exact=True,candidate_sha256=b.sha(folder/'candidate.nc'),full_host_sha256=b.sha(path),
                distortion=b.metrics(window,short),dtype=str(z.dtype),payload_bits=64,coded_bits=240,
                detection_host_weeks=676,downstream_host_weeks=52,detector_support_differs_from_other_methods=True)
            r['detection']={}
            for label,k,fp in [('marked',key,path),('original',key,original_path),('wrong',wrong,path)]:
                r['detection'][label]=b.detection_summary(method.detect(fp,k,cfg),b.PAYLOAD)
            r['status']='COMPLETE'
        except Exception as exc:r.update(status='ERROR',error=str(exc),traceback=traceback.format_exc())
        r['runtime_seconds']=time.monotonic()-t;r['executed_runner_sha256']=b.sha(Path(__file__))
        b.dump(folder/'result.json',r)
        print(point['point_id'],r['status'],'claim',r.get('detection',{}).get('marked',{}).get('claim_accept'),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','scan','downstream','report']);a=p.parse_args().stage
    if a in ('downstream','report'):getattr(b,a)()
    else:globals()[a]()
