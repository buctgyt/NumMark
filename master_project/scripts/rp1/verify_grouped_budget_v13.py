#!/usr/bin/env python3
"""Readback, deterministic embedding/detection/science and model replay checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import hashlib
import numpy as np
import grouped_budget_v13 as g


def check_point(point):
    s=g.STATE;p=next(p for p in s['cfg']['points'] if p['id']==point);a=g.adapter(p)
    x=s['q'].astype(float)*s['scale'];count=0
    threshold=g.read(g.OUT/'calibration'/s['branch']/(p['id']+'.json'))['threshold']
    for i in range(3):
        folder=g.OUT/'runs'/s['dataset']/point/f'r{i:03d}';r=g.read(folder/'metrics.json');meta=g.read(folder/'metadata.json')
        assert r['status']=='computed'
        for f,h in meta['files_sha256'].items():assert g.sha(folder/f)==h,(folder,f)
        z=g.base.load_candidate(folder,s['q']);delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale']
        assert float(np.sqrt(np.mean(delta*delta)))==r['input_RMS_C']
        assert float(abs(delta).max())==r['input_max_C']
        assert int(np.count_nonzero(z!=s['q']))==r['modified_values']
        key=g.key_for(s,'embedding',i);claim=bytes.fromhex(meta['message_hex'])
        assert hashlib.sha256(key).hexdigest()==meta['key_sha256'];assert meta['parameters']==p
        if i==0:
            floating,side,aux,diag=a.embed(x,key,claim,p,s['c'],s['scale'])
            np.testing.assert_array_equal(np.rint(floating/s['scale']).astype(np.int16),z)
            savedside=g.read(folder/'side.json');savedaux=dict(np.load(folder/'aux.npz'))
            det=a.Detector(p,s['c'],s['scale'],savedside,savedaux,x if p['method']=='TabularMark' else None)
            recorded=g.read(folder/'detection.json')
            for label,data,expected in [('marked',z.astype(float)*s['scale'],recorded[0]),('Original',x,recorded[1])]:
                replay=g.base.evaluate(det.decode(data,key,label=label),claim,p,threshold)
                for field in ('accepted','BER','score'):assert replay[field]==expected[field],(point,field,replay,expected)
            if s['branch']=='daily':
                out=g.OUT/'verification_replays'/s['dataset']/point;out.mkdir(parents=True,exist_ok=True)
                met=g.science_score(s,z,out)
                for field,value in met.items():assert r[field]==value,(point,field,r[field],value)
        count+=1
    return dict(dataset=s['dataset'],point=point,readbacks=count,embedding_replay=1,positive_and_Original_detection_replay=2,science_replay=1 if s['branch']=='daily' else 0)


def source_checks():
    cfg=g.read(g.CFG)
    assert g.sha(g.CFG)==g.sha(g.OUT/'protocol.json')
    for path,h in cfg['source_sha256'].items():assert g.sha(g.ROOT/path)==h,path
    sel=g.read(g.OUT/'selection.json')
    for path,h in sel['development_sha256'].items():assert g.sha(g.ROOT/path)==h,path
    return len(cfg['source_sha256'])


def verify(workers):
    n=source_checks();allrows=[]
    for dataset in ['daily_2020','weekly_2020','daily_2024','daily_2025','weekly_2022']:
        pp=sorted(p.name for p in (g.OUT/'runs'/dataset).iterdir() if p.is_dir())
        assert len({g.read(p/'r000/metrics.json')['method'] for p in (g.OUT/'runs'/dataset).iterdir() if p.is_dir()})==23
        with ProcessPoolExecutor(max_workers=workers,initializer=g.init_worker,initargs=(dataset,)) as pool:
            for f in as_completed([pool.submit(check_point,p) for p in pp]):allrows.append(f.result())
        g.dump(g.OUT/'verification_trials.json',allrows);print('verified',dataset,len(pp),flush=True)
    assert sum(r['readbacks'] for r in allrows)==483
    # Selection timing: no main-panel test metrics existed at freeze time.
    from datetime import datetime
    frozen=datetime.fromisoformat(g.read(g.OUT/'selection.json')['created_utc']).timestamp()
    for dataset in ['daily_2024','daily_2025','weekly_2022']:
        for p in (g.OUT/'runs'/dataset).glob('*/r*/metrics.json'):assert p.stat().st_mtime>frozen
    # Every new daily source is recorded; hash extracted arrays without re-reading1,265 large rawfiles.
    for p in (g.OUT/'data').glob('daily_*/manifest.json'):
        info=g.read(p)
        for name,h in info['arrays'].items():assert g.sha(p.parent/name)==h
    source_checks()
    g.dump(g.OUT/'verification_candidates.json',dict(status='VERIFIED',source_files=n,readbacks=483,embedding_replays=len(allrows),detection_replays=len(allrows)*2,science_replays=sum(r['science_replay'] for r in allrows),selection_frozen_before_tests=True,raw_extraction_hashes_verified=True))


def replay_reconstruction(dataset,device):
    import reconstruct_grouped_budget_v13 as r
    originals=(r.dump,r.write_csv,r.np.savez_compressed);counts=dict(arrays=0,metrics=0,audits=0);hardware=[]
    def arrays(path,**values):
        saved=np.load(path)
        assert set(saved.files)==set(values)
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
        counts['arrays']+=1
    def dump(path,value):
        old=g.read(path)
        if Path(path).name=='protocol.json':
            for field in ('dataset','source_sha256','fixed_models','native_scale','actual_times'):assert old[field]==value[field]
        elif Path(path).name=='audit.json':
            assert len(old)==len(value)
            for saved,replayed in zip(old,value):
                # GPU model strings are provenance; all coefficients and metrics
                # above must still match exactly, as must every scientific audit.
                assert {k:v for k,v in saved.items() if k!='device'}=={k:v for k,v in replayed.items() if k!='device'},(saved,replayed)
                if 'device' in saved:hardware.append(dict(recorded=saved['device'],replayed=replayed['device']))
            counts['audits']+=1
        else:assert old==value;counts['metrics']+=1
    def csv(path,rows):
        old=g.core.rows(path);assert len(old)==len(rows)
        for a,b in zip(old,rows):
            for key,value in b.items():assert a[key]==str(value)
    try:
        r.dump=dump;r.write_csv=csv;r.np.savez_compressed=arrays
        r.run(dataset,device)
    finally:r.dump,r.write_csv,r.np.savez_compressed=originals
    g.dump(g.OUT/f'verification_reconstruction_{dataset}.json',dict(status='VERIFIED',dataset=dataset,hardware=hardware,**counts))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['candidates','reconstruction']);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--dataset');ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
    g.os.environ['RP1_WM_DEVICE']=args.device
    if args.stage=='candidates':verify(args.workers)
    else:replay_reconstruction(args.dataset,args.device)
