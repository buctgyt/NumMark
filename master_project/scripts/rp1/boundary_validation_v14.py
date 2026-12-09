#!/usr/bin/env python3
"""Frozen-condition repetition and scientific-location controls for RP1 v14."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib,hmac,time
from pathlib import Path
import numpy as np
import grouped_budget_v13 as g

ROOT=g.ROOT;OUT=ROOT/'results/rp1_boundary_validation_v14';CFG=ROOT/'configs/rp1/boundary_validation_v14/protocol.json'
DAILY=['ak_0','nshgw_0','sdhsw_0','hgw_0'];WEEKLY=['dwt_0','qim_0','st_0','pkf_0']


def key(s,domain,i):
    return hmac.new(s['root'],f'RP1-v14/{s["dataset"]}/{domain}/{i}'.encode(),hashlib.sha256).digest()


def initialize():
    if CFG.exists():raise FileExistsError(CFG)
    ref=np.load(g.core.POD/'evaluation_reference.npz');sigma=np.load(g.core.V9/'weekly/sigma_C.npy')
    dates=ref['dates'].astype('datetime64[D]');coverage=[]
    for year in range(2014,2020):
        mask=(dates>=np.datetime64(f'{year}-01-01'))&(dates<np.datetime64(f'{year+1}-01-01'))
        coverage.append(dict(year=year,weeks=int(mask.sum()),missing=int(np.count_nonzero(~np.isfinite(sigma[mask])))))
    chosen=max(r['year'] for r in coverage if r['weeks']>=52 and r['missing']==0)
    files=[Path(__file__),g.CFG,g.OUT/'selection.json',g.OUT/'verification.json',g.OUT/'delivery_manifest.json',g.core.V9/'weekly/sigma_C.npy',g.core.POD/'evaluation_reference.npz']
    protocol=dict(id='rp1_boundary_validation_v14',created_utc=g.base.now(),main_panel_methods=23,
        basis='Retain every v13 method/result. Target repetitions and controls according to documented v13 evidence gaps; no test-set novelty claim.',
        daily=dict(datasets=['daily_2024','daily_2025'],points=DAILY,repeats=30,
            rationale='Independent keys/messages on each already-examined annual input;30 gives one-sided95% zero-failure bound about9.5%, only conditional on that input/configuration. Old3 not pooled.',
            budget='Frozen v13 parameters and thresholds; no retuning or repetitions added until success'),
        weekly=dict(dataset=f'weekly_{chosen}',points=WEEKLY,repeats=10,coverage=coverage,
            selection='Latest2014-2019 year with complete existing verified pointwise uncertainty; input completeness only, before v14 embeddings.',
            scope='New evaluation of v13 configurations on an historically used year;10 repeats descriptive, not certification. Do not replace unknown2022 judgments.'),
        negative_controls='Every artifact: Original with correct key;wrong one-bit claim for payload methods;paired Original/marked wrong-key or wrong-reference family. Thresholds frozen from v13.',
        location_controls=dict(source='v13 r0,r1,r2 for four daily points in both test years',
            variants=['restore_MHW_threshold_crossings','restore_DHW_changed_output_windows','shift_delta_plus91_days','shift_delta_minus91_days'],
            meaning='Mechanism interventions, not additional baselines or successful watermark products;retest detector and constraints;time shifts preserve exact signed native delta histogram per cell.'),
        source_sha256={str(p.relative_to(ROOT)):g.sha(p) for p in files},
        retention='Native sparse candidates,metrics,changes,detector records retained;full event catalogs retained for first repeat only;others reconstructible with recorded catalog hash.',
        actual_use_status='not_evaluated_no_sourced_operational_requirement')
    g.dump(CFG,protocol);g.dump(OUT/'protocol.json',protocol);print('Frozen',chosen,coverage,flush=True)


def state(dataset):
    g.init_worker(dataset);s=g.STATE
    if s['branch']=='weekly':
        ref=np.load(g.core.POD/'evaluation_reference.npz');lookup={int(v):i for i,v in enumerate(ref['target_indices'])}
        ix=[lookup[int(v)] for v in s['c']['time_ids']]
        np.testing.assert_array_equal(ref['dates'][ix].astype('datetime64[D]'),s['dates'])
        s['sigma']=np.load(g.core.V9/'weekly/sigma_C.npy',mmap_mode='r')[ix].T.copy()
        assert np.isfinite(s['sigma']).all()
    return s


def worker(dataset):
    global STATE
    STATE=state(dataset)


def constraints(s,z):
    ticks=z.astype(np.int64)-s['q'].astype(np.int64);changed=ticks!=0;delta=ticks*s['scale']
    invalid=int(np.count_nonzero((z<(-300 if s['branch']=='daily' else -500))|(z>4500)))
    if s['branch']=='daily':
        missing=int(np.count_nonzero(changed&(s['err']<0)));violate=int(np.count_nonzero(changed&(s['err']>=0)&(abs(ticks)>=s['err'])))
    else:
        missing=int(np.count_nonzero(changed&~np.isfinite(s['sigma'])));violate=int(np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma'])))
    return dict(input_RMS_C=float(np.sqrt(np.mean(delta*delta))),input_max_C=float(abs(delta).max()),modified_values=int(changed.sum()),modified_fraction=float(changed.mean()),
        changed_RMS_C=float(np.sqrt(np.mean(delta[changed]**2))) if changed.any() else 0.,invalid_range=invalid,missing_uncertainty_modified=missing,uncertainty_violations=violate,input_constraints_met=not(invalid or missing or violate))


def trial(job):
    point,i=job;s=STATE;p=next(p for p in s['cfg']['points'] if p['id']==point);a=g.adapter(p)
    folder=OUT/'runs'/s['dataset']/point/f'r{i:03d}'
    if (folder/'metrics.json').exists():return g.read(folder/'metrics.json')
    folder.mkdir(parents=True,exist_ok=True);started=time.monotonic();x=s['q'].astype(float)*s['scale'];k=key(s,'embedding',i);payload=key(s,'message',i)[:max(1,(p['information_bits']+7)//8)]
    floating,side,aux,diag=a.embed(x,k,payload,p,s['c'],s['scale']);assert np.isfinite(floating).all()
    ticks=np.rint(floating/s['scale']);assert ticks.min()>-32768 and ticks.max()<32767
    z=g.base.save_candidate(folder,s['q'],ticks.astype(np.int16));y=z.astype(float)*s['scale']
    g.dump(folder/'side.json',g.plain(side));np.savez_compressed(folder/'aux.npz',**aux)
    side=g.read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'));threshold=g.read(g.OUT/'calibration'/s['branch']/(point+'.json'))['threshold']
    detector=a.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
    decoded=detector.decode(y,k,label='marked');draws=[dict(stage='positive',**g.base.evaluate(decoded,payload,p,threshold)),dict(stage='Original',**g.base.evaluate(detector.decode(x,k,label='Original'),payload,p,threshold))]
    if p['information_bits']:draws.append(dict(stage='wrong_single_bit_claim',**g.base.evaluate(decoded,bytes([payload[0]^128])+payload[1:],p,threshold)))
    for label,data in [('Original',x),('marked',y)]:
        draws.append(dict(stage='wrong_reference' if p['method']=='ST-Mark' else 'wrong_key',dataset=label,**g.base.evaluate(detector.decode(data,key(s,'negative',i),label=label,wrong_reference=True),payload,p,threshold)))
    null=any(r['accepted'] for r in draws if r['stage'] in ('wrong_key','wrong_reference','wrong_single_bit_claim'))
    c=constraints(s,z);gate=bool(c['input_constraints_met'] and draws[0]['accepted'] and not draws[1]['accepted'] and not null)
    restored=a.restoration(y,k,p,s['c'],s['scale'],side,aux)
    row=dict(dataset=s['dataset'],branch=s['branch'],point=point,method=p['method'],repeat=i,status='computed',information_bits=p['information_bits'],coded_bits=240 if p['method']=='QIM' else p['information_bits'],
        detected=draws[0]['accepted'],BER=draws[0]['BER'],correct_Original_accept=draws[1]['accepted'],null_accepted=int(null),null_families=1,
        side_bytes=(folder/'side.json').stat().st_size+(folder/'aux.npz').stat().st_size,observed_gate=gate,restoration_exact=None if restored is None else bool(np.array_equal(restored,s['q'])),**c)
    event_hash=None
    if s['branch']=='daily':
        row.update(g.science_score(s,z,folder));event_hash=g.sha(folder/'events.json')
        if i>0:(folder/'events.json').unlink()
    g.dump(folder/'detection.json',draws)
    g.dump(folder/'metadata.json',dict(parameters=p,key_sha256=hashlib.sha256(k).hexdigest(),message_hex=payload.hex(),diagnostics=g.plain(diag),events_catalog_sha256=event_hash,
        packed_sha256=g.base.arrhash(z),files_sha256={p.name:g.sha(p) for p in folder.iterdir() if p.is_file()},runtime_s=time.monotonic()-started))
    g.dump(folder/'metrics.json',row);print(s['dataset'],point,i,row['detected'],row['observed_gate'],round(time.monotonic()-started,2),flush=True)
    return row


def run(dataset,workers):
    cfg=g.read(CFG);section=cfg['daily' if dataset.startswith('daily') else 'weekly']
    assert dataset in cfg['daily']['datasets'] or dataset==cfg['weekly']['dataset']
    jobs=[(p,i) for p in section['points'] for i in range(section['repeats'])];rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=worker,initargs=(dataset,)) as pool:
        for f in as_completed([pool.submit(trial,j) for j in jobs]):rows.append(f.result())
    g.write_csv(OUT/'runs'/dataset/'metrics.csv',rows)


def counterfactuals(s,z):
    q=s['q'];x=q.T*s['scale'];y=z.T*s['scale'];_,_,doy=g.science.calendar(s['dates']);th=s['cl']['threshold'][doy[s['ev']]]
    flip=((x>th)!=(y>th)).T
    restored=z.copy();restored[flip]=q[flip]
    yield 'restore_MHW_threshold_crossings',restored,dict(restored_points=int(flip.sum()),claim='all original point threshold states restored; membership must match')
    xx=s['full'];yy=xx.copy();yy[s['ev']]=y
    od=s['original_science'][3];nd=g.science.dhw_metrics(yy,s['mmm'])[1]
    changed=((od>=4)!=(nd>=4))|((od>=8)!=(nd>=8));changed&=s['ev'][:,None]&(abs(s['c']['lat'])<=30)[None,:]
    windows=np.zeros(xx.shape,bool)
    for t,c in zip(*np.where(changed)):windows[max(0,t-83):t+1,c]=True
    mask=windows[s['ev']].T;restored=z.copy();restored[mask]=q[mask]
    yield 'restore_DHW_changed_output_windows',restored,dict(restored_points=int(np.count_nonzero((z!=q)&mask)),targeted_output_points=int(changed.sum()),claim='restore all inputs within84day windows of formerly changed outputs;newly changed outputs separately retained')
    delta=z.astype(np.int64)-q.astype(np.int64)
    for shift in (91,-91):
        moved=np.roll(delta,shift,axis=1);np.testing.assert_array_equal(np.sort(delta,axis=1),np.sort(moved,axis=1))
        shifted=q.astype(np.int64)+moved;assert shifted.min()>-32768 and shifted.max()<32767
        yield 'shift_delta_plus91_days' if shift>0 else 'shift_delta_minus91_days',shifted.astype(np.int16),dict(shift_days=shift,exact_delta_histogram_per_cell=True,claim='same signed changes and RMS/max/density;different within-year positions')


def controls(dataset):
    s=state(dataset);rows=[]
    for point in DAILY:
        p=next(p for p in s['cfg']['points'] if p['id']==point);a=g.adapter(p)
        for i in range(3):
            source=g.OUT/'runs'/dataset/point/f'r{i:03d}';z=g.base.load_candidate(source,s['q']);meta=g.read(source/'metadata.json');side=g.read(source/'side.json');aux=dict(np.load(source/'aux.npz'))
            k=g.key_for(s,'embedding',i);claim=bytes.fromhex(meta['message_hex']);threshold=g.read(g.OUT/'calibration/daily'/f'{point}.json')['threshold']
            det=a.Detector(p,s['c'],s['scale'],side,aux,None)
            for name,value,info in counterfactuals(s,z):
                folder=OUT/'controls'/dataset/point/f'r{i:03d}'/name;folder.mkdir(parents=True,exist_ok=True)
                if (folder/'metrics.json').exists():rows.append(g.read(folder/'metrics.json'));continue
                actual=g.base.save_candidate(folder,s['q'],value);c=constraints(s,actual);science=g.science_score(s,actual,folder)
                if name=='restore_MHW_threshold_crossings':assert science['MHW_changes']==0
                event_hash=g.sha(folder/'events.json');(folder/'events.json').unlink()
                decoded=g.base.evaluate(det.decode(actual.astype(float)*s['scale'],k,label='marked'),claim,p,threshold)
                row=dict(dataset=dataset,point=point,method=p['method'],repeat=i,control=name,detected=decoded['accepted'],BER=decoded['BER'],baseline_member=False,**c,**science)
                g.dump(folder/'metadata.json',dict(source=str(source.relative_to(ROOT)),source_metrics_sha256=g.sha(source/'metrics.json'),intervention=info,events_catalog_sha256=event_hash,packed_sha256=g.base.arrhash(actual)))
                g.dump(folder/'metrics.json',row);rows.append(row)
            print('controls',dataset,point,i,flush=True)
    g.write_csv(OUT/'controls'/dataset/'metrics.csv',rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','run','controls']);ap.add_argument('--dataset');ap.add_argument('--workers',type=int,default=3);args=ap.parse_args()
    if args.stage=='initialize':initialize()
    elif args.stage=='run':run(args.dataset,args.workers)
    else:controls(args.dataset)
