"""Generate, detect and evaluate three explicitly authorized adapted baselines."""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse,hashlib,hmac,json
from pathlib import Path
from datetime import date
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import daily_remaining_v2 as d
import weekly_b2_completion_v3 as w
import three_adapted_methods_v4 as impl
ROOT=d.ROOT;BASE=ROOT/'results/rp1_three_adapted_v4'
def configure(cadence):
    global CADENCE,OUT,REG
    CADENCE=cadence;OUT=BASE/cadence;REG=ROOT/f'configs/rp1/rp1_three_adapted_{cadence}_v4.json';OUT.mkdir(exist_ok=True)
    if cadence=='daily':d.OUT=OUT;d.REG=REG;d.points=impl.points

def key_for(stage,i=0):
    root=d.old.read_hex_root(ROOT/'keys/watermark_v1.key')
    return d.old.manifest_key(root,'embed_001') if stage=='positive' else hmac.new(root,f'RP1-three-adapted-v4/{CADENCE}/{stage}/{i:03d}'.encode(),hashlib.sha256).digest()
def hostkey(key,host):return impl.keyed(key,f'RP1-three-adapted-v4/{CADENCE}/{host}')

def hosts():
    if CADENCE=='daily':
        cfg,ex,dates,packed,x,c=d.load();years=dates.astype('datetime64[Y]').astype(int)+1970
        return {yr:dict(x=np.ascontiguousarray(x[years==yr].T),scale=ex['scale_factor'],dates=dates[years==yr],coordinates=c) for yr in range(2013,2022)}
    return {a:dict(w.p.old.load_data(a,a+52),scale=.01) for a in range(w.p.START,w.p.STOP,52)}

def context(host,data):
    ids=data['coordinates']['indices'] if CADENCE=='daily' else data['idx'];times=data['dates'].astype(int) if CADENCE=='daily' else data['times']
    return f'{CADENCE}/{host}/{data["x"].shape}/'+hashlib.sha256(np.asarray(ids).tobytes()+np.asarray(times).tobytes()).hexdigest()

def save(path,x,host,data):
    if CADENCE=='daily':d.old.write_nc(path,x.T,data['dates'],data['coordinates'])
    else:w.b.START,w.b.STOP=host,host+52;w.b.write_nc(path,x,data)

def saved(path,host,data):
    if CADENCE=='daily':
        with d.old.netCDF4.Dataset(path) as nc:return np.asarray(nc['sst'][:]).T
    w.b.START,w.b.STOP=host,host+52;return w.b.read_nc(path,data)

def generate():
    assert d.read(BASE/'functional_verification.json')['status']=='PASS';assert d.read(BASE/'functional_verification.json')['source_sha256']==d.sha(impl.__file__)
    if not REG.exists():
        d.dump(REG,dict(points=impl.points(),cadence=CADENCE,method_status='STRUCTURALLY_ADAPTED_BASELINES_NOT_EXACT_REPRODUCTIONS',
           user_authorization='2026-10-12: adaptations explicitly accepted as baselines, complete common scientific evaluation',
           source_hashes={str(Path(f).relative_to(ROOT)):d.sha(f) for f in [__file__,impl.__file__,ROOT/'scripts/rp1/adapted_hash_v4.c',BASE/'adapted_hash_v4.so']},
           description='Definitions in docs/RP1_Three_Baseline_Adaptations_v4.0.md. Same existing Original periods/regions/reference thresholds, all saved candidates including detection failures.',
           detection='Correct-key Original +20 calibration and60 independent validation key families, exact registered message plus calibrated score; one embedding key; all annual/52week hosts.',
           GA='Fixed16bit salt search:12 chromosomes,8 generations,8192 deterministic evenly spaced host records for objective only. Embed/detect all eligible host records.',
           scientific_scope='Five weekly event/state tasks and daily MHW/DHW only; continuous expansion and RP2 remain paused.'))
    else:
        for name,h in d.read(REG)['source_hashes'].items():assert d.sha(ROOT/name)==h,name
    ds=hosts();key=key_for('positive');manifest=[]
    for host,data in ds.items():
        x=data['x'];k=hostkey(key,host);ctx=context(host,data)
        for p in impl.points():
            pid=p['id'];folder=OUT/'candidates'/pid;folder.mkdir(parents=True,exist_ok=True);record=folder/f'{host}.json';path=folder/f'{host}.nc';ap=folder/f'{host}_aux.npz'
            if record.exists():
                r=d.read(record);assert d.sha(path)==r['sha256'] and d.sha(ap)==r['aux_sha256'];manifest.append(r);continue
            y,side,aux,diag=impl.embed(x,k,p,data['scale'],ctx);assert np.isfinite(y).all()
            if p['method']!='SCPW-OISST-adapted':np.testing.assert_array_equal(impl.restore(y,k,side,aux),x)
            save(path,y,host,data);z=saved(path,host,data);np.testing.assert_array_equal(z,y)
            np.savez_compressed(ap,**aux)
            with np.load(ap,allow_pickle=False) as npz:loaded=dict(npz)
            dec=impl.detect(z,k,side,loaded);exact=bool(np.array_equal(dec['bits'],impl.PAYLOAD[:p['payload_bits']]))
            if p['method']!='SCPW-OISST-adapted':np.testing.assert_array_equal(impl.restore(z,k,side,loaded),x);diag['saved_data_restoration_exact']=True
            delta=y-x;r=dict(point=pid,method=p['method'],year=host,host=host,path=str(path.relative_to(ROOT)),sha256=d.sha(path),aux_path=str(ap.relative_to(ROOT)),aux_sha256=d.sha(ap),aux_bytes=ap.stat().st_size,
                 side=side,diagnostics=diag,roundtrip_exact=True,rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),changed=int(np.count_nonzero(delta)),values=int(delta.size),positive_exact=exact,positive=dec)
            d.dump(record,r);manifest.append(r);print('saved',CADENCE,host,pid,'exact',exact,'RMS',r['rms_C'],flush=True)
    d.dump(OUT/'candidates.json',manifest);d.dump(OUT/'generation.json',dict(status='COMPLETE',files=len(manifest),points=len(impl.points()),config_sha256=d.sha(REG),script_sha256=d.sha(__file__)))

def initialize():
    global DS,CACHE,META
    DS=hosts();CACHE={};META={}
    for r in d.read(OUT/'candidates.json'):
        host=r['host'];assert d.sha(ROOT/r['path'])==r['sha256'] and d.sha(ROOT/r['aux_path'])==r['aux_sha256'];CACHE[r['point'],host]=saved(ROOT/r['path'],host,DS[host]);META[r['point'],host]=dict(r,aux=dict(np.load(ROOT/r['aux_path'],allow_pickle=False)))

def family(arg):
    stage,i=arg;key=key_for(stage,i);rows=[]
    for host,data in DS.items():
        k=hostkey(key,host)
        for p in impl.points():
            pid=p['id'];r=META[pid,host];truth=impl.PAYLOAD[:p['payload_bits']]
            for label,a in [('Original',data['x']),('marked',CACHE[pid,host])]:
                dec=impl.detect(a,k,r['side'],r['aux']);bits=np.array(dec['bits']);rows.append(dict(stage=stage,key_index=i,point=pid,host=host,label=label,score=float(np.mean(bits==truth)),BER=float(np.mean(bits!=truth)),exact=bool(np.array_equal(bits,truth)),minimum_votes=dec['minimum_votes'],erasures=dec['erasures']))
    return rows

def detect():
    initialize();folder=OUT/'detection';folder.mkdir(exist_ok=True)
    if not(folder/'positive.json').exists():d.dump(folder/'positive.json',family(('positive',0)))
    thresholds={}
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not(folder/f'{stage}_{i:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=16) as pool:
            for i,r in zip(todo,pool.map(family,[(stage,i) for i in todo])):d.dump(folder/f'{stage}_{i:02d}.json',r);print(CADENCE,stage,i+1,flush=True)
        if stage=='calibration':
            positives=d.read(folder/'positive.json');neg=[r for i in range(count) for r in d.read(folder/f'{stage}_{i:02d}.json')]+[r for r in positives if r['label']=='Original']
            thresholds={p['id']:float(np.nextafter(max(r['score'] for r in neg if r['point']==p['id']),np.inf)) for p in impl.points()};d.dump(folder/'thresholds.json',thresholds)
    positive=d.read(folder/'positive.json');nulls=[r for stage,n in [('calibration',20),('validation',60)] for i in range(n) for r in d.read(folder/f'{stage}_{i:02d}.json')]
    for r in positive+nulls:r['accepted']=bool(r['exact'] and r['score']>=thresholds[r['point']])
    summaries=[]
    for p in impl.points():
        pid=p['id'];pp=[r for r in positive if r['point']==pid and r['label']=='marked'];nn=[r for r in nulls if r['point']==pid and r['stage']=='validation']
        summaries.append(dict(id=pid,method=p['method'],positive_blocks=sum(r['accepted'] for r in pp),total_blocks=len(pp),max_positive_BER=max(r['BER'] for r in pp),Original_false_accepts=sum(r['accepted'] for r in positive if r['point']==pid and r['label']=='Original'),validation_false_families=sum(any(r['accepted'] for r in nn if r['key_index']==i) for i in range(60)),threshold=thresholds[pid]))
    d.dump(folder/'summary.json',dict(status='COMPLETE',points=summaries,positive=positive,nulls=nulls,validation_families=60,script_sha256=d.sha(__file__)));print('DETECTION COMPLETE',CADENCE,summaries,flush=True)

def science():
    if CADENCE=='daily':
        import science_daily_remaining_v2 as s
        s.OUT=OUT;s.REG=REG
        refs={n:d.sha(s.REF/n) for n in ['mhw_climatology.npz','original_mhw_arrays.npz','original_events.json','dhw_climatology.npz','original_dhw_arrays.npz']}
        if not(OUT/'mhw_comparison.json').exists():s.mhw_compare()
        if not(OUT/'dhw_comparison.json').exists():s.dhw_compare()
        assert all(d.sha(s.REF/n)==h for n,h in refs.items());d.dump(OUT/'science.json',dict(status='COMPLETE',points=len(impl.points()),reference_hashes=refs,candidates_sha256=d.sha(OUT/'candidates.json'),script_sha256=d.sha(__file__),scope_correction='Inherited189files text in DHW output refers to old runner; current manifest has81files.'))
    else:
        initialize();ref=w.p.read(w.p.OUT/'Original_reference.json');weeks=np.array(ref['iso_weeks']);dates=[date.fromisoformat(v) for v in ref['dates']];positives=d.read(OUT/'detection/summary.json')['positive'];pp=[]
        for pt in impl.points():
            pid=pt['id'];q=dict(point_id=pid,method=pt['method'],parameters=pt,science_dir=str((OUT/'science'/pid).relative_to(ROOT)),sources=[],detection_by_host=[]);series={r['id']:np.array(ref['regions'][r['id']]['series']) for r in w.p.REGIONS}
            for host,data in DS.items():
                rr=META[pid,host];q['sources'].append(dict(file=rr['path'],sha256=rr['sha256'],host=[host,host+52]));q['detection_by_host'].append(next(r['accepted'] for r in positives if r['point']==pid and r['host']==host and r['label']=='marked'))
                for region in w.p.REGIONS:
                    sel,weights=w.p.weights(data,region);series[region['id']][host:host+52]+=weights@(CACHE[pid,host][sel]-data['x'][sel])
            w.p.sup.START,w.p.sup.STOP=w.p.START,w.p.STOP
            for region in w.p.REGIONS:
                rr=ref['regions'][region['id']];a=np.array(rr['anomaly']);ca=w.p.sup.anomalies(series[region['id']],weeks,{int(k):v for k,v in rr['climatology'].items()});ev=w.p.old.ev.episode_details(w.p.sup.episode_metrics(a,ca,dates,weeks),dates[w.p.START:w.p.STOP]);regional=dict(original_anomaly=a[w.p.START:w.p.STOP],candidate_anomaly=ca[w.p.START:w.p.STOP],original_regional_series=np.array(rr['series'])[w.p.START:w.p.STOP],candidate_regional_series=series[region['id']][w.p.START:w.p.STOP]);d.dump(ROOT/q['science_dir']/(region['id']+'.json'),dict(point_id=pid,method=q['method'],region=region['id'],regional=regional,event=ev))
            pp.append(q)
        d.dump(OUT/'points.json',pp);w.coverage.OUT=OUT/'events';w.coverage.OUT.mkdir(exist_ok=True);w.coverage.REG=ROOT/'configs/rp1/rp1_three_adapted_weekly_events_v4.json';w.coverage.catalog=lambda:pp;w.coverage.run()

def verify():
    if CADENCE=='daily':
        import verify_daily_science_remaining_v2 as v
        v.OUT=OUT;v.s.OUT=OUT;v.s.REG=REG;v.run()
    else:
        import verify_event_state_coverage_v2 as v
        v.OUT=OUT/'events';v.c.OUT=v.OUT;v.c.REG=ROOT/'configs/rp1/rp1_three_adapted_weekly_events_v4.json';v.run()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cadence',choices=['weekly','daily']);ap.add_argument('stage',choices=['generate','detect','science','verify']);args=ap.parse_args();configure(args.cadence);globals()[args.stage]()
