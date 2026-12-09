"""D25: integer DEM, real spatial mapping, frozen calibration and terrain tasks.

Only new versioned outputs are written. Existing adapters and artifacts stay intact.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gzip,hashlib,json,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1.numerical_methods_v2 import clean
from watermark.benchmark import legacy_adapters_v4 as old,domain_methods_v5 as domain,literature_adapters_v8 as lit
from watermark.benchmark import image_payload_v2 as im2,image_payload_v4 as im4
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.classic_execution_v2 import CachedLi2005
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import summarize_validation,upper_binomial
OUT=ROOT/'results/rp1_dem_benchmark_v1';REPORT=ROOT/'reports/rp1_dem_benchmark_v1';DATA=ROOT/'data/derived/dem_v1/D25'
CFG=ROOT/'configs/rp1/dem_benchmark_v1/protocol.json';OLD=ROOT/'reports/rp1_use_depth_v1'
RAW=ROOT/'data/raw/dem_precheck_v1/N40W106.hgt.gz'
EXCLUDED={'Dataset-DWT':'Requires a genuine temporal sequence in the current adaptation; raster rows are spatial, not time.',
 'RCV':'Requires distinct reference/target physical fields and temporal samples; DEM has one elevation field.',
 'SensorStream':'Requires genuine temporal sensor segments; no time coordinate is present.',
 'Energy-frequency-NN':'Requires temporal windows and a time-series neural mapping; one static DEM cannot supply these.',
 'ECGMetadata':'Requires ECG waveform/metadata schema, absent from DEM.',
 'Medical-CP':'Requires genuine training class labels for classification-potential fitting; no terrain labels are invented.'}

def write(path,value):u.write(path,clean(value))
def seed(*parts):return hashlib.sha256(json.dumps(('dem-v1',*parts),separators=(',',':')).encode()).digest()
def scope():return u.read(ROOT/'reports/rp1_zero_scope_v1/method_scope.json')['methods']

def terrain(z,lat):
    """Interior finite differences on local WGS84 tangent spacings; no padding."""
    phi=np.deg2rad(lat);a=6378137.;e2=6.69437999014e-3;d=np.deg2rad(1/3600)
    M=a*(1-e2)/(1-e2*np.sin(phi)**2)**1.5;N=a/np.sqrt(1-e2*np.sin(phi)**2)
    dx=N*np.cos(phi)*d;dy=M*d
    east=(z[1:-1,2:]-z[1:-1,:-2])/(2*dx[1:-1,None]);north=(z[:-2,1:-1]-z[2:,1:-1])/(2*dy[1:-1,None]);magnitude=np.hypot(east,north)
    slope=np.rad2deg(np.arctan(magnitude));aspect=np.mod(np.rad2deg(np.arctan2(-east,-north)),360);aspect[magnitude==0]=np.nan
    return dict(slope=slope,aspect=aspect,east=east,north=north,dx=dx,dy=dy)

def angular_delta(a,b):return (b-a+180)%360-180
def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    return dict(n=len(x),mae=float(np.mean(abs(x))) if len(x) else None,rmse=float(np.sqrt(np.mean(x*x))) if len(x) else None,
        p95=float(np.quantile(abs(x),.95)) if len(x) else None,max=float(abs(x).max()) if len(x) else None)

def task(original,candidate,lat):
    a=terrain(original,lat);b=terrain(candidate,lat);changed=original!=candidate
    dependent=changed[1:-1,2:]|changed[1:-1,:-2]|changed[:-2,1:-1]|changed[2:,1:-1]
    both=np.isfinite(a['aspect'])&np.isfinite(b['aspect']);delta=angular_delta(a['aspect'],b['aspect'])
    result={}
    for label,mask in [('all_interior',np.ones(a['slope'].shape,bool)),('changed_input_stencil',dependent)]:
        keep=both&mask;stable=keep&(a['slope']>=1);near=keep&(a['slope']<1)
        result[label]=dict(positions=int(mask.sum()),slope_degrees=stats((b['slope']-a['slope'])[mask]),aspect_degrees=stats(delta[keep]),
            aspect_original_slope_ge1_degrees=stats(delta[stable]),aspect_original_slope_lt1_degrees=stats(delta[near]),
            original_flat=int((~np.isfinite(a['aspect'])&mask).sum()),candidate_flat=int((~np.isfinite(b['aspect'])&mask).sum()),
            aspect_became_undefined=int((np.isfinite(a['aspect'])&~np.isfinite(b['aspect'])&mask).sum()),
            aspect_became_defined=int((~np.isfinite(a['aspect'])&np.isfinite(b['aspect'])&mask).sum()),
            slope_exact_changed=int(((a['slope']!=b['slope'])&mask).sum()),aspect_exact_changed=int(((delta!=0)&keep).sum()))
    result.update(elevation_m=stats(candidate-original),modified_cells=int(changed.sum()),modified_fraction=float(changed.mean()),
        positive_modified_cells=int((candidate>original).sum()),negative_modified_cells=int((candidate<original).sum()),
        output_scope='62x62 shared interior, center not in central-difference stencil; dependency mask uses four neighbors',
        slope_1degree_role='diagnostic stratification only; not a usability tolerance')
    return result,dict(candidate_slope=b['slope'],candidate_aspect=b['aspect'],dependent_mask=dependent)

class SpatialDEM(domain.Spatial):
    """Only mapping changes; reuse frozen native spatial embedding/extraction."""
    def __init__(self,name,x,coords):
        self.name=name;self.shape=x.shape;self.information_bits=16 if name=='DEM-DCT' else 64
        self.capability=dict(function='message',original_access=name=='DEM-DCT',secret_key=name!='ST-Mark',
            identity=name+'-DEM-native-spatial-mapping-v1',adaptation='single numeric elevation snapshot; physical2D grid, no fabricated time',
            null_identity='alternative-public-reference' if name=='ST-Mark' else 'wrong-secret-key')
        self.p=dict(information_bits=self.information_bits,field_index=0,delta_ticks=20,common_projection='integer1m and max1m after native proposal',
            terrain_HVS_replaced=name=='DEM-DCT',temporal_stability_evaluated=False,spatial_size=[64,64])
        size=8 if name=='DEM-DCT' else 2;grid=np.arange(len(x)).reshape(64,64)
        self.maps=np.array([grid[i:i+size,j:j+size] for i in range(0,64,size) for j in range(0,64,size)])
        if name=='ST-Mark':
            flat=self.maps.reshape(-1,4);chosen=np.argmax(x.ravel()[flat],axis=1);self.carriers=flat[np.arange(len(flat)),chosen];self.coords=coords[self.carriers]

class SpatialSDHSW:
    """Give the unchanged square predictor the actual2D spatial layout."""
    name='SDHSW';information_bits=64
    def __init__(self,c,phase):
        self.inner=old.make_method('SDHSW',c['grid'],c['ids'].reshape(64,64)[:,0],
            ['elevation_at_lon_'+str(v) for v in c['lon']],'D25/dem-v1/'+phase,
            np.repeat(c['fit'],64,axis=1),{},budget_ticks=1)
        self.p=dict(self.inner.p,spatial_mapping='native64x64 DEM; columns are spatial positions of one field, not64 physical variables')
        self.capability=dict(self.inner.capability,identity='SDHSW-native64x64-spatial-layout-D25',
            adaptation='unchanged square prediction and reversible histogram code, real grid mapping; no invented temporal axis')
    def embed(self,x,key,payload):
        y,s,d=self.inner.embed(x.reshape(64,64),key,payload);return y.reshape(-1,1),s,d
    def detect(self,x,key,side,original=None):return self.inner.detect(x.reshape(64,64),key,side,original=None)

@lru_cache(None)
def context(phase):
    a=u.npload(DATA/'prepared.npz');grid=a[phase];x=grid.reshape(-1,1).astype(float);lat=a[phase+'_lat'];lon=a[phase+'_lon'];rr,cc=np.meshgrid(lat,lon,indexing='ij')
    ids=np.array([f'N40W106/{r}/{c}' for r in a[phase+'_rows'] for c in a[phase+'_cols']]);tr=a['training'].reshape(-1,1)
    return dict(x=x,grid=grid,lat=lat,lon=lon,coords=np.c_[cc.ravel(),rr.ravel()],ids=ids,fit=np.stack([tr.min(0),tr.max(0)]),std=tr.std(0),center=(tr.min(0)+tr.max(0))/2,
        other=a[phase+'_negative'].reshape(-1,1) if phase in ('calibration','validation') else None)

def instance(name,c,phase):
    x=c['x'];ids=c['ids'];ctx='D25/dem-v1/'+phase
    if name in EXCLUDED:raise ValueError(EXCLUDED[name])
    if name=='SDHSW':return SpatialSDHSW(c,phase)
    if name in old.NAMES:return old.make_method(name,x,ids,['elevation_m'],ctx,c['fit'],{},budget_ticks=1)
    if name=='HGW':return domain.HGW(x,ctx)
    if name in ('DEM-DCT','ST-Mark'):return SpatialDEM(name,x,c['coords'])
    if name=='MomentCorr':return lit.MomentCorrelation(c['center'],c['std'])
    if name=='SelfID':return lit.SelfIdentifying()
    if name=='Li2005-adapted':return CachedLi2005(ids)
    if name in im2.NAMES:return im2.ImageMessage(name,ids,fixed_column=0)
    if name=='Gort2017-adapted':return CachedGort(ids,fixed_column=0,budget=np.array([1]),lower=np.array([-32767]),upper=np.array([32767]))
    if name in im4.NAMES:return im4.NumericalImageAdaptation(name,ids,budget=np.array([1]),lower=np.array([-32767]),upper=np.array([32767]),tick_scales=c['std'])
    raise ValueError('Unregistered method '+name)

def decode(m,x,y,side,key,payload):
    if m.name in ('SelfID','MomentCorr'):
        d=m.detect(y,key,payload,side);d['claim_valid']=bool(np.isfinite(d['score']));return d
    return detect_case(m,x,y,side,key,payload)

def prepare():
    assert not CFG.exists(),'Protocol already frozen'
    DATA.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    pre=u.read(ROOT/'reports/rp1_use_depth_v1/dem_precheck.json');assert u.sha(RAW)==pre['source_sha256']
    data=np.frombuffer(gzip.decompress(RAW.read_bytes()),dtype='>i2').reshape(3601,3601)
    regions={'training':(384,384,256),'development':(1024,384,64),'calibration':(1792,384,64),'validation':(2560,384,64),
        'calibration_negative':(1792,2048,64),'validation_negative':(2560,2048,64)}
    arrays={};quality=[]
    for phase,(r,c,n) in regions.items():
        z=data[r:r+n,c:c+n].astype(float);assert (z!=-32768).all() and z.shape==(n,n)
        arrays[phase]=z;arrays[phase+'_rows']=np.arange(r,r+n);arrays[phase+'_cols']=np.arange(c,c+n)
        arrays[phase+'_lat']=41-arrays[phase+'_rows']/3600;arrays[phase+'_lon']=-106+arrays[phase+'_cols']/3600
        quality.append(dict(phase=phase,offset=[r,c],shape=[n,n],min_m=float(z.min()),max_m=float(z.max()),std_m=float(z.std()),missing=0))
    for k,a in regions.items():
        for l,b in regions.items():
            if k!=l:assert a[0]+a[2]<=b[0] or b[0]+b[2]<=a[0] or a[1]+a[2]<=b[1] or b[1]+b[2]<=a[1]
    np.savez_compressed(DATA/'prepared.npz',**arrays)
    write(DATA/'metadata.json',dict(dataset_id='D25',name='DEM Terrain Tiles N40W106',source=pre,regions=regions,quality=quality,
        representation='original integer metres; quantum1m; no decimal refinement',protected=['coordinates','row_ID','split','missing_value_mask'],
        task='deterministic local slope and downslope aspect; not imagery classification or terrain rendering',
        field_bounds_m=[-32767,32767],budget_m=1,budget_role='smallest nonzero integer change scenario, not scientific tolerance',
        license='preserve provider attribution and contributing-source documentation',cross_region_limit='one multi-source tile, not cross-geographic generalization'))
    statuses=[]
    for row in scope():
        name=row['method']
        if row['group']=='zero_watermark':statuses.append(dict(**row,status='not_scheduled_zero_watermark',reason='This batch covers compatible direct embedding; registration/verification not run for new D25.'));continue
        if name in EXCLUDED:statuses.append(dict(**row,status='incompatible',reason=EXCLUDED[name]));continue
        m=instance(name,context('development'),'development')
        statuses.append(dict(**row,status='ready',reason='',information_bits=m.information_bits,parameters=getattr(m,'p',{}),capability=getattr(m,'capability',{})))
    assert sum(r['status']=='ready' for r in statuses)==28
    u.csvwrite(REPORT/'compatibility.csv',clean(statuses))
    for phase in ('development','calibration','validation'):
        c=context(phase);t=terrain(c['grid'],c['lat']);folder=OUT/'baselines'/phase;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'terrain.npz',**t)
        write(folder/'record.json',dict(phase=phase,shape=[64,64],interior_positions=62*62,flat_positions=int(np.isnan(t['aspect']).sum()),
            slope_degrees_quantiles=np.quantile(t['slope'],[0,.5,.95,1]),representation_error_m=0,terrain_sha256=u.sha(folder/'terrain.npz')))
    files=[RAW,DATA/'prepared.npz',DATA/'metadata.json',Path(__file__),ROOT/'tests/test_dem_benchmark_v1.py',OLD/'use_impact_main_table.csv',OLD/'applicability_main_table.csv',ROOT/'reports/rp1_zero_scope_v1/method_scope.json']
    files+=list((ROOT/'src/watermark').rglob('*.py'))+list((ROOT/'SciWaterBench/owb').glob('*.py'))
    files += list((ROOT/'data/raw/dem_precheck_v1').glob('*.md'))
    write(CFG,dict(version='dem-benchmark-v1',dataset='D25',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        sources={u.rel(p):u.sha(p) for p in files},methods=statuses,regions=regions,common_budget_m=1,native_quantum_m=1,
        projection='round proposal to integer, clip to original±1m and signed HGT valid range; count projection changes',
        input='same64x64 complete grid,4096 elevations for every compatible method, protected physical coordinate IDs',
        repeats=dict(calibration=3,validation=3),negative_families=dict(calibration=39,validation=59),
        thresholds='per method, nextafter maximum calibration clean/other-content/credential-family score; never validation tuning',
        credentials='same phase/repeat base key across methods; prefix-truncated payload per capability; Li buyer fingerprint from key',
        nulls='wrong-key clean/marked plus wrong claimed message for payload methods; SelfID alternative public message; ST alternative public reference',
        task='central differences; common62x62 interior; circular aspect delta[-180,180); flat points undefined; original slope<1deg diagnostic group',
        terrain_source='provider numerical HGT, WGS84/EGM96 declaration; not original-paper China5m data',
        scenarios='changes and optional exact-output preservation only, no application tolerance supplied',
        robustness='none; Hydraulic-only prior robustness preserved',zero='six pending registration entries, not claimed incompatible or evaluated',
        limitations=['one64x64 validation region','three credentials on same input, not independent geography','DEM-DCT16bits/nonblind versus64bits and presence methods separated','single-frame ST spatial adaptation does not test temporal stability'],
        primary_protocol='bounded integer final artifacts; native proposal failure retained rather than tuned to force pass'))
    print('PREPARED D25:28 ready,6 incompatible,6 zero pending',flush=True)

def lock():
    cfg=u.read(CFG)
    amendments=u.read(CFG.parent/'execution_amendments.json') if (CFG.parent/'execution_amendments.json').exists() else []
    for p,h in cfg['sources'].items():
        actual=u.sha(ROOT/p);assert actual==h or any(a['path']==p and a['original_sha256']==h and a['amended_sha256']==actual for a in amendments),p
    return cfg

def run_one(name,phase,r):
    cfg=u.read(CFG);folder=OUT/'execution'/name/phase/f'r{r}';folder.mkdir(parents=True,exist_ok=True);path=folder/'record.json'
    if path.exists():
        oldrec=u.read(path);assert oldrec['protocol_sha256']==u.sha(CFG)
        for p,h in oldrec['artifacts'].items():assert u.sha(folder/p)==h
        return oldrec
    start=time.monotonic();c=context(phase);x=c['x'];m=instance(name,c,phase);key=seed(phase,r,'key');payload=seed(phase,r,'payload')[:m.information_bits//8]
    if name=='Li2005-adapted':
        from watermark.benchmark.li2005_numeric_v1 import buyer_code
        payload=buyer_code(key,f'D25/{phase}/recipient{r}')
    if not (folder/'candidate.npz').exists():
        t=time.monotonic();proposal,side,diag=m.embed(x,key,payload);embed_seconds=time.monotonic()-t
        if not np.isfinite(proposal).all():raise ValueError('Nonfinite native proposal')
        rounded=np.rint(proposal);y=np.clip(np.clip(rounded,x-1,x+1),-32767,32767)
        np.savez_compressed(folder/'candidate.npz',values=y.reshape(64,64),row_ids=c['ids'])
        write(folder/'side.json',side);write(folder/'embedding.json',dict(protocol_sha256=u.sha(CFG),embed_seconds=embed_seconds,diagnostics=diag,
            proposal_max_abs_change_m=float(abs(proposal-x).max()),proposal_budget_exceed_cells=int((abs(proposal-x)>1+1e-10).sum()),
            projection_changed_cells=int((y!=proposal).sum()),integer_rounding_changed_cells=int((rounded!=proposal).sum()),
            key_hex=key.hex(),payload_hex=payload.hex()))
    emb=u.read(folder/'embedding.json');assert emb['protocol_sha256']==u.sha(CFG)
    y=u.npload(folder/'candidate.npz')['values'].reshape(-1,1);side=u.read(folder/'side.json');t=time.monotonic()
    pos=decode(m,x,y,side,key,payload);positive_seconds=time.monotonic()-t;t=time.monotonic()
    control=decode(m,x,x,side,key,payload);other=decode(m,x,c['other'],side,key,payload);trials=[]
    for i in range(cfg['negative_families'][phase]):
        bad=seed(name,phase,r,'wrong-key',i);wrong=seed(name,phase,r,'wrong-message',i)[:len(payload)]
        a=decode(m,x,x,side,bad,wrong if name=='SelfID' else payload);b=decode(m,x,y,side,bad,wrong if name=='SelfID' else payload)
        wrongd=decode(m,x,y,side,key,wrong) if len(payload) else None
        if wrongd is not None and wrongd['score']>b['score']:b=dict(b,score=wrongd['score'],claim_valid=wrongd['claim_valid'])
        for label,d in [('unmarked',a),('marked',b)]:trials.append(dict(family=i,input=label,key_sha256=hashlib.sha256(bad).hexdigest(),score=d['score'],claim_valid=d['claim_valid']))
    null_seconds=time.monotonic()-t;t=time.monotonic();metrics,arrays=task(c['grid'],y.reshape(64,64),c['lat']);task_seconds=time.monotonic()-t
    np.savez_compressed(folder/'terrain.npz',**arrays)
    capability=getattr(m,'capability',{})
    if name=='SelfID':capability=dict(function='message',original_access=False,secret_key=False,identity='SelfID-known3lowbits-public-message-adaptation')
    if name=='MomentCorr':capability=dict(function='presence',original_access=False,secret_key=True,identity='MomentCorr-training-range-centered-numeric-adaptation')
    rec=dict(dataset='D25',method=name,phase=phase,repeat=r,status='evaluated_including_failures',protocol_sha256=u.sha(CFG),
        positive=pos,unmarked_control=control,other_content=other,null_trials=trials,task=metrics,
        information_bits=m.information_bits,parameters=getattr(m,'p',{}),capability=capability,
        side_bytes=(folder/'side.json').stat().st_size,original_required=capability.get('original_access',False),
        original_reference_bytes=x.nbytes if capability.get('original_access',False) else 0,
        field_pass=bool(np.isfinite(y).all() and np.array_equal(y,np.rint(y)) and (y>=-32767).all() and (y<=32767).all()),budget_pass=bool((abs(y-x)<=1).all()),
        key_hex=key.hex(),payload_hex=payload.hex(),embed_seconds=emb['embed_seconds'],positive_detection_seconds=positive_seconds,null_detection_seconds=null_seconds,task_seconds=task_seconds,
        proposal_max_abs_change_m=emb['proposal_max_abs_change_m'],projection_changed_cells=emb['projection_changed_cells'],
        proposal_budget_exceed_cells=emb['proposal_budget_exceed_cells'],integer_rounding_changed_cells=emb['integer_rounding_changed_cells'],
        new_embedding=True,input_cells=4096,actual_modified_cells=metrics['modified_cells'],normalized_rmse=metrics['elevation_m']['rmse']/float(c['std'][0]))
    if phase=='validation':
        paths=[OUT/'execution'/name/'calibration'/f'r{i}'/'record.json' for i in range(3)];cal=[u.read(p) for p in paths]
        scores=[a['unmarked_control']['score'] for a in cal]+[a['other_content']['score'] for a in cal]+[d['score'] for a in cal for d in a['null_trials']]
        threshold=float(np.nextafter(max(scores),np.inf));det=summarize_validation(pos,control,trials,threshold)
        other_accept=bool(other['claim_valid'] and other['score']>=threshold);det['other_content_accepted']=other_accept;det['detection_checks_pass'] &= not other_accept
        if name in ('ST-Mark','SelfID'):det['scope']='public reference/message discrimination under saved auxiliary; not secret-key ownership evidence'
        rec.update(detection_validation=det,calibration_records={u.rel(p):u.sha(p) for p in paths})
    rec['seconds']=time.monotonic()-start;rec['artifacts']={p.name:u.sha(p) for p in folder.iterdir() if p.name not in ('record.json','error.json')};write(path,rec)
    print('DONE',name,phase,r,'score',round(float(pos['score']),5),'seconds',round(rec['seconds'],2),flush=True);return rec

def run_method(name):
    try:
        for phase in ('calibration','validation'):
            for r in range(3):run_one(name,phase,r)
        return dict(method=name,status='complete')
    except Exception as e:
        err=dict(method=name,status='execution_error',error_type=type(e).__name__,reason=str(e),traceback=traceback.format_exc());write(OUT/'errors'/f'{name}.json',err);return err

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--methods',nargs='+');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        cfg=lock();names=args.methods or [r['method'] for r in cfg['methods'] if r['status']=='ready']
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run_method,n) for n in names]
            for job in as_completed(jobs):print(json.dumps(job.result(),ensure_ascii=False),flush=True)
