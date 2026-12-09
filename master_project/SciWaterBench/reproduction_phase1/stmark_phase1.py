"""Pinned ST-Mark code variant; authorized Phase 1 only, no downstream/attacks.
Only source edit: coordinate resolution literal. NetCDF I/O uses NaN land and
public-length sentinel for legacy truth-report wrapper, never truth for extraction.
"""
from pathlib import Path
import sys,types,hashlib,json,io,contextlib,time,csv,platform
import numpy as np
from netCDF4 import Dataset
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from owb.data import OISSTDatasetAdapter
from owb.common import dump,sha
OUT=PROJECT/'results/baseline_phase1';SRC=OUT/'source'
COMMIT='18c628fe8771a3ade7e4381a25a607b3136679d8'

def module(name,res=1.0):
    p=SRC/(name+'.py');s=p.read_text()
    assert s.count('lon_res = lat_res = 0.083')==1
    m=types.ModuleType(name);m.__file__=str(p)
    exec(compile(s.replace('lon_res = lat_res = 0.083',f'lon_res = lat_res = {res!r}'),str(p),'exec'),m.__dict__)
    return m

def save(path,x,lat,lon):
    with Dataset(path,'w') as d:
        for n,k in zip(('time','latitude','longitude'),x.shape):d.createDimension(n,k)
        d.createVariable('latitude','f8',('latitude',))[:]=lat
        d.createVariable('longitude','f8',('longitude',))[:]=lon
        v=d.createVariable('sst','f4' if x.dtype==np.float32 else 'f8',('time','latitude','longitude'),fill_value=np.nan)
        v.units='degC';v[:]=x

def extract(ext,path,pa,pb,delta,length,label):
    # Unmodified legacy extraction uses file content only in post-decoding print.
    # A public all-zero sentinel provides length; real mark is evaluator-only.
    sentinel=OUT/'public_length_sentinel.bin';sentinel.write_bytes(bytes(length//8))
    assert length%8==0
    with (OUT/(label+'_stdout.log')).open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        return np.array(ext.qim_extract(str(sentinel),str(path),'sst',pa,pb,delta,str(OUT/(label+'.csv'))),dtype=np.uint8)

def groups(emb,pts,pa,pb,length):
    counts=np.zeros(length,dtype=int);labels=[];indices=[]
    a=np.round(np.asarray(pa,dtype=np.float64),2);b=np.round(np.asarray(pb,dtype=np.float64),2)
    for pt in pts:
        v1=np.round(np.asarray(pt['coords'],dtype=np.float64),2)-a;v2=b-a
        n1=np.linalg.norm(v1);n2=np.linalg.norm(v2)
        if n1<1e-12 or n2<1e-12:continue
        angle=np.arccos(np.clip(np.dot(v1,v2)/(n1*n2),-1,1))
        g=emb.compute_geometric_signature(angle,n1/n2)%length
        labels.append(g);indices.append(pt['indices']);counts[g]+=1
    return counts,np.array(labels),np.array(indices)

def score(bits,truth):
    a=bits.astype(float);b=truth.astype(float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return {'payload_BER':float(np.mean(bits!=truth)),'exact_recovery':bool(np.array_equal(bits,truth)),
            'NC':float(a@b/den) if den else None,'NC_defined':bool(den),
            'ownership_exact_claim_check':'accept' if np.array_equal(bits,truth) else 'reject',
            'paper_NC_ge_075':bool(a@b/den>=.75) if den else None,
            'not_calibrated_FPR':True}

def test_synthetic(emb,ext):
    records=[]
    def ok(n,cond):
        records.append({'test':n,'status':'PASS' if cond else 'FAIL'});dump(OUT/'tests.json',records)
        assert cond,n
    lat=np.arange(-19.5,20,1);lon=np.arange(.5,40,1)
    x=np.broadcast_to((10+np.arange(1600).reshape(40,40)*.02)[None],(8,40,40)).copy()
    x[:,0,0]=np.nan;mask=np.all(np.isfinite(x),axis=0);before=x.copy()
    with (OUT/'synthetic_stdout.log').open('w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
        p=emb.extract_candidate_points(x,lon,lat,None,mask);p2=emb.extract_candidate_points(x,lon,lat,None,mask)
        ok('deterministic_carrier_extraction',p==p2)
        ok('mask',all(mask[q['indices']] for q in p))
        ok('coordinate_resolution_parameter',emb.extract_candidate_points.__code__.co_consts.count(1.0)>=1)
        ok('extractor_carrier_consistency',ext.extract_candidate_points(x,lon,lat,None,mask)==p)
        pa,pb=emb.find_Pa_Pb(p)
        truth=np.unpackbits(np.array([0xA6],dtype=np.uint8));counts,_,_=groups(emb,p,pa,pb,8)
        ok('synthetic_group_coverage',bool(np.all(counts>0)))
        y=emb.qim_embed(x,lon,lat,None,p,pa,pb,truth,.01,str(OUT/'synthetic_embed.csv'))
    ok('no_inplace_modification',np.array_equal(x,before,equal_nan=True))
    path=OUT/'synthetic.nc';save(path,y,lat,lon)
    with Dataset(path) as d:
        z=d.variables['sst'][:].filled(np.nan)
        ok('serialization',np.array_equal(y,z,equal_nan=True))
    recovered=extract(ext,path,pa,pb,.01,8,'synthetic_extract')
    ok('embed_detect_roundtrip',bool(np.array_equal(recovered,truth)))
    save(path,x,lat,lon);negative=extract(ext,path,pa,pb,.01,8,'synthetic_original')
    ok('original_negative_exact_claim',not np.array_equal(negative,truth))
    # NaN-fill carrier interpretation agrees between ndarray and file masked arrays.
    with Dataset(path) as d:
        q=d.variables['sst'][:]
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            pm=ext.extract_candidate_points(q,lon,lat,None,np.all(~np.isnan(q),axis=0))
    ok('netcdf_mask_carrier_consistency',pm==p)
    return records

def main(stage):
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    assert manifest['commit']==COMMIT
    for rec in manifest['files']:
        assert sha(SRC/rec['file'])==rec['sha256'], 'source identity mismatch'
    emb=module('watermark_embedding_sst');ext=module('watermark_extraction_sst')
    if stage=='test':
        test_synthetic(emb,ext);print('Synthetic tests passed',flush=True);return
    gates=json.loads((OUT/'gates.json').read_text());assert all(gates['ST-Mark'][g]['status']=='PASS' for g in ['G1','G2'])
    assert all(r['status']=='PASS' for r in json.loads((OUT/'tests.json').read_text()))
    t=time.time();data=OISSTDatasetAdapter().load_train()
    # Canonical lat descending -> source-required ascending; no coordinate value changes.
    grid=np.full((1670,180,360),np.nan,dtype=np.float64)
    grid.reshape(1670,-1)[:,data.indices]=data.values.T
    x=grid[:,::-1,:].copy();del grid
    lat=data.lat[::-1].copy();lon=data.lon.copy();mask=data.mask[::-1,:].copy()
    assert x.shape==(1670,180,360) and mask.sum()==44219
    assert np.array_equal(x[:,::-1,:].reshape(1670,-1)[:,data.indices].T,data.values)
    del data.values
    assert np.all(np.isfinite(x[:,mask])) and np.all(np.isnan(x[:,~mask]))
    dump(OUT/'dataset.json',{**data.metadata,'adaptation':'ascending latitude, NaN land, unchanged physical coords','numpy':np.__version__,'python':platform.python_version()})
    print('Loaded OISST',time.time()-t,flush=True)
    if stage=='carrier':
        with (OUT/'carrier_stdout.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            pts=emb.extract_candidate_points(x,lon,lat,None,mask)
            pts2=emb.extract_candidate_points(x,lon,lat,None,mask)
        assert pts==pts2
        dump(OUT/'carriers.json',pts);print('Stable points',len(pts),'computing native pairwise anchors',flush=True)
        pa,pb=emb.find_Pa_Pb(pts)
        mark=emb.load_watermark(str(SRC/'watermark2.bin'));counts,labels,idx=groups(emb,pts,pa,pb,len(mark))
        np.save(OUT/'carrier_indices.npy',idx);np.save(OUT/'carrier_groups.npy',labels)
        # Source start-index rule copied for independent block accounting only.
        def pairs(c):
            n=int(np.ceil(c[0]));n+=int(n%2==0);s=np.searchsorted(c,n,side='left');return list(range(s,len(c)-1,2))
        valid=sum(np.any(mask[j:j+2,i:i+2]) for i in pairs(lon) for j in pairs(lat))
        r={'valid_2x2_blocks':int(valid),'stable_points':len(pts),'usable_carriers':len(idx),'group_counts':counts,
           'payload_length':len(mark),'covered_bits':int(np.count_nonzero(counts)),'missing_groups':np.flatnonzero(counts==0),
           'expected_capacity':'216 native bits only if all groups covered; repeated across carriers/time; not a payload-success claim',
           'Pa':pa,'Pb':pb,'threshold':.2,'grid_resolution':1.0,'deterministic_rerun':True,
           'status':'PASS' if np.all(counts>0) and len(pts)>=2 else 'BLOCKED','runtime_s':time.time()-t}
        dump(OUT/'carrier_diagnostic.json',r);print('Carrier diagnostic',r['status'],r['covered_bits'],flush=True);return
    c=json.loads((OUT/'carrier_diagnostic.json').read_text());assert c['status']=='PASS'
    pa,pb=c['Pa'],c['Pb'];pts=json.loads((OUT/'carriers.json').read_text())
    for p in pts:p['indices']=tuple(p['indices']);p['coords']=tuple(p['coords'])
    truth=np.asarray(emb.load_watermark(str(SRC/'watermark2.bin')),dtype=np.uint8)
    if stage=='functional':
        with (OUT/'native_embed_stdout.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            y=emb.qim_embed(x,lon,lat,None,pts,pa,pb,truth,.01,str(OUT/'native_embed.csv'))
        save(OUT/'native_watermarked.nc',y,lat,lon);save(OUT/'original_candidate.nc',x,lat,lon)
        np.save(OUT/'native_delta_ocean.npy',(y[:,mask].astype(float)-x[:,mask]))
        results={}
        for case,path,a,b in [('watermarked',OUT/'native_watermarked.nc',pa,pb),('original',OUT/'original_candidate.nc',pa,pb),('wrong_reference',OUT/'native_watermarked.nc',pb,pa)]:
            bits=extract(ext,path,a,b,.01,len(truth),'native_'+case)
            results[case]={**score(bits,truth),'bits':bits};dump(OUT/'functional.json',results);print(case,score(bits,truth),flush=True)
        exact_success=results['watermarked']['exact_recovery'] and not results['original']['exact_recovery'] and not results['wrong_reference']['exact_recovery']
        # Exact-claim checks cannot override a false positive under the published NC criterion.
        false_positive=any(results[k]['paper_NC_ge_075'] is True for k in ('original','wrong_reference'))
        undefined_negative=any(results[k]['paper_NC_ge_075'] is None for k in ('original','wrong_reference'))
        status='FAIL' if (not exact_success or false_positive) else ('BLOCKED' if undefined_negative else 'PASS')
        gates['ST-Mark']['G3']={'status':status,'reason':'Native roundtrip and exact checks reported separately; published NC negative checks must not be overridden by exact matching','exact_checks_pass':exact_success,'published_NC_negative_false_positive':false_positive,'published_NC_negative_undefined':undefined_negative,'scope':'fixed published-code variant'}
        if status!='PASS':
            gates['ST-Mark']['G4']={'status':'BLOCKED','reason':'G3 did not pass; no native-delta search or sensitivity run'}
        dump(OUT/'gates.json',gates);return
    if stage=='distortion':
        assert gates['ST-Mark']['G3']['status']=='PASS'
        idx=np.load(OUT/'carrier_indices.npy');labels=np.load(OUT/'carrier_groups.npy')
        values=x[:,idx[:,0],idx[:,1]];bits=truth[labels]
        # Exact source Eq14 and float32 cast, vectorized for distortion ONLY.
        # Noncarriers also float32-cast by source: include their baseline error.
        base=x[:,mask].astype(np.float32).astype(float)-x[:,mask]
        selected_base=values.astype(np.float32).astype(float)-values
        base_sse=float(np.sum(base*base)-np.sum(selected_base*selected_base))
        othermask=mask.copy();othermask[idx[:,0],idx[:,1]]=False
        z=x[:,othermask];base_max=float(np.max(np.abs(z.astype(np.float32).astype(float)-z)));del z,base,selected_base
        def measure(delta):
            v=(delta*(np.round(values/delta)+.5*bits[None])).astype(np.float32).astype(float)
            diff=v-values
            return {'delta':float(delta),'RMSE':float(np.sqrt((base_sse+np.sum(diff*diff))/(1670*44219))),
                    'max_abs':max(base_max,float(np.max(np.abs(diff))))}
        records=[];summary=[]
        for target in [.0005,.001,.005]:
            # Preregistered native-delta search: 17 geometric candidates + 12 bisection evaluations.
            trial=[]
            for d in np.geomspace(.00001,.04,17):trial.append(measure(d))
            lower=[r for r in trial if r['RMSE']<target];upper=[r for r in trial if r['RMSE']>=target]
            if lower and upper:
                lo=max(lower,key=lambda r:r['delta'])['delta'];hi=min([r for r in upper if r['delta']>lo],key=lambda r:r['delta'])['delta'] if any(r['delta']>lo for r in upper) else lo
                for _ in range(12):
                    if hi<=lo:break
                    r=measure((lo+hi)/2);trial.append(r)
                    if r['RMSE']<target:lo=r['delta']
                    else:hi=r['delta']
            legal=[r for r in trial if r['max_abs']<=.01]
            best=min(legal,key=lambda r:abs(r['RMSE']-target)) if legal else min(trial,key=lambda r:abs(r['RMSE']-target))
            matched=bool(best['max_abs']<=.01 and .95*target<=best['RMSE']<=1.05*target)
            summary.append({'target':target,**best,'status':'matched' if matched else 'unmatched','detection_run':False})
            records.extend([{'target':target,**r} for r in trial]);dump(OUT/'distortion_trials.json',records);dump(OUT/'distortion_summary.json',summary)
            print('Distortion',summary[-1],flush=True)
        native=measure(.01);actual=np.load(OUT/'native_delta_ocean.npy',mmap_mode='r')
        assert np.isclose(native['RMSE'],np.sqrt(np.mean(actual*actual)),rtol=1e-10)
        assert np.isclose(native['max_abs'],np.max(np.abs(actual)),rtol=1e-10)
        dump(OUT/'distortion_diagnostic_validation.json',{'native_delta':native,'matches_actual_embed':True})
        main=next(r for r in summary if r['target']==.001)
        gates['ST-Mark']['G4']={'status':'PASS' if main['status']=='matched' else 'FAIL','reason':'Distortion-only feasibility; no detection at tuned delta, no controlled FPR; no downstream','operating_point':main}
        dump(OUT/'gates.json',gates)

if __name__=='__main__':
    events_path=OUT/'stage_events.json'
    events=json.loads(events_path.read_text()) if events_path.exists() else []
    start=time.time();stage=sys.argv[1]
    try:
        main(stage)
    except Exception as error:
        events.append({'stage':stage,'execution':'FAIL','reason':repr(error),'runtime_s':time.time()-start})
        dump(events_path,events)
        raise
    else:
        events.append({'stage':stage,'execution':'COMPLETED','runtime_s':time.time()-start})
        dump(events_path,events)

