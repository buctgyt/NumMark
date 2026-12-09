"""Development ownership audit. No changes to pinned ST-Mark source or its rules.

Cache only reference-independent temporal votes; scalar geometry/hash and both
majorities retain source arithmetic. Validate all cache entries and three full
outputs against recorded unmodified native extraction before any null scoring.
"""
from pathlib import Path
import contextlib, csv, hashlib, io, json, sys, time
import numpy as np
from netCDF4 import Dataset
from stmark_phase1 import module, sha, dump, PROJECT, save

OLD=PROJECT/'results/baseline_phase1'
OUT=PROJECT/'results/baseline_phase1_5'
SEED=20260927

def metrics(bits, expected):
    a=np.asarray(bits,dtype=float);b=np.asarray(expected,dtype=float)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    aa=a-a.mean();bb=b-b.mean(); balanced_den=np.linalg.norm(aa)*np.linalg.norm(bb)
    nc=float(a@b/den) if den else None
    return dict(NC=nc,BER=float(np.mean(a!=b)),exact_match=bool(np.array_equal(a,b)),
                balanced_correlation=float(aa@bb/balanced_den) if balanced_den else None,
                published_ge_075=(nc>=.75) if nc is not None else None,
                recovered_ones=int(a.sum()),expected_ones=int(b.sum()))

def cache(ext,name):
    filename='native_watermarked.nc' if name=='watermarked' else 'original_candidate.nc'
    with Dataset(OLD/filename) as nc:
        x=nc['sst'][:].filled(np.nan);lat=nc['latitude'][:];lon=nc['longitude'][:]
    with (OUT/(name+'_carrier.log')).open('w') as log, contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        pts=ext.extract_candidate_points(x,lon,lat,None,np.all(np.isfinite(x),axis=0))
    idx=np.array([p['indices'] for p in pts]);coords=np.array([p['coords'] for p in pts],dtype=float)
    vals=x[:,idx[:,0],idx[:,1]].astype(np.float64)
    rem=vals%.01
    n1=np.sum(~((rem<.0025)|(rem>.0075)),axis=0)
    n0=len(x)-n1;bits=(n1>n0).astype(np.uint8)
    del x,vals,rem
    # Every logged source point's actual temporal counts, including exact ties.
    legacy=list(csv.DictReader((OLD/('native_'+name+'.csv')).open()))
    for row in legacy:
        i=int(row['point_index'])
        assert tuple(coords[i])==(float(row['lon']),float(row['lat']))
        assert n1[i]==int(row['bit_1_votes']) and n0[i]==int(row['bit_0_votes'])
        assert bits[i]==int(row['extracted_bit'])
    np.savez(OUT/(name+'_vote_cache.npz'),coords=coords,bits=bits,n1=n1,n0=n0,idx=idx)
    return coords,bits,legacy

def recover(ext,coords,bits,pa,pb,trace=False):
    a=np.round(np.asarray(pa,dtype=float),2);b=np.round(np.asarray(pb,dtype=float),2)
    vote=np.zeros((216,2),dtype=np.int64);details={}
    for i,raw in enumerate(coords):
        p=np.round(raw[:2],2);v1=p-a;v2=b-a
        n1=np.linalg.norm(v1);n2=np.linalg.norm(v2)
        if n1<1e-12 or n2<1e-12:continue
        angle=np.arccos(np.clip(np.dot(v1,v2)/(n1*n2),-1,1))
        h=ext.compute_geometric_signature(angle,n1/n2);g=h%216
        vote[g,int(bits[i])]+=1
        if trace:details[i]=(h,g)
    return (vote[:,1]>vote[:,0]).astype(np.uint8),details

def configurations(wcoords,ocoords,truth,pa,pb):
    rng=np.random.default_rng(SEED);conf=[]
    def pair(coords):
        while True:
            i,j=rng.choice(len(coords),size=2,replace=False)
            a,b=coords[i].tolist(),coords[j].tolist()
            if a!=pa or b!=pb:return a,b
    def wrong():
        while True:
            v=rng.permutation(truth)
            if not np.array_equal(v,truth):return v.tolist()
    for kind,n in [('Null-2',200),('Null-3',200),('Null-4',100)]:
        for i in range(n):
            a,b=pair(wcoords if kind=='Null-2' else ocoords) if kind!='Null-3' else (pa,pb)
            conf.append(dict(id=f'{kind}-{i:03}',kind=kind,Pa=a,Pb=b,expected=wrong() if kind!='Null-2' else truth.tolist()))
    return conf

def stats(vals):
    a=np.array([float(v) for v in vals if v is not None])
    if len(a)==0:return dict(n_defined=0,n_undefined=len(vals),mean=None,std=None,median=None,p90=None,p95=None,p99=None,max=None,min=None)
    return dict(n_defined=len(a),n_undefined=len(vals)-len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else None,
                median=float(np.median(a)),p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),max=float(a.max()),min=float(a.min()))

def audit():
    start=time.time();manifest=json.loads((OLD/'source_manifest.json').read_text())
    for rec in manifest['files']:assert sha(OLD/'source'/rec['file'])==rec['sha256']
    # Contract is written before the new sample configurations are drawn/scored.
    contract=dict(seed=SEED,rng='numpy.default_rng/PCG64',counts={'Null-2':200,'Null-3':200,'Null-4':100},
        references='IID uniform ordered distinct candidate stable-point pairs; exclude registered pair only, no score filtering',
        marks='IID uniform permutations of registered 216 bits (138 ones), exclude identical truth only',
        inference='conditional on fixed OISST, native delta=.01 and fixed payload; development only',
        candidate_rule='smallest nextafter observed null NC giving <=1% accepts in each defined random-null stratum; accept NC>=threshold',
        undefined_rule='NC remains null, verification abstains/not-accepted, report undefined fraction and both denominators',
        published_threshold=.75,public_task='registered-owner verification',holdout=False,
        positive_rule='one fixed positive only; no population TPR estimate',
        gate_rule='G3b PASS_DEVELOPMENT iff finite threshold<=positive NC and worst-stratum defined empirical FPR<=.01; else UNRESOLVED ownership_specificity_not_demonstrated_on_OISST')
    dump(OUT/'sampling_contract.json',contract)
    ext=module('watermark_extraction_sst')
    wc,wb,wl=cache(ext,'watermarked');oc,ob,ol=cache(ext,'original')
    c=json.loads((OLD/'carrier_diagnostic.json').read_text());pa,pb=c['Pa'],c['Pb']
    truth=np.unpackbits(np.frombuffer((OLD/'source/watermark2.bin').read_bytes(),dtype=np.uint8))
    old=json.loads((OLD/'functional.json').read_text());tests=[]
    for case,coords,bits,a,b in [('watermarked',wc,wb,pa,pb),('original',oc,ob,pa,pb),('wrong_reference',wc,wb,pb,pa)]:
        got,trace=recover(ext,coords,bits,a,b,True)
        assert np.array_equal(got,old[case]['bits'])
        for r in csv.DictReader((OLD/('native_'+case+'.csv')).open()):
            assert trace[int(r['point_index'])]==(int(r['hash_value']),int(r['wm_bit_idx']))
        tests.append({'test':case+'_all_hashes_groups_and_216_bits_equal_native','status':'PASS'})
    assert metrics([0,0],[1,0])['NC'] is None
    assert metrics([1,0],[1,0])['NC']==1
    conf=configurations(wc,oc,truth,pa,pb)
    assert conf==configurations(wc,oc,truth,pa,pb)
    assert len(conf)==500 and all(len(v['expected'])==216 for v in conf)
    dump(OUT/'configurations.json',conf)
    tests.extend([{'test':k,'status':'PASS'} for k in ['all_temporal_counts_equal_native','source_hashes','deterministic_sampling','NC_undefined_and_identity']])
    dump(OUT/'tests.json',tests)
    pos,_=recover(ext,wc,wb,pa,pb);null1,_=recover(ext,oc,ob,pa,pb)
    rows=[dict(id='Positive',kind='Positive',**metrics(pos,truth),recovered=pos.tolist()),dict(id='Null-1',kind='Null-1',**metrics(null1,truth),recovered=null1.tolist())]
    for i,v in enumerate(conf):
        if v['kind']=='Null-3':got=pos
        else:got,_=recover(ext,oc if v['kind']=='Null-4' else wc,ob if v['kind']=='Null-4' else wb,v['Pa'],v['Pb'])
        rows.append(dict(id=v['id'],kind=v['kind'],**metrics(got,v['expected']),recovered=got.tolist()))
        if (i+1)%25==0:
            dump(OUT/'trials.json',rows);print('completed null configurations',i+1,flush=True)
    summary={}
    for k in ['Positive','Null-1','Null-2','Null-3','Null-4']:
        rr=[r for r in rows if r['kind']==k];defined=[r for r in rr if r['NC'] is not None];naccept=sum(r['published_ge_075'] is True for r in rr)
        summary[k]={m:stats([r[m] for r in rr]) for m in ['NC','BER','exact_match','balanced_correlation']}
        summary[k].update(n=len(rr),published_accepts=naccept,published_fraction_all=naccept/len(rr),published_fraction_defined=naccept/len(defined) if defined else None)
    null=[r for r in rows if r['kind'].startswith('Null')];valid=[r for r in null if r['NC'] is not None]
    candidates=sorted(set([0.0]+[float(np.nextafter(r['NC'],np.inf)) for r in valid]))
    def fprs(th):
        return {k:float(np.mean([r['NC']>=th for r in null if r['kind']==k and r['NC'] is not None])) for k in ['Null-2','Null-3','Null-4'] if any(r['kind']==k and r['NC'] is not None for r in null)}
    threshold=next(t for t in candidates if max(fprs(t).values())<=.01)
    sep=bool(threshold<=rows[0]['NC']);above=sum(r['NC']>=threshold for r in valid)
    calibration=dict(threshold=threshold,comparison='>=',positive_accept=sep,per_stratum_defined_FPR=fprs(threshold),
        pooled_defined_FPR=above/len(valid),pooled_all_nonaccept_policy_FPR=above/len(null),n_defined_null=len(valid),n_all_null=len(null),
        undefined_null=len(null)-len(valid),holdout=False,certified_FPR=False,
        null_max=max(r['NC'] for r in valid),positive_minus_null_max=rows[0]['NC']-max(r['NC'] for r in valid),
        status='candidate_calibration_result' if sep else 'ownership_specificity_not_demonstrated_on_OISST')
    dump(OUT/'summary.json',summary);dump(OUT/'calibration.json',calibration);dump(OUT/'trials.json',rows)
    with (OUT/'trials.csv').open('w') as f:
        fields=[k for k in rows[0] if k!='recovered'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
    dump(OUT/'gates.json',{'ST-Mark':{'G1':'PASS_CODE_VARIANT','G2':'PASS','G3a':'PASS','G3b':'PASS_DEVELOPMENT' if sep else 'UNRESOLVED','G4':'PENDING'},'GAHSW':{'G1':'PENDING','G2':'PENDING'},'DWT':{'G1':'BLOCKED_INCOMPLETE_DEFINITION','G2':'BLOCKED','G3a':'BLOCKED','G3b':'BLOCKED','G4':'BLOCKED'}})
    dump(OUT/'audit_execution.json',dict(runtime_s=time.time()-start,numpy=np.__version__,source_manifest_sha256=sha(OLD/'source_manifest.json'),candidate_checksums={k:sha(OLD/k) for k in ['native_watermarked.nc','original_candidate.nc']},configuration_sha256=sha(OUT/'configurations.json')))
    print(json.dumps(calibration,indent=2),flush=True)

def distortion():
    start=time.time();gates=json.loads((OUT/'gates.json').read_text())
    assert gates['ST-Mark']['G3b']=='PASS_DEVELOPMENT'
    manifest=json.loads((OLD/'source_manifest.json').read_text())
    for r in manifest['files']:assert sha(OLD/'source'/r['file'])==r['sha256']
    contract=dict(target_RMSE_C=.001,relative_tolerance=.05,max_abs_C=.01,
                  delta_grid=np.geomspace(1e-5,.04,17),bisection_steps=12,
                  objective='distortion only, no detection score; native source verification after selection',
                  operating_threshold_not_transferred=True)
    dump(OUT/'distortion_contract.json',contract)
    with Dataset(OLD/'original_candidate.nc') as nc:
        x=nc['sst'][:].filled(np.nan);lat=nc['latitude'][:];lon=nc['longitude'][:]
    mask=np.all(np.isfinite(x),axis=0);assert mask.sum()==44219 and len(x)==1670
    idx=np.load(OLD/'carrier_indices.npy');labels=np.load(OLD/'carrier_groups.npy')
    truth=np.unpackbits(np.frombuffer((OLD/'source/watermark2.bin').read_bytes(),dtype=np.uint8));bits=truth[labels]
    values=x[:,idx[:,0],idx[:,1]]
    z=x[:,mask];base=z.astype(np.float32).astype(float)-z;del z
    bsel=values.astype(np.float32).astype(float)-values
    other_sse=float(np.sum(base*base)-np.sum(bsel*bsel));del base,bsel
    othermask=mask.copy();othermask[idx[:,0],idx[:,1]]=False
    z=x[:,othermask];other_max=float(np.max(np.abs(z.astype(np.float32).astype(float)-z)));del z
    def measure(delta):
        y=(delta*(np.round(values/delta)+.5*bits[None])).astype(np.float32).astype(float)
        d=y-values
        return dict(delta=float(delta),RMSE=float(np.sqrt((other_sse+np.sum(d*d))/(44219*1670))),max_abs=max(other_max,float(np.max(np.abs(d)))))
    native=measure(.01);actual=np.load(OLD/'native_delta_ocean.npy',mmap_mode='r')
    assert np.isclose(native['RMSE'],np.sqrt(np.mean(actual*actual)),rtol=1e-10)
    assert native['max_abs']==float(np.max(np.abs(actual)))
    dump(OUT/'distortion_validation.json',dict(native_delta_001_matches_full_pinned_embedding=True,native=native))
    trial=[measure(d) for d in contract['delta_grid']]
    lower=[r for r in trial if r['RMSE']<.001];upper=[r for r in trial if r['RMSE']>=.001]
    if lower and upper:
        lo=max(r['delta'] for r in lower);after=[r['delta'] for r in upper if r['delta']>lo]
        if after:
            hi=min(after)
            for _ in range(12):
                r=measure((lo+hi)/2);trial.append(r)
                if r['RMSE']<.001:lo=r['delta']
                else:hi=r['delta']
    legal=[r for r in trial if r['max_abs']<=.01]
    best=min(legal if legal else trial,key=lambda r:abs(r['RMSE']-.001))
    dump(OUT/'distortion_trials.json',trial);dump(OUT/'selected_delta.json',best)
    print('Selected using distortion only',best,flush=True)
    emb=module('watermark_embedding_sst');c=json.loads((OLD/'carrier_diagnostic.json').read_text());pts=json.loads((OLD/'carriers.json').read_text())
    for p in pts:p['indices']=tuple(p['indices']);p['coords']=tuple(p['coords'])
    with (OUT/'budget_embed_stdout.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        y=emb.qim_embed(x,lon,lat,None,pts,c['Pa'],c['Pb'],truth,best['delta'],str(OUT/'budget_embed.csv'))
    d=y[:,mask].astype(float)-x[:,mask]
    rmse=float(np.sqrt(np.mean(d*d)));maximum=float(np.max(np.abs(d)))
    assert np.isclose(rmse,best['RMSE'],rtol=1e-10) and maximum==best['max_abs']
    save(OUT/'budget_watermarked.nc',y,lat,lon)
    matched=bool(.00095<=rmse<=.00105 and maximum<=.01)
    result=dict(target_RMSE_C=.001,delta=best['delta'],RMSE_C=rmse,max_abs_C=maximum,MAE_C=float(np.mean(np.abs(d))),
                bias_C=float(np.mean(d)),status='matched' if matched else 'unmatched',native_embedding_verified=True,
                detection_at_selected_delta='NOT_RUN',ownership_threshold_at_selected_delta='NOT_CALIBRATED',
                equal_detectability_eligible=False,runtime_s=time.time()-start,candidate_sha256=sha(OUT/'budget_watermarked.nc'))
    dump(OUT/'distortion_summary.json',result)
    gates['ST-Mark']['G4']='PASS_DISTORTION_ONLY' if matched else 'UNMATCHED'
    dump(OUT/'gates.json',gates);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='distortion':distortion()
    else:audit()
