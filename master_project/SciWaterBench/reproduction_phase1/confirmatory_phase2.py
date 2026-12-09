"""Fixed operating point confirmatory ownership study; no strength search.
All native routines imported from the pinned source through the existing 1 degree
I/O adapter. Expected watermark comparisons are evaluator-only.
"""
from pathlib import Path
import contextlib,csv,json,time,sys,hashlib
import numpy as np
from netCDF4 import Dataset
from scipy.stats import beta
import stmark_phase1 as phase1
import specificity_phase1_5 as auditlib

OUT=phase1.PROJECT/'results/baseline_phase2'
OLD=phase1.PROJECT/'results/baseline_phase1'
DELTA=.0040839627
ROOT_SEED=2026092704

def dump(name,obj):phase1.dump(OUT/name,obj)

def preregister():
    contract=dict(version='v0.4.4',delta=DELTA,strength_search=False,RMSE_C=[.00095,.00105],max_C=.01,
      root_seed=ROOT_SEED,random_generator='PCG64; SeedSequence.spawn(6)',
      development={'Original':1000,'Wrong-reference':1000,'Wrong-watermark':1000},
      confirmatory={'Original':1000,'Wrong-reference':1000,'Wrong-watermark':1000},
      streams={'development':[0,1,2],'confirmatory':[3,4,5]},
      original_sampling='Original plus correct registered Pa/Pb and IID registered expected marks: uniform permutations of 216 native bits with 138 ones. Also report fixed native-owner Original separately (n=1).',
      reference_sampling='Watermarked native payload plus IID uniform ordered distinct stable-point pairs excluding correct registered pair; native expected mark',
      watermark_sampling='Watermarked native payload plus correct Pa/Pb and IID uniform permutations of native mark, excluding exact native mark',
      positive_sampling='One fixed native registered owner/candidate, n=1; repeated runs must not inflate denominator',
      threshold_rule='nextafter(max of every finite development null NC, +inf), conservative zero-development-accept calibration for target FPR<=.01; no positive-based threshold adjustment',
      decision='finite NC>=threshold accepts; undefined NC abstains and is not accepted, undefined rates reported separately',
      acceptance='each confirmatory null class two-sided 95% Clopper-Pearson upper<=.01; native fixed positive exact recovery+accept; fixed-native Original not accepted; strength budget matched; all conformance tests pass',
      inference='conditional fixed OISST/native payload and registered-owner sampling families, not multi-dataset/population TPR/security certification',
      holdout='draw and score confirmatory only after immutable threshold_freeze.json; never tune from confirmatory',
      simultaneous_CI=False,published_robustness_threshold=.75,calibrated_threshold_from_previous_delta_used=False)
    path=OUT/'preregistration.json'
    if path.exists():assert json.loads(path.read_text())==contract
    else:dump('preregistration.json',contract)
    return contract

def cache(ext,x,lat,lon,name):
    with (OUT/(name+'_carrier.log')).open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        pts=ext.extract_candidate_points(x,lon,lat,None,np.all(np.isfinite(x),axis=0))
    idx=np.array([p['indices'] for p in pts]);coords=np.array([p['coords'] for p in pts],dtype=float)
    vals=x[:,idx[:,0],idx[:,1]].astype(float);r=vals%DELTA
    ones=np.sum(~((r<.25*DELTA)|(r>.75*DELTA)),axis=0);zeros=len(x)-ones
    bits=(ones>zeros).astype(np.uint8)
    np.savez(OUT/(name+'_cache.npz'),coords=coords,bits=bits,ones=ones,zeros=zeros)
    return coords,bits,ones,zeros

def prepare():
    start=time.time();preregister()
    manifest=json.loads((OLD/'source_manifest.json').read_text())
    for r in manifest['files']:assert phase1.sha(OLD/'source'/r['file'])==r['sha256']
    emb=phase1.module('watermark_embedding_sst');ext=phase1.module('watermark_extraction_sst')
    c=json.loads((OLD/'carrier_diagnostic.json').read_text());pts=json.loads((OLD/'carriers.json').read_text())
    for p in pts:p['coords']=tuple(p['coords']);p['indices']=tuple(p['indices'])
    truth=np.array(emb.load_watermark(str(OLD/'source/watermark2.bin')),dtype=np.uint8)
    with Dataset(OLD/'original_candidate.nc') as nc:
        x=nc['sst'][:].filled(np.nan);lat=nc['latitude'][:];lon=nc['longitude'][:]
    with (OUT/'embed.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        y=emb.qim_embed(x,lon,lat,None,pts,c['Pa'],c['Pb'],truth,DELTA,str(OUT/'embed.csv'))
    phase1.save(OUT/'watermarked.nc',y,lat,lon)
    mask=np.all(np.isfinite(x),axis=0);d=y[:,mask].astype(float)-x[:,mask]
    rmse=float(np.sqrt(np.mean(d*d)));maximum=float(np.max(np.abs(d)))
    dump('distortion.json',dict(delta=DELTA,RMSE_C=rmse,max_C=maximum,matched=bool(.00095<=rmse<=.00105 and maximum<=.01),search_run=False))
    cache(ext,x,lat,lon,'original');cache(ext,y,lat,lon,'watermarked')
    dump('prepared.json',dict(runtime_s=time.time()-start,preregistration_sha256=phase1.sha(OUT/'preregistration.json'),
      watermarked_sha256=phase1.sha(OUT/'watermarked.nc'),original_sha256=phase1.sha(OLD/'original_candidate.nc')))
    print('Prepared fixed-delta candidate and vote caches',rmse,maximum,flush=True)

def validate_native():
    ext=phase1.module('watermark_extraction_sst');c=json.loads((OLD/'carrier_diagnostic.json').read_text());pa,pb=c['Pa'],c['Pb']
    sentinel=OUT/'public_length_sentinel.bin';sentinel.write_bytes(bytes(27));tests=[];outputs={}
    for kind,path in [('watermarked',OUT/'watermarked.nc'),('original',OLD/'original_candidate.nc')]:
        with (OUT/(kind+'_native.log')).open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            recovered=ext.qim_extract(str(sentinel),str(path),'sst',pa,pb,DELTA,str(OUT/(kind+'_native.csv')))
        z=np.load(OUT/(kind+'_cache.npz'));cached,trace=auditlib.recover(ext,z['coords'],z['bits'],pa,pb,True)
        assert np.array_equal(cached,recovered)
        for row in csv.DictReader((OUT/(kind+'_native.csv')).open()):
            i=int(row['point_index']);assert trace[i]==(int(row['hash_value']),int(row['wm_bit_idx']))
            assert z['ones'][i]==int(row['bit_1_votes']) and z['zeros'][i]==int(row['bit_0_votes'])
        tests.append(dict(test=kind+'_native_all_temporal_votes_hashes_groups_and_bits',status='PASS'))
        outputs[kind]=list(map(int,recovered));dump('native_outputs.json',outputs);dump('tests.json',tests)
        print('Native conformance PASS',kind,flush=True)

def cp(k,n):
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]

def configurations(phase,coords,truth,pa,pb):
    streams=np.random.SeedSequence(ROOT_SEED).spawn(6);rows=[]
    for index,kind in enumerate(['Original','Wrong-reference','Wrong-watermark']):
        rng=np.random.Generator(np.random.PCG64(streams[index+(3 if phase=='confirmatory' else 0)]))
        for i in range(1000):
            if kind=='Wrong-reference':
                while True:
                    pair=rng.choice(len(coords),size=2,replace=False);a,b=coords[pair].tolist()
                    if a!=pa or b!=pb:break
                expected=truth.tolist()
            else:
                a,b=pa,pb
                while True:
                    expected=rng.permutation(truth).tolist()
                    if kind=='Original' or expected!=truth.tolist():break
            rows.append(dict(id=f'{phase}/{kind}/{i:04}',kind=kind,Pa=a,Pb=b,expected=expected))
    return rows

def score_set(phase,ext,wc,wb,truth,pa,pb,native):
    conf=configurations(phase,wc,truth,pa,pb)
    dump(phase+'_configurations.json',conf);rows=[]
    for i,v in enumerate(conf):
        if v['kind']=='Wrong-reference':got,_=auditlib.recover(ext,wc,wb,v['Pa'],v['Pb'])
        else:got=np.array(native['original' if v['kind']=='Original' else 'watermarked'])
        rows.append(dict(id=v['id'],kind=v['kind'],**auditlib.metrics(got,v['expected']),recovered=list(map(int,got))))
        if (i+1)%250==0:
            dump(phase+'_trials.json',rows);print(phase,'completed',i+1,flush=True)
    return rows

def study():
    start=time.time();contract=preregister();tests=json.loads((OUT/'tests.json').read_text());assert len(tests)==2 and all(t['status']=='PASS' for t in tests)
    ext=phase1.module('watermark_extraction_sst');z=np.load(OUT/'watermarked_cache.npz');wc,wb=z['coords'],z['bits']
    c=json.loads((OLD/'carrier_diagnostic.json').read_text());pa,pb=c['Pa'],c['Pb']
    truth=np.unpackbits(np.frombuffer((OLD/'source/watermark2.bin').read_bytes(),dtype=np.uint8));native=json.loads((OUT/'native_outputs.json').read_text())
    dev=score_set('development',ext,wc,wb,truth,pa,pb,native)
    finite=[r['NC'] for r in dev if r['NC'] is not None]
    threshold=float(np.nextafter(max(finite),np.inf)) if finite else 1.
    freeze=dict(threshold=threshold,decision='finite NC >= threshold',delta=DELTA,
      preregistration_sha256=phase1.sha(OUT/'preregistration.json'),development_sha256=phase1.sha(OUT/'development_trials.json'),
      independent_confirmatory_seen=False,development_target_FPR=.01,development_actual_accepts=0)
    freeze_path=OUT/'threshold_freeze.json'
    assert not freeze_path.exists(),'Refuse to overwrite frozen threshold'
    dump('threshold_freeze.json',freeze);freeze_sha=phase1.sha(freeze_path)
    print('Threshold frozen',threshold,flush=True)
    confirm=score_set('confirmatory',ext,wc,wb,truth,pa,pb,native)
    assert phase1.sha(freeze_path)==freeze_sha
    positive=auditlib.metrics(native['watermarked'],truth);original_fixed=auditlib.metrics(native['original'],truth)
    def accept(r):return r['NC'] is not None and r['NC']>=threshold
    summary={};distributions={}
    for phase,rows in [('development',dev),('confirmatory',confirm)]:
        summary[phase]={};distributions[phase]={}
        for kind in ['Original','Wrong-reference','Wrong-watermark']:
            rr=[r for r in rows if r['kind']==kind];k=sum(accept(r) for r in rr);n=len(rr)
            summary[phase][kind]=dict(accepted=k,n=n,FPR=k/n,CI95_exact=cp(k,n),NC_undefined=sum(r['NC'] is None for r in rr),published_ge_075=sum(r['published_ge_075'] is True for r in rr)/n)
            distributions[phase][kind]={m:auditlib.stats([r[m] for r in rr]) for m in ['NC','BER','exact_match','balanced_correlation']}
        with (OUT/(phase+'_trials.csv')).open('w') as f:
            fields=[k for k in rows[0] if k!='recovered'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
    success=int(accept(positive));summary['Positive']=dict(**positive,accepted=success,n=1,TPR=float(success),CI95_exact=cp(success,1))
    summary['Original_fixed_native_owner']=dict(**original_fixed,accepted=int(accept(original_fixed)),n=1,FPR=float(accept(original_fixed)),CI95_exact=cp(int(accept(original_fixed)),1),scope='deterministic sentinel, not the sampled registered-owner FPR population')
    passed=all(v['CI95_exact'][1]<=.01 for v in summary['confirmatory'].values()) and bool(success) and positive['exact_match'] and not accept(original_fixed) and json.loads((OUT/'distortion.json').read_text())['matched']
    summary['verdict']=dict(final_status='CORE_READY' if passed else 'PENDING',threshold=threshold,confirmatory_FPR_target=.01,
       gate_rule='Each null-class two-sided exact 95% upper <= .01 plus fixed positive recovery/accept and fixed Original nonaccept',
       scope=contract['inference'],positive_population_TPR_demonstrated=False,threshold_freeze_sha256=freeze_sha,runtime_s=time.time()-start)
    dump('summary.json',summary);dump('distributions.json',distributions)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='prepare':prepare()
    elif stage=='validate':validate_native()
    elif stage=='study':study()
    else:raise ValueError(stage)
