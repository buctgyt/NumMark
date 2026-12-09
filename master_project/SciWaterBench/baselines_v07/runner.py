"""Authorized v0.7 stages only: prepare, metrics, development, report."""
import os,sys,json,csv,time,secrets,unittest,io,gc,hashlib,platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import scipy
from owb.common import PROJECT,ROOT,dump,sha,clean
from owb.metrics import distortion,level1,area_weights,pod_fit,representation
from sdeim.sensors import cpqr_sensors
from owb.keys import derived_key
from .methods import AK,TemporalDWT,matched_noise
from .data import load,write_candidate,verify_candidate
from .isolation import detect

OUT=PROJECT/'results/baselines_v0.7'
PAYLOAD=b'OWBv0701'
def read(name):return json.loads((OUT/name).read_text())
def savecsv(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(clean(v)) if isinstance(v,(list,dict)) else clean(v) for k,v in r.items()})
def selected(rows,param):
    feasible=[r for r in rows if r['max_abs']<=.01]
    if not feasible:raise RuntimeError('no point under max cap')
    r=min(feasible,key=lambda r:(abs(r['RMSE']-.001),r[param]))
    return r,'matched' if .00095<=r['RMSE']<=.00105 else 'REPRODUCED_UNMATCHED'

def tests():
    s=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromName('baselines_v07.test_methods')
    result=unittest.TextTestRunner(stream=s,verbosity=2).run(suite)
    (OUT/'tests.log').write_text(s.getvalue());dump(OUT/'tests.json',{'tests':result.testsRun,'passed':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors)})
    if not result.wasSuccessful():raise RuntimeError(s.getvalue())
    # Runtime isolation smoke tests BEFORE any OISST embedding.
    td=OUT/'test_fixtures';td.mkdir(exist_ok=True);x=np.random.default_rng(31).integers(-180,3500,(30,40),dtype=np.int16)
    np.save(td/'candidate.npy',x);np.save(td/'forbidden_original.npy',x)
    dump(td/'schema.json',{'lat_index':list(range(30)),'lon_index':[0]*30,'time_start':0})
    cfg={'schema_path':str(td/'schema.json'),'gamma':5,'xi':1,'alpha':.01}
    a=detect('AK',td/'candidate.npy',bytes(range(32)),cfg,td/'audit','candidate_only')
    b=detect('AK',td/'candidate.npy',bytes(range(32)),cfg,td/'audit','forbidden_probe',td/'forbidden_original.npy')
    assert b['blocked'] and a['n']>0
    dump(OUT/'isolation_tests.json',{'passed':True,'tests':2,'forbidden_original_blocked':True})

def prepare():
    if (OUT/'prepared.json').exists():raise RuntimeError('prepared output exists; do not overwrite')
    tests();print('27 tests passed; loading original OISST',flush=True)
    private=OUT/'private';private.mkdir(mode=0o700,exist_ok=True);os.chmod(private,0o700)
    kp=private/'development.key'
    if not kp.exists():
        fd=os.open(kp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(secrets.token_bytes(32))
    key=kp.read_bytes()
    prereg={'target':.001,'interval':[.00095,.00105],'max':.01,'AK_gammas':[40,45,48,49,50,51,52,55,60],'AK_xi':1,
            'AK_hash':'SHA256(K||SHA256(K||PK)); mark=SHA256(K||PK) mod2','AK_native_alpha':.01,
            'DWT_deltas':(np.sqrt(12)*.001*np.array([.9,.95,1,1.05,1.1])).tolist(),
            'noise_root_seed':2026092706,'noise_spawn_keys':[[i] for i in range(5)],'noise_scheme':'TruncNormal6-RMS; time-major ocean ordering',
            'development_null_owner_keys':20,'development_sampling':'HMAC-derived domain-separated keys; paired Original and watermarked per wrong key',
            'calibration_rule':'nextafter(max development null z,+inf); no confirmatory; no 1% FPR certification',
            'payload_hex':PAYLOAD.hex(),'key_identifier':'owb-v07-development-001','key_commitment_sha256':hashlib.sha256(key).hexdigest(),
            'lstm':False,'attacks':False,'protocol_B':False,'protected_methods_modified':False}
    dump(OUT/'preregistration.json',prereg)
    adapter,bundle,packed,base,meta=load();x=bundle.values
    np.save(OUT/'Original_float.npy',x);np.save(OUT/'Original_packed.npy',packed)
    dump(OUT/'public_schema.json',{k:base[k] for k in ['lat_index','lon_index','time_start']})
    np.savez(OUT/'public_coordinates.npz',lat=bundle.lat,lon=bundle.lon,indices=bundle.indices,mask=bundle.mask,dates=bundle.dates)
    dump(OUT/'dataset_manifest.json',{**adapter.describe(),**meta,'ordering_verified_against_legacy':True})
    unique=np.unique(packed);bitrows=[]
    for bit in range(16):
        changed=(unique.view(np.uint16)^(1<<bit)).view(np.int16)
        illegal=int(np.sum((changed<-500)|(changed>4000)|(changed==32767)))
        step=(1<<bit)*meta['scale_factor']
        bitrows.append({'bit_position':bit,'max_abs_Delta_packed':1<<bit,'max_abs_Delta_SST_C':step,
                        'expected_abs_per_selected_mark_C':step/2,'expected_RMSE_per_selected_mark_C':step/np.sqrt(2),
                        'expectation_assumption':'uniform independent target bit; half unchanged',
                        'illegal_flipped_distinct_values':illegal,'distinct_values_audited':len(unique),
                        'eligible_under_budget':bit==0 and illegal==0,'reason':'sign bit forbidden' if bit==15 else 'max constraint' if bit else 'native xi=1'})
    savecsv('AK_bit_perturbation.csv',bitrows);assert bitrows[0]['eligible_under_budget']
    methods=[];serialization=[]
    def persist(name,y,ispacked,cfg,status,extra=None):
        path=OUT/(name+'.npy');np.save(path,y)
        nc=OUT/(name+'.nc');print(name+': serialize and verify full coordinates/land/Test',flush=True)
        write_candidate(adapter.source,nc,y,bundle.indices,ispacked)
        check=verify_candidate(adapter.source,nc,y,bundle.indices,ispacked);serialization.append({'Method':name,**check})
        methods.append({'Method':name,'candidate':str(path),'netcdf':str(nc),'packed':ispacked,'config':cfg,'status':status,'extra':extra or {},
                        'npy_sha256':sha(path),'netcdf_sha256':sha(nc)})
        dump(OUT/'serialization.json',serialization)
    print('AK: exact native tuple hashes',flush=True);a=AK();records=a.prepare(packed,key,base);rows=[];best=None;bestrec=None
    for gamma in prereg['AK_gammas']:
        yy,stats=a.embed_prepared(packed,records,{**base,'gamma':gamma});diff=(yy.astype(float)-packed)*meta['scale_factor']
        r={'gamma':gamma,'xi':1,**distortion(np.zeros(1),diff),**stats};rows.append(r)
        if r['max_abs']<=.01 and (bestrec is None or (abs(r['RMSE']-.001),gamma)<(abs(bestrec['RMSE']-.001),bestrec['gamma'])):best=yy;bestrec=r
        print('AK',gamma,r['RMSE'],r['max_abs'],flush=True)
    chosen,status=selected(rows,'gamma');savecsv('AK_strength_search.csv',rows)
    persist('AK',best,True,{'schema_path':str(OUT/'public_schema.json'),'gamma':chosen['gamma'],'xi':1,'alpha':.01},status,chosen)
    del records,best,yy,diff;gc.collect()
    print('DWT: preparing keyed permutation',flush=True);d=TemporalDWT();state=d.prepare(x,key);rows=[];best=None;bestrec=None
    for delta in prereg['DWT_deltas']:
        yy=d.embed_prepared(x,PAYLOAD,state,{'delta':delta});r={'delta':delta,**distortion(x,yy)};rows.append(r)
        if r['max_abs']<=.01 and (bestrec is None or (abs(r['RMSE']-.001),delta)<(abs(bestrec['RMSE']-.001),bestrec['delta'])):best=yy;bestrec=r
        print('DWT',delta,r['RMSE'],r['max_abs'],flush=True)
    chosen,status=selected(rows,'delta');savecsv('DWT_strength_search.csv',rows)
    persist('TemporalDWT-QIM',best,False,{'delta':chosen['delta']},status,chosen)
    del state,best,yy;gc.collect()
    for i,seed in enumerate(np.random.SeedSequence(prereg['noise_root_seed']).spawn(5)):
        name=f'MatchedNoise-{i+1}';y,extra=matched_noise(x,seed);r=distortion(x,y)
        if not abs(r['RMSE']-.001)<=1e-10 or r['max_abs']>.01:raise RuntimeError('noise budget violation; no reseeding')
        persist(name,y,False,{},'matched',{**extra,**r,'spawn_key':list(seed.spawn_key)});del y;gc.collect()
    dump(OUT/'prepared.json',{'conditions':methods,'preregistration_sha256':sha(OUT/'preregistration.json'),'numpy':np.__version__,'scipy':scipy.__version__,
                              'python':sys.version,'platform':platform.platform(),'git_commit':None,'git_reason':'workspace not git repository',
                              'code_sha256':{p.name:sha(p) for p in (PROJECT/'baselines_v07').glob('*') if p.is_file()},'noise_realizations':5})
    print('PREPARED: 2 watermark methods + 5 noise realizations',flush=True)

def metrics():
    if (OUT/'metrics_complete.json').exists():raise RuntimeError('metrics output exists')
    run=read('prepared.json');meta=read('dataset_manifest.json');coords=np.load(OUT/'public_coordinates.npz')
    x=np.load(OUT/'Original_float.npy');w=area_weights(coords['lat'],coords['indices'],len(coords['lon']))
    print('Fresh Original mean/POD300/CPQR',flush=True);start=time.time();ref=pod_fit(x,300);refs=cpqr_sensors(ref['u'],100)
    np.savez(OUT/'Original_fit.npz',**ref,sensors=refs)
    l1rows=[];summary=[]
    for c in run['conditions']:
        name=c['Method'];started=time.time();y=np.load(c['candidate'])
        if c['packed']:y=y.astype(float)*meta['scale_factor']+meta['offset']
        print(name+': L1 and fresh POD/CPQR',flush=True);l1=level1(x,y,w);fit=pod_fit(y,300);sensors=cpqr_sensors(fit['u'],100)
        rep=representation(x,y,coords['dates'],ref,fit);overlap=int(len(np.intersect1d(sensors,refs)))
        rep['CPQR']={'overlap':overlap,'count':100,'Jaccard':overlap/(200-overlap),'sensor_rule':'CPQR of first100 POD modes; historical deterministic protocol'}
        rep['singular_values']['relative_L2_change']=float(np.linalg.norm(fit['s']-ref['s'])/np.linalg.norm(ref['s']))
        rep['singular_values']['top300_relative_L2_change']=float(np.linalg.norm(fit['s'][:300]-ref['s'][:300])/np.linalg.norm(ref['s'][:300]))
        np.savez(OUT/(name+'_fit.npz'),**fit,sensors=sensors)
        dump(OUT/(name+'_level1.json'),l1);dump(OUT/(name+'_level2.json'),rep)
        l1rows.append({'Method':name,**l1});p=rep['POD']['300']
        summary.append({'Method':name,'status':c['status'],'RMSE_C':l1['RMSE'],'max_C':l1['max_abs'],
                        'POD300_projection_distance':p['projection_distance'],'POD300_max_angle_degrees':p['max_principal_angle_degrees'],
                        'singular_relative_L2_change':rep['singular_values']['relative_L2_change'],
                        'CEV300_original':p['original_CEV'],'CEV300_candidate':p['candidate_CEV'],'CEV300_delta':p['candidate_CEV']-p['original_CEV'],
                        'CPQR_overlap':overlap,'CPQR_Jaccard':overlap/(200-overlap),'runtime_s':time.time()-started})
        savecsv('level1_metrics.csv',l1rows);savecsv('level2_summary.csv',summary)
        dump(OUT/'summary_partial.json',summary);del y,fit,rep;gc.collect();print(name+' metrics complete',flush=True)
    dump(OUT/'metrics_complete.json',{'summary':summary,'runtime_s':time.time()-start,'fresh_fits':8,'LSTM_trainings':0,'test_evaluation':False})

def development():
    if (OUT/'development_complete.json').exists():raise RuntimeError('development results exist')
    run=read('prepared.json');key=(OUT/'private/development.key').read_bytes();a=next(c for c in run['conditions'] if c['Method']=='AK');d=next(c for c in run['conditions'] if c['Method']=='TemporalDWT-QIM')
    jobs=[('AK','Positive',a['candidate'],key,a['config'],'correct'),('AK','Original-fixed',str(OUT/'Original_packed.npy'),key,a['config'],'correct')]
    for i in range(20):
        wrong=derived_key(key,f'OWB-v07-AK-development-null-{i}')
        jobs += [('AK','Original',str(OUT/'Original_packed.npy'),wrong,a['config'],str(i)),('AK','Wrong-key',a['candidate'],wrong,a['config'],str(i))]
    wrong=derived_key(key,'OWB-v07-DWT-wrong-key')
    jobs += [('TemporalDWT-QIM','Positive',d['candidate'],key,d['config'],'correct'),('TemporalDWT-QIM','Original',str(OUT/'Original_float.npy'),key,d['config'],'correct'),('TemporalDWT-QIM','Wrong-key',d['candidate'],wrong,d['config'],'wrong')]
    rows=[]
    def perform(job):
        method,case,path,k,cfg,idx=job;label=method+'_'+case+'_'+idx
        result=detect(method,path,k,cfg,OUT/'access_audit',label)
        result.pop('python_open_audit',None)
        if method=='TemporalDWT-QIM':
            from owb.payload import frame
            ub,cb=frame(PAYLOAD);result['coded_BER']=float(np.mean(np.asarray(result['coded_bits'])!=cb));result['payload_BER']=float(np.mean(np.asarray(result['decoded_frame_bits'])[:64]!=ub[:64]))
        return {'Method':method,'Case':case,'key_identifier':idx,**result}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(perform,j) for j in jobs]
        for f in as_completed(futures):
            r=f.result();rows.append(r);dump(OUT/'development_partial.json',rows)
            print(r['Method'],r['Case'],r['key_identifier'],'native_accept',r['native_accept'],flush=True)
    rows.sort(key=lambda r:(r['Method'],r['Case'],r['key_identifier']))
    null=[r['score_z'] for r in rows if r['Method']=='AK' and r['Case'] in ['Original','Original-fixed','Wrong-key']]
    threshold=float(np.nextafter(max(null),np.inf));stats={}
    for case in ['Positive','Original-fixed','Original','Wrong-key']:
        group=[r for r in rows if r['Method']=='AK' and r['Case']==case];z=np.array([r['score_z'] for r in group])
        for r in group:r['calibrated_candidate_accept']=r['score_z']>=threshold
        stats[case]={'n':len(z),'mean':float(z.mean()),'std':float(z.std(ddof=1)) if len(z)>1 else None,
                     'median':float(np.median(z)),'p95':float(np.quantile(z,.95)),'max':float(z.max()),
                     'native_accepts':sum(r['native_accept'] for r in group),'candidate_accepts':sum(r['calibrated_candidate_accept'] for r in group)}
    dump(OUT/'development_complete.json',{'candidate_threshold_z':threshold,'native_alpha':.01,'rows':rows,'distribution':stats,
         'scope':'development only; threshold selected on these nulls; no confirmatory FPR claim; Original/watermarked trials paired by owner key',
         'null_count':len(null),'positive_count':1})
    savecsv('detection_metrics.csv',rows);print('DEVELOPMENT COMPLETE; not confirmatory',flush=True)

if __name__=='__main__':
    {'prepare':prepare,'metrics':metrics,'development':development}[sys.argv[1]]()
