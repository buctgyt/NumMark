"""Only preregistered synthetic and, if passed, fixed OISST smoke; no full run."""
import json, hashlib, time, csv, sys, subprocess, os
from pathlib import Path
from collections import Counter
import numpy as np
from .method import embed, detect, verify

ROOT=Path(__file__).resolve().parents[2];PROJECT=ROOT/'SciWaterBench';OUT=PROJECT/'results/shehab_v0.8.1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def key(wrong=False):return hashlib.sha256(('OWB-Shehab-v081-'+('wrong' if wrong else 'development')).encode()).digest()
def worker():
    # Small candidate-only process. Read paths and their digests recorded; no fit or claim input.
    request=json.loads(sys.stdin.read());p=Path(request['candidate']);side=Path(request['sidecar'])
    table=np.load(p,allow_pickle=False);pk=table['pk'];values=table['values']
    allowed={p.resolve(),side.resolve()}; opened=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=Path(os.fsdecode(args[0])).resolve()
            if ROOT in path.parents and path not in allowed:
                raise PermissionError('unregistered detector workspace read: '+str(path))
            opened.append(str(path))
    sys.addaudithook(audit)
    s=json.loads(side.read_text());result=detect(pk,values,key(request['wrong']),s)
    result['input_audit']={'candidate':str(p),'sidecar':str(side),'payload_truth_read':False,
                           'original_fitted_artifacts_read':False,'fitting_called':False,'workspace_reads_after_load':opened}
    sys.stdout.write(json.dumps(result))

def isolated(candidate,sidecar,wrong=False):
    p=subprocess.run([sys.executable,'-m','shehab_v081.runner','worker'],input=json.dumps({'candidate':str(candidate),'sidecar':str(sidecar),'wrong':wrong}),text=True,capture_output=True,check=True)
    return json.loads(p.stdout)

def metrics(x,y):
    d=y-x
    return {'RMSE':float(np.sqrt(np.mean(d*d))),'MAE':float(np.mean(abs(d))),
            'max':float(np.max(abs(d))),'bias':float(np.mean(d))}

def run_condition(name,pk,x,lower,upper,profile,payload):
    folder=OUT/name;folder.mkdir(exist_ok=False)
    np.savez(folder/'original.npz',pk=pk,values=x)
    start=time.monotonic()
    y,side,log=embed(pk,x,payload,key(),lower,upper,profile)
    seconds=time.monotonic()-start
    np.savez(folder/'watermarked.npz',pk=pk,values=y)
    dump(folder/'detector_sidecar.json',side);dump(folder/'embedding_log.json',log)
    dump(folder/'registered_claim.json',{'bits':payload.tolist(),'role':'verifier only; not extractor input'})
    cases={}
    for case,path,wrong in [('Positive','watermarked.npz',False),('Original','original.npz',False),('Wrong-key','watermarked.npz',True)]:
        recovery=isolated(folder/path,folder/'detector_sidecar.json',wrong)
        dump(folder/(case+'_recovery.json'),recovery);cases[case]=verify(recovery,payload)
        cases[case]['T_star']=recovery['T_star']
    # Independent numerical rerun and disk roundtrip check. Never tune on its result.
    y2,side2,log2=embed(pk,x,payload,key(),lower,upper,profile)
    deterministic=bool(np.array_equal(y,y2) and side==side2 and log==log2)
    z=np.load(folder/'watermarked.npz',allow_pickle=False)
    roundtrip=bool(np.array_equal(z['pk'],pk) and np.array_equal(z['values'],y))
    term=Counter(p['termination'] for p in log['partitions'])
    normal=all(p['termination'] in ['mesh_tolerance','max_sweeps'] for p in log['partitions'])
    checks={'embedding_executes':True,'optimizer_normal_termination':normal,'table_generated':True,
            'correct_owner_accepts':cases['Positive']['accept'],'Original_rejects':not cases['Original']['accept'],
            'wrong_key_rejects':not cases['Wrong-key']['accept'],'deterministic_rerun':deterministic,'serialization_roundtrip':roundtrip}
    result={'name':name,'profile':profile,'checks':checks,'PASS':all(checks.values()),'cases':cases,
            'distortion':metrics(x,y),'T_star':side['T_star'],'termination_counts':dict(term),
            'convergence_fraction':term['mesh_tolerance']/len(log['partitions']),'seconds_first_embed':seconds,
            'rows':len(x),'partitions':len(log['partitions']),'sidecar_sha256':sha(folder/'detector_sidecar.json')}
    dump(folder/'summary.json',result)
    print(name,json.dumps({k:result[k] for k in ['PASS','cases','distortion','termination_counts']}),flush=True)
    return result,y

def smoke_data():
    from netCDF4 import Dataset
    with Dataset(ROOT/'data/lsmask.nc') as f:
        v=next(v for k,v in f.variables.items() if k not in ['lat','lon','time']);mask=np.asarray(v[:]).squeeze()==1
    ocean=np.flatnonzero(mask.ravel());assert len(ocean)==44219
    chosen=ocean[np.floor(np.linspace(0,len(ocean)-1,512)).astype(int)]
    times=np.floor(np.linspace(0,1669,32)).astype(int)
    frames=[]
    with Dataset(ROOT/'data/sst.wkmean.1990-present.nc') as f:
        v=f.variables['sst'];scale=float(v.scale_factor);offset=float(v.add_offset);v.set_auto_maskandscale(False)
        lat=np.asarray(f.variables['lat'][:]);lon=np.asarray(f.variables['lon'][:]);dates=np.asarray(f.variables['time'][times])
        for t in times:
            raw=np.asarray(v[t]);assert np.all(raw.ravel()[chosen]!=32767)
            frames.append(raw.astype(float)*scale+offset)
    frames=np.stack(frames)
    pk=np.array([(t,p//360,p%360) for t in times for p in chosen],dtype=np.uint32)
    values=frames.reshape(32,-1)[:,chosen].ravel()
    return pk,values,{'frames':frames,'mask':mask,'lat':lat,'lon':lon,'dates':dates,'times':times,'chosen':chosen}

def main():
    prereg=OUT/'preregistration.json';assert sha(prereg)==(OUT/'preregistration.sha256').read_text().strip()
    reg=json.loads(prereg.read_text());fixed=reg['benchmark_fixed'];profiles=fixed['profiles']
    sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};dump(OUT/'implementation_freeze.json',sources)
    payload=np.array(list(fixed['payload']),dtype=int)
    rng=np.random.Generator(np.random.PCG64(fixed['seed']));n=fixed['synthetic']['rows']
    ranges=np.array([[-4,-1],[1,4],[-.1,.1],[-10,10]])[np.arange(n)%4]
    x=rng.uniform(ranges[:,0],ranges[:,1]);x[::31]=0.
    pk=np.column_stack([np.arange(n),np.zeros(n,int),np.zeros(n,int)]).astype(np.uint32)
    bound=fixed['synthetic']['absolute_bound'];lower=np.full(n,-bound);upper=np.full(n,bound)
    a,_=run_condition('synthetic_A',pk,x,lower,upper,profiles['A'],payload)
    all_results=[a];smoke={'status':'NOT_RUN_SYNTHETIC_GATE'};sensitivity={'status':'NOT_RUN_SYNTHETIC_GATE'}
    if a['PASS']:
        for name in ['B','C']:
            result,_=run_condition('synthetic_'+name,pk,x,lower,upper,profiles[name],payload);all_results.append(result)
        rms=[r['distortion']['RMSE'] for r in all_results];conv=[r['convergence_fraction'] for r in all_results]
        ber=[r['cases']['Positive']['BER_with_erasure_as_error'] for r in all_results]
        sensitive=(max(rms)/min(rms)>1.25 or max(conv)-min(conv)>.2 or max(ber)-min(ber)>.0625 or
                   any(len({r['cases'][case]['accept'] for r in all_results})>1 for case in ['Positive','Original','Wrong-key']))
        sensitivity={'status':'IMPLEMENTATION_SENSITIVE' if sensitive else 'NO_HIGH_SENSITIVITY_OBSERVED',
                     'RMSE_max_min_ratio':max(rms)/min(rms),'convergence_fraction_span':max(conv)-min(conv),
                     'positive_BER_span':max(ber)-min(ber),'canonical':'A unchanged','not_parameter_selection':True}
        pk,values,context=smoke_data();bound=.005*abs(values)
        lower=np.maximum(-bound,-5-values);upper=np.minimum(bound,40-values)
        smoke,y=run_condition('oisst_smoke_A',pk,values,lower,upper,profiles['A'],payload)
        original=context['frames'];candidate=original.copy();candidate.reshape(32,-1)[:,context['chosen']]=y.reshape(32,512)
        selected=np.zeros((180,360),bool);selected.ravel()[context['chosen']]=True
        np.savez(OUT/'oisst_smoke_A/context_original.npz',**context)
        np.savez(OUT/'oisst_smoke_A/context_watermarked.npz',**dict(context,frames=candidate))
        serialized=np.load(OUT/'oisst_smoke_A/context_watermarked.npz',allow_pickle=False)
        smoke['mask_checks']={'mask_unchanged':bool(np.array_equal(serialized['mask'],context['mask'])),
                              'unselected_land_missing_unchanged':bool(np.array_equal(candidate[:,~selected],original[:,~selected])),
                              'coordinates_unchanged':all(np.array_equal(serialized[k],context[k]) for k in ['lat','lon','dates','times','chosen']),
                              'selected_all_ocean':bool(context['mask'][selected].all()),
                              'physical_float_serialization':bool(np.array_equal(serialized['frames'],candidate))}
        smoke['PASS']=smoke['PASS'] and all(smoke['mask_checks'].values());dump(OUT/'oisst_smoke_A/summary.json',smoke)
    dump(OUT/'summary.json',{'synthetic':all_results,'sensitivity':sensitivity,'smoke':smoke,
         'fidelity':reg['fidelity'],'definition_status':'READY_FOR_EVIDENCE_CONSISTENT_REIMPLEMENTATION',
         'full_equal_distortion_run':False,'canonical':'A','preregistration_sha256':sha(prereg)})
    assert sources=={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    assert sha(prereg)==(OUT/'preregistration.sha256').read_text().strip()
    print('DONE; no LSTM, attacks, or full OISST.',flush=True)

if __name__=='__main__':
    worker() if len(sys.argv)>1 and sys.argv[1]=='worker' else main()
