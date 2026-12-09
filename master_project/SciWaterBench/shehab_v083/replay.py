"""Only preregistered synthetic and, if passed, fixed OISST smoke; no full run."""
import json, hashlib, time, csv, sys, subprocess, os
from pathlib import Path
from collections import Counter
import numpy as np
from .method import embed, detect, verify

ROOT=Path(__file__).resolve().parents[2];PROJECT=ROOT/'SciWaterBench';OUT=PROJECT/'results/shehab_v0.8.3'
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
    p=subprocess.run([sys.executable,'-m','shehab_v083.replay','worker'],input=json.dumps({'candidate':str(candidate),'sidecar':str(sidecar),'wrong':wrong}),text=True,capture_output=True,check=True)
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

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker()
    else:raise SystemExit('Use explicit fixed-profile replay launcher; no automatic experiment sequence.')
