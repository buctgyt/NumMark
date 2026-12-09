"""Incremental CoverType/classic-method evaluation; preserves frozen history."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, csv, hashlib, json, sys, time, traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import domain_expansion_v5 as old, literature_comparison_v9 as previous
from scripts.rp1 import prepare_covertype_v1 as cover
from watermark.benchmark import classic_numeric_v1 as classic, literature_adapters_v8 as newer
from watermark.benchmark import zero_numeric_v8 as z1, zero_numeric_v2 as z2, domain_methods_v5 as dm
from watermark.benchmark.legacy_adapters_v4 import fit_representation, make_method
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import upper_binomial
from watermark.benchmark.common import Incompatible
read,write,sha=previous.read,previous.write,previous.sha
OUT=ROOT/'results/rp1_covertype_expansion_v1'
REPORT=ROOT/'reports/rp1_covertype_expansion_v1'
CFG=ROOT/'configs/rp1/covertype_expansion_v1'
PHASES={'development':1,'calibration':2,'validation':3}
REPEATS={'development':1,'calibration':3,'validation':3}
NULLS={'development':0,'calibration':39,'validation':59}
SCOPE=read(ROOT/'configs/rp1/numerical_scope_v3/method_scope.json')['new_batch_implementation_allowlist']
INCOMPATIBLE={
    'RCV':'requires genuine contiguous time samples and distinct reference/target fields',
    'Dataset-DWT':'requires genuine contiguous time samples',
    'Energy-frequency-NN':'requires genuine temporal windows; unordered rows are not time',
    'SensorStream':'requires genuine sensor streams',
    'ECGMetadata':'requires ECG signals and ECG-specific metadata',
    'ST-Mark':'requires real spatial coordinates and temporal neighborhoods',
    'DEM-DCT':'requires a real elevation grid; tabular elevation alone is insufficient',
}
PANEL=[('D24',n) for n in SCOPE if n not in INCOMPATIBLE]+[(d,classic.LI) for d in ['D24','D08','D17']]
VARIANT='Li-M-VPK-component'
DIAGNOSTIC=[(d,VARIANT) for d in ['D24','D08','D17']]
ZERO_OLD=['Camara2014-adapted',z2.KH,z2.CX]
ZERO_PANEL=[('D24',n) for n in ZERO_OLD]+[(d,n) for d in ['D24','D08','D17'] for n in [classic.BC,classic.DCT]]

def seed(*parts):return hashlib.sha256(('|'.join(map(str,('covertype-v1',)+parts))).encode()).digest()

def directory(did):return cover.DATA if did=='D24' else old.directory(did)

@lru_cache(None)
def data(did):
    if did=='D24':return dict(np.load(directory(did)/'prepared.npz',allow_pickle=False)),read(directory(did)/'metadata.json')
    return old.load(did)

@lru_cache(None)
def training(did):
    if did!='D24':return old.training(did)
    a,m=data(did);names=a['field_names'].astype(str).tolist();bounds=m['constraints']['bounds']
    lo=np.array([-np.inf if bounds[n][0] is None else bounds[n][0] for n in names])
    hi=np.array([np.inf if bounds[n][1] is None else bounds[n][1] for n in names])
    train=a['values'][a['split']==0];ints=list(range(10))
    rep=fit_representation(train,names,ints,list(np.flatnonzero(lo==0)),dict(m,_field_bounds=(lo,hi),native_quantum=[1.]*10))
    fit=rep.encode(np.stack([train.min(0),train.max(0)]))
    return rep,fit,ints,lo,hi

@lru_cache(None)
def context(did,phase):
    a,m=data(did);rep,fit,ints,lo,hi=training(did)
    if did=='D24':
        candidates=np.flatnonzero(a['split']==PHASES[phase])
        order=np.random.default_rng(int.from_bytes(seed(did,phase,'support')[:8],'big')).permutation(candidates)
        idx=np.sort(order[:512]);neg=np.sort(order[512:1024])
    else:
        _,_,_,idx,neg,*_=previous.context(did,phase)
    x=rep.encode(a['values'][idx]);ids=a.get('row_ids',np.arange(len(a['values'])))[idx].astype(str)
    return dict(a=a,m=m,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,idx=idx,neg=neg,
                x=x,raw=a['values'][idx],represented=rep.decode(x),ids=ids,names=a['field_names'].astype(str).tolist())

@lru_cache(None)
def medical_fit():
    path=OUT/'training/D24/Medical-CP/fit.json'
    if path.exists():return read(path)
    a,_=data('D24');rep,*_=training('D24');idx=np.flatnonzero(a['split']==0)
    idx=np.sort(np.random.default_rng(2026102305).choice(idx,2048,replace=False))
    fit=dm.medical_fit(rep.encode(a['values'][idx]),a['target'][idx]);fit['training_rows']=idx.tolist()
    write(path,fit);return fit

def instance(name,did,phase,x=None,ids=None):
    c=context(did,phase);x=c['x'] if x is None else x;ids=c['ids'] if ids is None else ids
    if name in [classic.LI,VARIANT]:return classic.LiFingerprint(ids,'M' if name==VARIANT else 'T')
    if name in ['SelfID','MomentCorr']:
        return newer.make(name,center=(c['fit'][0]+c['fit'][1])/2,scale=c['rep'].std/c['rep'].quantum)
    if name=='HGW':return dm.HGW(x,did+'/'+phase)
    if name=='Medical-CP':return dm.WindowMedical(x,c['names'],did+'/'+phase,medical_fit(),None)
    return make_method(name,x,ids,c['names'],did+'/covertype-v1/'+phase,c['fit'],c['m'],budget_ticks=10)

def detect(method,x,y,side,key,payload):
    if method.name in ['SelfID','MomentCorr']:return method.detect(y,key,payload,side)
    return detect_case(method,x,y,side,key,payload)

@lru_cache(None)
def control(did,phase):
    p=OUT/'controls'/did/phase
    return read(p/'record.json'),dict(np.load(p/'arrays.npz',allow_pickle=False))

@lru_cache(None)
def model():return dict(np.load(cover.DATA/'model.npz',allow_pickle=False))

def precision2(c,x):
    rep=c['rep']
    lower=getattr(rep,'tick_lower',np.ceil(c['lo']/rep.quantum))
    upper=getattr(rep,'tick_upper',np.floor(c['hi']/rep.quantum))
    return np.clip(2*np.rint(x/2),lower,upper)

def evaluate(did,phase,candidate):
    c=context(did,phase);a=c['a'];idx=c['idx']
    if did=='D24':
        saved=dict(np.load(cover.DATA/f'{phase}_prediction.npz',allow_pickle=False))
        rows=saved['indices'];prob=saved['probability'];locations=np.searchsorted(rows,idx)
        pred=cover.predict(candidate,a['protected'][idx],model());prob[locations]=pred
        return dict(metrics=cover.metrics(a['target'][rows],prob),prediction=pred,
                    support_metrics=cover.metrics(a['target'][idx],pred),scored_samples=len(rows))
    values=a['values'].copy();values[idx]=candidate
    r=old.evaluate(did,values,phase)
    rows=np.flatnonzero((a['split']==PHASES[phase]) & a.get('eligible',np.ones(len(a['split']),bool)))
    selected=np.isin(rows,idx);pred=np.asarray(r['prediction'])[selected];truth=a['target'][rows[selected]]
    # D08/D17 have frozen scalar regression tasks.
    assert len(pred)==len(idx)
    delta=pred.reshape(-1)-truth.reshape(-1)
    return dict(metrics=r['metrics'],prediction=pred,support_metrics=dict(rmse=float(np.sqrt(np.mean(delta**2))),mae=float(np.mean(abs(delta)))),scored_samples=len(rows))

def task_result(did,phase,candidate,baseline_prediction=None):
    c=context(did,phase);record,arrays=control(did,phase)
    base=arrays['represented_prediction'] if baseline_prediction is None else baseline_prediction
    start=time.monotonic();r=evaluate(did,phase,candidate);pred=np.asarray(r.pop('prediction'))
    change=pred-base
    r.update(seconds=time.monotonic()-start,support_samples=len(c['idx']),support_prediction_change_rmse=float(np.sqrt(np.mean(change**2))),
             support_prediction_change_max=float(abs(change).max()),
             support_class_flips=int((pred.argmax(1)!=base.argmax(1)).sum()) if did=='D24' else None)
    return r,pred

def check_frozen():
    p=read(CFG/'protocol.json')
    for path,digest in p['frozen_files'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen input or implementation changed: '+path)
    return p

def prepare():
    if (CFG/'protocol.json').exists():check_frozen();print('REUSE_FROZEN');return
    assert read(cover.DATA/'metadata.json')['optimizer']['converged']
    medical_fit()
    for did in ['D24','D08','D17']:
        for phase in PHASES:
            p=OUT/'controls'/did/phase
            if (p/'record.json').exists():
                assert sha(p/'arrays.npz')==read(p/'record.json')['arrays_sha256']
                print('CONTROL_REUSED',did,phase,flush=True);continue
            c=context(did,phase);original=evaluate(did,phase,c['raw']);represented=evaluate(did,phase,c['represented'])
            processed=c['rep'].decode(precision2(c,c['x']))
            processed_task=evaluate(did,phase,processed)
            p=OUT/'controls'/did/phase;p.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p/'arrays.npz',indices=c['idx'],negative_indices=c['neg'],represented=c['represented'],
                                original_prediction=original.pop('prediction'),represented_prediction=represented.pop('prediction'),
                                processed_clean=processed,processed_prediction=processed_task.pop('prediction'))
            write(p/'record.json',dict(original_task=original,represented_task=represented,processed_task=processed_task,
                support_samples=len(c['idx']),representation=c['rep'].to_dict(),
                field_budget_ticks=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10)),
                arrays_sha256=sha(p/'arrays.npz')))
            print('CONTROL',did,phase,len(c['idx']),flush=True)
    files=[Path(__file__),Path(cover.__file__),ROOT/'tests/test_classic_numeric_v1.py',
           ROOT/'configs/rp1/numerical_scope_v3/method_scope.json',OUT/'training/D24/Medical-CP/fit.json']
    files+=list((ROOT/'src/watermark').rglob('*.py'))
    files+=[ROOT/'scripts/rp1'/n for n in ['domain_expansion_v5.py','literature_comparison_v9.py','legacy_uniform_v4.py','scientific_expansion_v3.py']]
    for did in ['D24','D08','D17']:
        files += [p for p in directory(did).iterdir() if p.suffix in ['.npz','.json']]
    files+=list((OUT/'controls').rglob('*.json'))+list((OUT/'controls').rglob('*.npz'))
    write(CFG/'protocol.json',dict(version='covertype-classic-v1',date='2026-10-23',panel=PANEL,component_profiles=DIAGNOSTIC,
        zero_panel=ZERO_PANEL,incompatible=INCOMPATIBLE,repeats=REPEATS,null_families=NULLS,
        zero_wrong_keys=9,zero_processing_robustness=False,support='up to512 rows with equally sized disjoint other-data controls; same support across methods; data source is full CoverType but watermarking is sampled',
        engineering_budget='min(10ticks,floor(0.01 training SD / quantum)); integer and physical bounds; not a user utility tolerance',
        threshold='strictly greater than all calibration null scores, including unmarked and different content under same IDs; fixed for validation and precision processing',
        statistical_scope='conditional pseudorandom wrong-key/message families, one data split; no population FPR or cross-region claim',
        processing='one 2-quantum rounding operation, no reembedding; paired processed-clean control; no zero-watermark robustness sweep',
        identities={classic.LI:'T-scheme core from authors CCS2003 section2; associated Li2005 fingerprint family, not complete 2005 reproduction',VARIANT:'CCS2003 M virtual-key component configuration; not counted as a new independent baseline',classic.BC:'declared signed-int64 feature encoding; original bit serialization unspecified',classic.DCT:'DCT sign/group mechanism with stable-ID ordering and external frozen registry'},
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in files}))

def run_one(did,name,phase,repeat):
    path=OUT/'execution'/did/name/phase/f'r{repeat}';dest=path/'record.json'
    if dest.exists():return read(dest)
    start=time.monotonic();c=context(did,phase);rep=c['rep'];x=c['x'];method=instance(name,did,phase)
    key=seed(did,phase,repeat,'key');payload=seed(did,phase,repeat,'payload')[:max(1,method.information_bits//8)]
    t=time.monotonic();proposal,side,diag=method.embed(x,key,payload);embed_seconds=time.monotonic()-t
    projected=rep.project(proposal,x,10);candidate=rep.decode(projected).astype(c['raw'].dtype)
    path.mkdir(parents=True,exist_ok=True);np.savez_compressed(path/'candidate.npz',indices=c['idx'],values=candidate);write(path/'side.json',side)
    candidate=np.load(path/'candidate.npz',allow_pickle=False)['values'];side=read(path/'side.json');y=rep.encode(candidate)
    other=rep.encode(c['a']['values'][c['neg']]);t=time.monotonic()
    positive=detect(method,x,y,side,key,payload);unmarked=detect(method,x,x,side,key,payload);different=detect(method,x,other,side,key,payload)
    detect_seconds=time.monotonic()-t;trials=[]
    for k in range(NULLS[phase]):
        wrongkey=seed(did,phase,repeat,'wrong-key',k)
        wrongpayload=seed(did,phase,repeat,'wrong-payload',k)[:len(payload)] if name=='SelfID' else payload
        scores=[detect(method,x,xx,side,wrongkey,wrongpayload)['score'] for xx in [x,y]]
        item=dict(family=k,unmarked_score=scores[0],marked_score=scores[1])
        if method.information_bits and name!='SelfID' and 'bits' in positive:
            alternative=np.unpackbits(np.frombuffer(seed(did,phase,repeat,'wrong-recipient',k)[:len(payload)],np.uint8))
            item['wrong_recipient_score']=float(np.mean(np.asarray(positive['bits'])==alternative))
            scores.append(item['wrong_recipient_score'])
        item['score']=max(scores);trials.append(item)
    task,pred=task_result(did,phase,candidate);np.savez_compressed(path/'task_prediction.npz',indices=c['idx'],prediction=pred)
    bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));diff=y-x;ints=c['ints']
    capability=getattr(method,'capability',dict(identity=name+'-v8',original_access=False,secret_key=name!='SelfID'))
    rec=dict(dataset=did,method=name,phase=phase,repeat=repeat,status='evaluated_including_failures',
        key_hex=key.hex(),payload_hex=payload.hex(),information_bits=method.information_bits,capability=capability,
        method_parameters=getattr(method,'p',dict(profile='literature-v8')),positive=positive,unmarked=unmarked,other_data=different,
        null_kind='alternative_public_message' if name=='SelfID' else 'wrong_key',null_trials=trials,diagnostics=diag,
        embed_seconds=embed_seconds,detection_three_inputs_seconds=detect_seconds,task=task,side_bytes=(path/'side.json').stat().st_size,
        support_samples=len(x),support_cells=x.size,field_constraints_pass=bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all() and (not ints or np.array_equal(candidate[:,ints],np.rint(candidate[:,ints])))),
        budget_pass=bool((abs(diff)<=bound+1e-9).all()),changed_cells=int((candidate!=c['represented']).sum()),
        changed_input_samples=int(np.any(candidate!=c['represented'],axis=1).sum()),
        projection_changed_cells=int((projected!=proposal).sum()),max_tick_change=float(abs(diff).max()),
        watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-c['represented'])/np.where(rep.std>0,rep.std,1))**2))),
        protocol_sha256=sha(CFG/'protocol.json'))
    if phase=='validation':
        cal=[read(OUT/'execution'/did/name/'calibration'/f'r{r}'/'record.json') for r in range(3)]
        threshold=float(np.nextafter(max(v for r in cal for v in [r['unmarked']['score'],r['other_data']['score']]+[n['score'] for n in r['null_trials']]),np.inf))
        false=sum(r['score']>=threshold for r in trials);upper=upper_binomial(false,len(trials))
        rec['validation']=dict(threshold=threshold,positive_accepted=bool(positive['score']>=threshold),
            unmarked_accepted=bool(unmarked['score']>=threshold),other_data_accepted=bool(different['score']>=threshold),
            wrong_family_false_count=false,wrong_family_count=len(trials),conditional_upper95=upper,
            detection_checks_pass=bool(positive['score']>=threshold and unmarked['score']<threshold and different['score']<threshold and upper<=.05))
        pr=precision2(c,y);processed=rep.decode(pr)
        cr,arrays=control(did,phase);px=rep.encode(arrays['processed_clean'])
        pos=detect(method,px,pr,side,key,payload);null=detect(method,px,px,side,key,payload)
        pt,pp=task_result(did,phase,processed,arrays['processed_prediction'])
        np.savez_compressed(path/'precision2.npz',values=processed,prediction=pp)
        rec['precision2']=dict(positive=pos,processed_unmarked=null,threshold=threshold,
            positive_accepted=bool(pos['score']>=threshold),processed_unmarked_accepted=bool(null['score']>=threshold),
            task=pt,processed_clean_task=cr['processed_task'],no_reembedding=True,
            scope='fixed clean-calibrated threshold; processed wrong-key FPR not newly estimated')
    rec['seconds']=time.monotonic()-start;rec['artifacts']={p.name:sha(p) for p in path.iterdir() if p.name!='record.json'}
    write(dest,rec);return rec

def run_combo(pair):
    did,name=pair
    try:
        for phase,count in REPEATS.items():
            for r in range(count):run_one(did,name,phase,r)
        return dict(dataset=did,method=name,status='complete')
    except Exception as e:
        rec=dict(dataset=did,method=name,status='incompatible' if isinstance(e,Incompatible) else 'execution_error',reason=str(e),traceback=traceback.format_exc())
        write(OUT/'errors'/did/(name+'.json'),rec);return rec

def zero_register(name,x,ids,key,columns,rep,payload):
    if name in [classic.BC,classic.DCT]:return classic.register(name,x,ids,key,columns,rep.quantum)
    if name in [z2.KH,z2.CX]:return z2.register(name,x,ids,key,'benchmark-owner','2026-10-23T00:00:00Z',columns,payload)
    return z1.register(name,x,ids,key,'benchmark-owner','2026-10-23T00:00:00Z')

def zero_verify(name,x,ids,key,cert,expected,columns,payload):
    if name in [classic.BC,classic.DCT]:return classic.verify(x,ids,key,cert,expected,columns)
    if name in [z2.KH,z2.CX]:return z2.verify(x,ids,key,cert,expected,columns,payload)
    r=z1.verify(x,ids,key,cert,expected);r['score']=r['match_fraction'];return r

def zero_combo(pair):
    did,name=pair
    for phase in ['calibration','validation']:
        c=context(did,phase);x=c['raw'];ids=c['ids'];columns=c['names'];other=c['a']['values'][c['neg']]
        for r in range(3):
            p=OUT/'zero'/did/name/phase/f'r{r}'
            if (p/'record.json').exists():continue
            start=time.monotonic();key=seed('zero',did,phase,r);payload=np.unpackbits(np.frombuffer(seed('zero-message',did,phase,r)[:4],np.uint8))
            original_hash=z1.content_hash(x,ids);t=time.monotonic()
            cert=zero_register(name,x,ids,key,columns,c['rep'],payload);registration_seconds=time.monotonic()-t
            expected=cert['certificate_sha256'];write(p/'certificate.json',cert);write(p/'registry.json',dict(expected_hash=expected))
            cert=read(p/'certificate.json');t=time.monotonic();self_check=zero_verify(name,x,ids,key,cert,expected,columns,payload);self_seconds=time.monotonic()-t
            altered=x.copy();j=int(np.flatnonzero(np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum))>0)[0]);altered[0,j]+=c['rep'].quantum[j]
            collision=(z1.transpose_collision(x,ids,key) if name=='Camara2014-adapted' else x*2 if name in [classic.BC,classic.DCT] else x[:,::-1] if name==z2.KH else other)
            cases=[('same_data',x,self_check),('different_values_same_ids',other,None),('one_cell_change',altered,None),('feature_collision_diagnostic',collision,None)]
            outcomes=[]
            for label,values,result in cases:
                result=result or zero_verify(name,values,ids,key,cert,expected,columns,payload)
                outcomes.append(dict(case=label,content_changed=z1.content_hash(values,ids)!=original_hash,**result))
            for k in range(9):
                result=zero_verify(name,x,ids,seed('zero-wrong-key',did,phase,r,k),cert,expected,columns,payload)
                outcomes.append(dict(case='wrong_key',family=k,content_changed=False,**result))
            forged=dict(cert,owner='forged-owner')
            outcomes.append(dict(case='certificate_tampering',**zero_verify(name,x,ids,key,forged,expected,columns,payload)))
            assert z1.content_hash(x,ids)==original_hash
            rec=dict(dataset=did,method=name,phase=phase,repeat=r,status='evaluated_including_failures',key_hex=key.hex(),
                payload_bits=payload.tolist(),embedded_message_bits=0,external_message_bits=32 if name==z2.CX else 0,
                modified_cells=0,records=len(x),columns=len(columns),outcomes=outcomes,
                registration_seconds=registration_seconds,self_verification_seconds=self_seconds,certificate_bytes=(p/'certificate.json').stat().st_size,
                protocol_sha256=sha(CFG/'protocol.json'),data_hash=original_hash,seconds=time.monotonic()-start,
                task_policy='original input unchanged; reuse shared original task control, no retraining or robustness sweep',
                detection_policy='exact feature equality; Cui score additionally subjected to calibration-null separation; nine wrong-key trials are diagnostics only, not low-FPR evidence',
                artifacts={f.name:sha(f) for f in p.iterdir()})
            if phase=='validation' and name==z2.CX:
                cal=[read(OUT/'zero'/did/name/'calibration'/f'r{k}'/'record.json') for k in range(3)]
                threshold=float(np.nextafter(max(o['score'] for rr in cal for o in rr['outcomes'] if o['case'] in ['different_values_same_ids','wrong_key']),np.inf))
                rec['calibrated_threshold']=threshold;rec['calibrated_positive_accepted']=bool(self_check['score']>=threshold)
            write(p/'record.json',rec)
    return dict(dataset=did,method=name,status='complete')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','development','run','zero']);parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    if args.action=='prepare':prepare();return
    check_frozen()
    pairs=ZERO_PANEL+[(d,'CanonicalHash') for d in ['D24','D08','D17']] if args.action=='zero' else PANEL+DIAGNOSTIC
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(zero_combo,p) if args.action=='zero' else pool.submit(run_one,*p,'development',0) if args.action=='development' else pool.submit(run_combo,p) for p in pairs]
        for f in as_completed(futures):
            r=f.result();print(json.dumps({k:r[k] for k in ['dataset','method','status','reason'] if k in r}),flush=True)

if __name__=='__main__':main()
