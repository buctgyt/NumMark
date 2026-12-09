"""Fixed-input parameter curves and a normal-only Hydraulic anomaly task.

Historical artifacts are read-only. Only six changed parameter profiles embed.
All subsequent task metrics and robustness evaluation reuse saved candidates.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as util
from scripts.rp1 import scientific_expansion_v3 as sci, image_payload_v2 as im2, image_payload_v3 as im3
from watermark.benchmark.parameter_tradeoff_v1 import ParameterizedDCT, atbam, with_ak_gamma
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials, freeze_threshold, summarize_validation

OUT=ROOT/'results/rp1_parameter_anomaly_v1'
REPORT=ROOT/'reports/rp1_parameter_anomaly_v1'
CFG=ROOT/'configs/rp1/parameter_anomaly_v1/protocol.json'
DESIGN=ROOT/'configs/rp1/evaluation_revision_v1/minimal_parameter_design.json'
DATA=ROOT/'data/derived/numerical_expansion_v1/hydraulic/prepared.npz'
read,write,sha,rel,csvwrite=util.read,util.write,util.sha,util.rel,util.csvwrite


def fp(a):
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()


@lru_cache(None)
def profiles():
    return read(DESIGN)['profiles']


def tag(p): return p['method']+'/'+str(p['value'])


def record_path(p,phase,r):
    if p['status']=='reuse_existing':
        return ROOT/p['validation_source_records'][r if phase!='development' else 0].replace('/validation/', '/'+phase+'/')
    return OUT/'parameters'/p['method']/str(p['value'])/phase/f'r{r}'/'record.json'


def context(p,phase):
    if p['method'] in ('AK','QIM'):
        a,m,rep,fit,idx,raw,ticks,represented,x,seq,ids,times,ints,lo,hi=sci.context('D15',phase)
        return dict(a=a,m=m,rep=rep,fit=fit,idx=idx,raw=raw,ticks=ticks,represented=represented,x=x,
            seq=seq,ids=ids,times=times,ints=ints,lo=lo,hi=hi)
    return im2.context('D15',phase)


def instance(p,c,phase,ids=None):
    name=p['method']; v=p['value']; ids=c['ids'] if ids is None else ids
    if name in ('AK','QIM'):
        m=sci.make_method(name,c['x'],ids,c['a']['field_names'],'D15/v3/'+phase,c['fit'],c['m'],
            budget_ticks=v if name=='QIM' else 10,sequence_length=c['seq'],sample_index=c['times'])
        return with_ak_gamma(m,v) if name=='AK' else m
    if name=='ATBaM-adapted': return atbam(ids,v,c['fixed_column'])
    return ParameterizedDCT(ids,average_group_size=v,budget=c['budget'],
        lower=np.ceil(c['lo']/c['rep'].quantum),upper=np.floor(c['hi']/c['rep'].quantum),tick_scales=c['rep'].std/c['rep'].quantum)


def credentials(p,phase,r):
    if p['method'] in ('AK','QIM'):
        root=hashlib.sha256(b'rp1-scientific-expansion-v3').digest();label=f'D15/{phase}/r{r}'
        return root,label,hashlib.sha256(root+label.encode()+b'/key').digest(),hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    return None,None,im2.seed('D15',phase,r,'key'),im2.seed('D15',phase,r,'payload')[:8]


def prepare():
    if CFG.exists(): return lock()
    files={}
    def include(path):
        path=Path(path); files[rel(path)]=sha(path)
    for path in [DESIGN,DATA,DATA.parent/'model.npz',DATA.parent/'metadata.json',
                 util.INDEX,ROOT/'reports/rp1_evaluation_revision_v1/scientific_use_extension.csv']:
        include(path)
    for p in profiles():
        for phase,n in [('development',1),('calibration',3),('validation',3)]:
            c=context(p,phase)
            for r in range(n):
                source=ROOT/p['anchor_records'][r if phase!='development' else 0].replace('/validation/','/'+phase+'/')
                if p['status']=='reuse_existing': source=record_path(p,phase,r)
                for f in source.parent.iterdir():
                    if f.is_file(): include(f)
    rows=[r for r in util.rows(util.INDEX) if r['dataset']=='D15' and r['group']!='zero_watermark' and r['normalized_records']]
    assert len(rows)==31
    for row in rows:
        for p,r,n in util.triples(row):
            for f in (ROOT/p).parent.iterdir():
                if f.is_file(): include(f)
            cp=ROOT/n['control_record']; include(cp)
            include(cp.parent/('arrays.npz' if (cp.parent/'arrays.npz').exists() else 'controls.npz'))
    # Freeze numerical implementations used by the saved and new adapters.
    for path in (ROOT/'src/watermark/benchmark').glob('*.py'): include(path)
    for path in [Path(__file__),Path(sci.__file__),Path(im2.__file__),Path(im3.__file__),
                 ROOT/'tests/test_parameter_tradeoff_v1.py']: include(path)
    write(CFG,dict(version='parameter-anomaly-v1',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        profiles=profiles(),new_profiles=6,new_embeddings=42,validation_new=18,
        parameter_scope='within-method fixed input IDs, keys, message and representation; QIM budget and strength coupled',
        message='AK presence-only0 information bits; others64; QIM coded240, ATBaM/DCT64; density/grouping is not payload-length capacity',
        calibration='changed profiles use same anchor negative families and counts; freeze only from calibration; no validation tuning',
        anomaly=dict(model='mean Euclidean distance to20 nearest clean normal training cycles / sqrt240',
            features='flatten all60 time steps by4 temperature channels; StandardScaler coordinates fitted only on437 training normal cycles',
            normal_target=100,anomaly_targets=[3,20],train_split=0,threshold_split=1,validation_split=3,
            threshold='95th percentile(method=higher) of55 clean normal development scores; alarm strictly score>threshold',
            model_selection='one predeclared deterministic baseline; no hyperparameter search or validation selection',
            baseline_quality='clean AUROC/AP against0.5/prevalence reference, fixed-threshold FPR/recall and score separation; failure retained',
            representation='raw baseline, matched represented control and watermarked input all use same frozen model/threshold',
            scenarios='decision equality and nondegradation of AUROC/AP/recall/FPR are optional strict comparison conditions, not actual-use standards',
            limits='cooler status only; one rig/configuration-separated split; no population FPR guarantee from55 development normals'),
        robustness=dict(dataset='D15',methods=['QIM','ATBaM-adapted'],levels=[30,70],attacks=['delete','update','replace','zero'],
            reuse='exact old sources/controls/thresholds where available; changed profiles reuse masks/donors and saved artifacts',
            negatives='59 conditional families, old per-method credential protocol; thresholds unchanged from unprocessed calibration',
            semantics='hydraulic_attacks_v2 and image_payload_attacks_v3; complete-cycle deletion/replacement; numerical-cell update/zero'),
        sources=files))
    print('FROZEN',len(files),'sources',flush=True)


def lock():
    cfg=read(CFG)
    amendments=read(CFG.parent/'execution_amendments.json') if (CFG.parent/'execution_amendments.json').exists() else []
    for f,h in cfg['sources'].items():
        actual=sha(ROOT/f)
        assert actual==h or any(q['path']==f and q['original_sha256']==h and q['amended_sha256']==actual for q in amendments),f
    return cfg


def new_one(p,phase,r):
    path=record_path(p,phase,r);folder=path.parent
    if path.exists():
        rec=read(path);assert rec['protocol_sha256']==sha(CFG)
        for f,h in rec['artifacts'].items(): assert sha(folder/f)==h
        return rec
    start=time.monotonic();c=context(p,phase);rep=c['rep'];x=c['x'];m=instance(p,c,phase)
    root,label,key,payload=credentials(p,phase,r)
    # Recover the two AK development artifacts saved before the JSON set-type
    # failure, without performing a second embedding. Verify every keyed cell.
    recovered=(folder/'candidate.npz').exists()
    if recovered:
        assert p['method']=='AK' and phase=='development'
        old=util.npload(folder/'candidate.npz');np.testing.assert_array_equal(old['indices'],c['idx'])
        proposal=rep.encode(old['values']).reshape(x.shape);side=read(folder/'side.json')
        cells=list(m._ak_cells(key));expected=x.copy()
        for i,j,bit,b in cells: expected[i,j]=(int(x[i,j]) & ~(1<<bit)) | (b<<bit)
        np.testing.assert_array_equal(proposal,expected)
        diag=dict(selected_records=len(cells),input_representation='training-fitted engineering fixed-point values, not measurement resolution',time_coordinate='sample_index')
        embed_seconds=None
    else:
        t=time.monotonic();proposal,side,diag=m.embed(x,key,payload);embed_seconds=time.monotonic()-t
    candidate=rep.decode(rep.project(proposal.reshape(c['ticks'].shape),c['ticks'],10)).astype(c['raw'].dtype)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'candidate.npz',indices=c['idx'],values=candidate)
    write(folder/'side.json',side)
    candidate=util.npload(folder/'candidate.npz')['values'];side=read(folder/'side.json');y=rep.encode(candidate).reshape(x.shape)
    decoder=detect_case if p['method']=='AK' else im3.detect_case
    t=time.monotonic();positive=decoder(m,x,y,side,key,payload);control=decoder(m,x,x,side,key,payload)
    rec=dict(dataset='D15',method=p['method'],phase=phase,repeat=r,parameter_axis=p['axis'],parameter_value=p['value'],
        parameters=m.p,capability=sci.clean(m.capability),information_bits=m.information_bits,key_hex=key.hex(),payload_hex=payload.hex(),
        positive=positive,unmarked_control=control,diagnostics=diag,support_samples=len(c['idx']),numerical_rows=len(x),
        input_ids_sha256=fp(c['ids']),input_ticks_sha256=fp(x),protocol_sha256=sha(CFG),new_embedding=True,
        side_bytes=(folder/'side.json').stat().st_size,embed_seconds=embed_seconds,recovered_saved_development=recovered,
        **im2.existing.checks(c,candidate,proposal))
    if p['method']=='AK':
        rec['null_trials']=key_trials(m,x,y,side,payload,root,label+'/AK/null',99 if phase=='calibration' else 199) if phase!='development' else []
    else:
        other=rep.encode(c['a']['values'][c['neg']]).reshape(x.shape)
        rec['unmarked']=control;rec['other_data']=decoder(m,x,other,side,key,payload);trials=[]
        for k in range(im2.NULLS[phase]):
            bad=im2.seed('D15',phase,r,'wrong-key',k)
            dd=[decoder(m,x,z,side,bad,payload) for z in (x,y)]
            wrong=np.unpackbits(np.frombuffer(im2.seed('D15',phase,r,'wrong-message',k)[:8],np.uint8))
            trials.append(dict(family=k,unmarked_score=dd[0]['score'],marked_score=dd[1]['score'],
                wrong_message_score=float(np.mean(np.asarray(positive['bits'])==wrong)),
                score=max(dd[0]['score'],dd[1]['score'],float(np.mean(np.asarray(positive['bits'])==wrong))),
                paper_score=max(dd[0]['paper_score'],dd[1]['paper_score'],float(np.mean(np.asarray(positive['paper_bits'])==wrong)))))
        rec['null_trials']=trials
    rec['detection_seconds']=time.monotonic()-t
    t=time.monotonic()
    if p['method']=='AK':
        full=c['a']['values'].copy();full[c['idx']]=candidate;task=sci.evaluate('D15',full,phase)
        pred=task['prediction'];rec['task_metrics']=task['metrics']
    else:
        task,pred=im2.evaluate('D15',phase,candidate);rec['task']=task;rec['task_metrics']=task['metrics']
    rec['task_seconds']=time.monotonic()-t
    np.savez_compressed(folder/'prediction.npz',prediction=pred)
    if phase=='validation':
        cps=[record_path(p,'calibration',j) for j in range(3)];cal=[read(q) for q in cps]
        assert all(q['protocol_sha256']==sha(CFG) for q in cal)
        if p['method']=='AK':rec['detection_validation']=summarize_validation(positive,control,rec['null_trials'],freeze_threshold(cal))
        else:
            rec['validation']=im2.existing.decisions(positive,control,rec['other_data'],rec['null_trials'],im2.existing.threshold_from(cal))
            nt=float(np.nextafter(max(s for q in cal for s in [q['unmarked']['paper_score'],q['other_data']['paper_score']]+[n['paper_score'] for n in q['null_trials']]),np.inf))
            rec['paper_validation']=im2.existing.decisions(dict(positive,score=positive['paper_score']),dict(control,score=control['paper_score']),
                dict(rec['other_data'],score=rec['other_data']['paper_score']),[dict(n,score=n['paper_score']) for n in rec['null_trials']],nt)
        rec['calibration_records']={rel(q):sha(q) for q in cps}
    rec.update(status='evaluated_including_failures',seconds=time.monotonic()-start,
        artifacts={f.name:sha(f) for f in folder.iterdir() if f.name!='record.json'})
    write(path,rec); print(tag(p),phase,r,'score',positive['score'],'seconds',round(rec['seconds'],2),flush=True)
    return rec


def new_profile(p):
    for phase,n in [('development',1),('calibration',3),('validation',3)]:
        for r in range(n):new_one(p,phase,r)
    return tag(p)


def run_parameters(workers):
    lock()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(new_profile,p) for p in profiles() if p['status']!='reuse_existing']
        for f in as_completed(fs):print('PROFILE_DONE',f.result(),flush=True)


def anomaly_metrics(y,s,threshold):
    from scipy.stats import rankdata
    y=np.asarray(y,bool);pred=s>threshold;normal=~y;both=y.any() and normal.any()
    auc=ap=None
    if both:
        # Mann-Whitney AUROC with half credit for ties. AP is the stepwise
        # precision-recall integral at each distinct score, grouping ties.
        npos=int(y.sum());nneg=int(normal.sum());ranks=rankdata(s,method='average')
        auc=float((ranks[y].sum()-npos*(npos+1)/2)/(npos*nneg))
        order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
        end=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
        tp=np.cumsum(yy)[end];recall=tp/npos;precision=tp/(end+1)
        ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
    return dict(n=len(y),normal=int(normal.sum()),anomaly=int(y.sum()),
        auroc=auc,ap=ap,
        fpr=float(pred[normal].mean()) if normal.any() else None,recall=float(pred[y].mean()) if y.any() else None,
        false_positives=int(pred[normal].sum()),false_negatives=int((~pred[y]).sum()),
        score_mean=float(s.mean()),score_min=float(s.min()),score_max=float(s.max()))


def scores(model,x):
    from scipy.spatial.distance import cdist
    z=(np.asarray(x).reshape(len(x),-1)-model['center'])/model['scale']
    distances=cdist(z,model['training_features'],metric='euclidean')
    return np.partition(distances,19,axis=1)[:,:20].mean(1)/np.sqrt(z.shape[1])


def anomaly_baseline():
    lock(); folder=OUT/'anomaly_model';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'record.json').exists():
        rec=read(folder/'record.json');assert rec['protocol_sha256']==sha(CFG)
        assert sha(folder/'model.npz')==rec['model_sha256'];return rec
    a=util.npload(DATA);train=np.flatnonzero((a['split']==0)&a['eligible']&(a['target']==100))
    assert len(train)==437
    x=a['values'][train].reshape(len(train),-1);center=x.mean(0);scale=x.std(0);scale[scale==0]=1
    model=dict(center=center,scale=scale,training_features=(x-center)/scale,training_indices=train)
    np.savez_compressed(folder/'model.npz',**model);model=util.npload(folder/'model.npz')
    dev=np.flatnonzero((a['split']==1)&a['eligible']);ds=scores(model,a['values'][dev]);dn=a['target'][dev]==100
    assert dn.sum()==55
    threshold=float(np.quantile(ds[dn],.95,method='higher'))
    outputs={}; baselines=[]
    for phase,code in [('development',1),('detection_calibration',2),('validation',3)]:
        idx=np.flatnonzero((a['split']==code)&a['eligible']);s=scores(model,a['values'][idx]);y=a['target'][idx]!=100
        outputs[phase+'_indices']=idx;outputs[phase+'_scores']=s;outputs[phase+'_truth']=y
        baselines.append(dict(phase=phase,view='raw',**anomaly_metrics(y,s,threshold),
            no_skill_auroc=.5,no_skill_ap=float(y.mean()),normal_score_q95=float(np.quantile(s[~y],.95)),
            anomaly_score_q05=float(np.quantile(s[y],.05))))
    np.savez_compressed(folder/'baseline_scores.npz',**outputs)
    rec=dict(protocol_sha256=sha(CFG),training_count=len(train),training_normal_only=True,features=x.shape[1],
        k=20,threshold=threshold,threshold_comparison='>',threshold_normal_count=55,
        model_sha256=sha(folder/'model.npz'),baseline_scores_sha256=sha(folder/'baseline_scores.npz'),
        baselines=baselines,validation_used_for_training_or_threshold=False,
        quality='report actual discrimination and fixed threshold behavior; no fitted application acceptance requirement')
    write(folder/'record.json',rec);csvwrite(REPORT/'anomaly_clean_baseline.csv',baselines)
    print('ANOMALY_BASELINE',json.dumps(baselines[-1]),flush=True);return rec


def changes(y,before,after,threshold):
    delta=after-before;b=anomaly_metrics(y,before,threshold);m=anomaly_metrics(y,after,threshold)
    return dict(metrics_before=b,metrics_after=m,
        deltas={k:None if b[k] is None else m[k]-b[k] for k in ('auroc','ap','fpr','recall')},
        decision_changes=int(np.count_nonzero((before>threshold)!=(after>threshold))),
        score_identical=bool(np.array_equal(before,after)),score_delta_mean=float(delta.mean()),
        score_delta_rmse=float(np.sqrt(np.mean(delta**2))),score_delta_abs_p50=float(np.quantile(abs(delta),.5)),
        score_delta_abs_p95=float(np.quantile(abs(delta),.95)),score_delta_abs_max=float(abs(delta).max()))


def anomaly_evaluate(include_parameters=False):
    baseline=anomaly_baseline();a=util.npload(DATA);model=util.npload(OUT/'anomaly_model/model.npz');threshold=baseline['threshold']
    arrays=util.npload(OUT/'anomaly_model/baseline_scores.npz');idx=arrays['validation_indices'];raw=arrays['validation_scores'];truth=arrays['validation_truth']
    rep=sci.training('D15')[0];entries=[]
    for row in util.rows(util.INDEX):
        if row['dataset']=='D15' and row['group']!='zero_watermark' and row['normalized_records']:
            entries += [dict(method=row['method'],profile='current',record=p) for p in json.loads(row['records'])]
    if include_parameters:
        entries += [dict(method=p['method'],profile=tag(p),record=rel(record_path(p,'validation',r))) for p in profiles() for r in range(3)]
    cache={};records=[]
    for e in entries:
        source=ROOT/e['record'];r=read(source);arr=util.npload(source.parent/'candidate.npz',r)
        positions=np.searchsorted(idx,arr['indices']);np.testing.assert_array_equal(idx[positions],arr['indices'])
        support=arr['indices'];chash=sha(source.parent/'candidate.npz');key=(fp(support),fp(arr['values']))
        if key not in cache:
            control=raw.copy();marked=raw.copy()
            represented=rep.decode(rep.encode(a['values'][support])).astype(a['values'].dtype)
            control[positions]=scores(model,represented);marked[positions]=scores(model,arr['values'])
            cache[key]=(control,marked)
        control,marked=cache[key]
        dest=OUT/'anomaly'/e['method']/('current' if e['profile']=='current' else str(r.get('parameter_value',e['profile'].split('/')[-1])))/f'r{r["repeat"]}'
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'scores.npz',indices=idx,truth=truth,raw=raw,represented=control,watermarked=marked,support_positions=positions)
        result=dict(**e,repeat=r['repeat'],source_sha256=sha(source),candidate_sha256=chash,protocol_sha256=sha(CFG),
            model_sha256=baseline['model_sha256'],threshold=threshold,support_samples=len(support),
            normal_in_support=int((~truth[positions]).sum()),anomaly_in_support=int(truth[positions].sum()),
            full=changes(truth,control,marked,threshold),affected=changes(truth[positions],control[positions],marked[positions],threshold),
            representation=changes(truth,raw,control,threshold),total=changes(truth,raw,marked,threshold),
            limitation='no modified-normal FPR evidence' if truth[positions].all() else 'same rig and tested conditions only',
            scores_sha256=sha(dest/'scores.npz'),new_embedding=False)
        write(dest/'record.json',result);records.append(result)
    write(OUT/'anomaly_results.json',records)
    print('ANOMALY_EVALUATED',len(records),'unique candidates',len(cache),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','parameters','baseline','anomaly']);p.add_argument('--workers',type=int,default=4);p.add_argument('--include-parameters',action='store_true');args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='parameters':run_parameters(args.workers)
    elif args.action=='baseline':anomaly_baseline()
    else:anomaly_evaluate(args.include_parameters)
