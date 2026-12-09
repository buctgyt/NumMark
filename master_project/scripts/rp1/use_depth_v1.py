"""Continuous flow events, mixed-support anomaly checks and paired re-clustering.

Historical artifacts are read-only. Freeze prepare outputs before any embedding.
"""
from pathlib import Path
from functools import lru_cache
import argparse, hashlib, json, sys, time, warnings
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u, scientific_expansion_v3 as sci
from scripts.rp1 import zero_cluster_v1 as clu, parameter_anomaly_v1 as ano
from scripts.rp1 import image_payload_v2 as im2, image_payload_v3 as im3
from watermark.benchmark.parameter_tradeoff_v1 import ParameterizedDCT, atbam
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
OUT=ROOT/'results/rp1_use_depth_v1';REPORT=ROOT/'reports/rp1_use_depth_v1'
CFG=ROOT/'configs/rp1/use_depth_v1/protocol.json'
INDEX=ROOT/'reports/rp1_relational_query_v1/use_impact_main_table.csv'
CAM_RAW=ROOT/'data/raw/scientific_expansion_v3/camels'
HYD_METHODS=['ATBaM-adapted','DCT2010-relational-adapted','Gort2017-adapted']
CAM_METHODS=['AK','QIM','NSHGW']

def seed(*parts):return hashlib.sha256(json.dumps(('use-depth-v1',*parts)).encode()).digest()

def daily(r):
    f=CAM_RAW/'members'/r['forcing'];g=CAM_RAW/'members'/r['streamflow']
    u.evidence(f);u.evidence(g)
    area=float(f.read_text().splitlines()[2]);a=np.loadtxt(f,skiprows=4);b=np.loadtxt(g,dtype=str)
    dates=lambda v:np.array(['%04d-%02d-%02d'%tuple(map(int,row)) for row in v],dtype='datetime64[D]')
    d=dates(a[:,:3]);bd=dates(b[:,1:4]);lookup={dd:(float(q),flag) for dd,q,flag in zip(bd,b[:,4],b[:,5])}
    q=np.array([lookup.get(dd,(np.nan,''))[0] for dd in d])*0.028316846592*86400*1000/area
    flags=np.array([lookup.get(dd,(0,''))[1] for dd in d]);x=np.c_[a[:,[5,6,8,9,10]],q]
    valid=np.isfinite(x).all(1)&(x[:,[0,1,4,5]]>=0).all(1)&(x[:,3]<=x[:,2])
    return d,x,valid,flags,area

def prepare():
    assert not CFG.exists(),'Already frozen'
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    manifest=u.read(CAM_RAW/'source_manifest.json');checks=[];selected=[]
    periods={'calibration':('2005-01-01','2010-01-01'),'validation':('2010-01-01','2015-01-01')}
    for r in manifest['selected_basins']:
        dates,x,valid,flags,area=daily(r);training=(dates<np.datetime64('2000-01-01'))&valid
        per={}
        for phase,(start,end) in periods.items():
            ix=np.flatnonzero((dates>=np.datetime64(start))&(dates<np.datetime64(end)))
            expected=np.arange(np.datetime64(start),np.datetime64(end))
            per[phase]=dict(days=len(ix),valid_days=int(valid[ix].sum()),consecutive=bool(np.array_equal(dates[ix],expected)),
                flags=dict(zip(*[v.tolist() for v in np.unique(flags[ix],return_counts=True)])))
        ok=training.sum()>365 and all(v['consecutive'] and v['valid_days']==v['days'] for v in per.values())
        checks.append(dict(station=r['station_id'],periods=per,ready=ok,training_days=int(training.sum())))
        if ok and len(selected)<3:
            station=r['station_id'];threshold=float(np.quantile(x[training,5],.95,method='linear'))
            selected.append(dict(station=station,threshold_mm_day=threshold,area_m2=area,training_days=int(training.sum())))
            for phase,(start,end) in periods.items():
                ix=np.flatnonzero((dates>=np.datetime64(start))&(dates<np.datetime64(end)))
                p=OUT/'inputs/camels'/station/f'{phase}.npz';p.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p,values=x[ix],dates=dates[ix],flags=flags[ix],ids=np.array([station+'/'+str(d) for d in dates[ix]]))
                u.evidence(p)
    u.write(REPORT/'camels_precheck.json',dict(checks=checks,selected=selected,selection='first three existing manifest basins with complete valid daily records in both intervals; no event/watermark outcome selection',input_overlap='same source/time range as earlier windows, new contiguous view; not independent-data confirmation'))
    assert len(selected)==3,'Fewer than three complete basins; retain precheck, reconsider input plan'
    a,_=sci.load('D15');hyd={}
    for phase,code in [('calibration',2),('validation',3)]:
        available=np.flatnonzero((a['split']==code)&a['eligible']);norm=available[a['target'][available]==100];bad=available[a['target'][available]!=100]
        n=min(32,len(norm));ix=np.sort(np.r_[norm[:n],bad[:64-n]])
        remaining=np.setdiff1d(available,ix)
        assert len(ix)==64 and len(remaining)>=1
        # Negative content uses distinct eligible original cycles, deterministically
        # tiled if fewer than64 remain. It is a content diagnostic, not64 IID trials.
        donor=np.resize(remaining,64)
        hyd[phase]=dict(indices=ix.tolist(),donor_indices=donor.tolist(),normal=int(n),anomaly=int(64-n))
    oldclu=u.read(clu.CFG);jobs=oldclu['cluster_jobs'];assert len(jobs)==78
    for j in jobs:
        for p in [ROOT/j['record'],ROOT/j['normalized_record'],ROOT/j['control']]:u.evidence(p)
        u.evidence((ROOT/j['record']).parent/'candidate.npz');u.control(ROOT/j['control'])
    for did in ('D15','D19','D21'):
        for name in ('prepared.npz','metadata.json'):
            u.evidence(u.directory(did)/name)
    for p in [ano.OUT/'anomaly_model/model.npz',ano.OUT/'anomaly_model/record.json',clu.OUT/'cluster_model/model.npz',INDEX,
              ROOT/'reports/rp1_relational_query_v1/applicability_main_table.csv',Path(__file__)]:u.evidence(p)
    for p in (ROOT/'src/watermark/benchmark').glob('*.py'):u.evidence(p)
    u.write(CFG,dict(version='use-depth-v1',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        sources=u.SOURCES.copy(),camels=selected,camels_methods=CAM_METHODS,hydraulic=hyd,hydraulic_methods=HYD_METHODS,cluster_jobs=jobs,
        embedding=dict(repeats=3,phases=['calibration','validation'],budget_ticks=10,negative_families=dict(calibration=39,validation=59),
            new_embeddings=72,camels=54,hydraulic=18,representation='reuse original training-fitted per-field fixed point and1%SD cap',
            calibration='new-input watermark thresholds only; frozen existing task model/threshold; no tuning on validation',
            negatives='wrong-key clean/marked plus wrong payload if available; distinct eligible same-phase content for Hydraulic; calibration includes correct-key clean'),
        events=dict(definition='strict Q>per-basin training1980-1999 Q95, consecutive daily run, no minimum duration or gap merging',
            no_flood_truth=True,boundaries='first/last active run is censored and flagged; no claim of full outside-period duration',
            metrics='membership, new/lost/merged/split events, matched onset/end/duration/peak/cumulative flow and threshold excess',
            threshold_role='explicit benchmark scenario, not application acceptance standard',watermark_fields='all six numerical fields; flow task reads field5'),
        recluster=dict(input='120 existing validation samples; transductive refit, not held-out predictive validation',
            preprocessing='reuse clean training-fitted512-feature scaling',k=5,seeds=[4101,4102,4103,4104,4105],
            initialization='paired sample indices from deterministic uniform draws; same indices in raw/represented/marked',
            iterations=200,selection='minimum within-view SSE over five starts; no labels or agreement used for selection',
            views='raw,represented,watermarked; all five paired starts retained, selected fits also compared',
            assignment='Hungarian aligned labels; ARI/NMI label invariant',scope='full120 and actual modified input support; unchanged rows may change group after refit'),
        limits=['three credentials are not independent data samples','CAMELS not independent from old window source','no new zero watermark robustness','DEM precheck only']))
    print('FROZEN',len(u.SOURCES),'sources; CAMELS',selected,'HYD',hyd,flush=True)

def lock():
    cfg=u.read(CFG)
    amendments=u.read(CFG.parent/'execution_amendments.json') if (CFG.parent/'execution_amendments.json').exists() else []
    for p,h in cfg['sources'].items():
        actual=u.sha(ROOT/p)
        assert actual==h or any(v['path']==p and v['original_sha256']==h and v['amended_sha256']==actual for v in amendments),p
    return cfg

@lru_cache(None)
def context(kind,station,phase):
    if kind=='camels':
        a,m=sci.load('D19');rep,fit,ints,lo,hi=sci.training('D19');inp=u.npload(OUT/'inputs/camels'/station/f'{phase}.npz');raw=inp['values'];ids=inp['ids'];idx=np.arange(len(raw));seq=None
    else:
        a,m=sci.load('D15');rep,fit,ints,lo,hi=sci.training('D15');idx=np.array(u.read(CFG)['hydraulic'][phase]['indices']);raw=a['values'][idx];ids=im2.existing.mapping_ids(a,'D15',idx,raw.shape);seq=60
    ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype);x=ticks.reshape(-1,raw.shape[-1])
    return dict(a=a,m=m,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,idx=idx,raw=raw,ids=ids,seq=seq,ticks=ticks,x=x,represented=represented,
        budget=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10)),fixed_column=0)

def method(kind,name,c,phase):
    if kind=='camels':return sci.make_method(name,c['x'],c['ids'],c['a']['field_names'],'D19/continuous/'+phase,c['fit'],c['m'],budget_ticks=10,sample_index=np.arange(len(c['x'])))
    if name==HYD_METHODS[0]:return atbam(c['ids'],1,c['fixed_column'])
    if name==HYD_METHODS[1]:return ParameterizedDCT(c['ids'],average_group_size=16,budget=c['budget'],lower=np.ceil(c['lo']/c['rep'].quantum),upper=np.floor(c['hi']/c['rep'].quantum),tick_scales=c['rep'].std/c['rep'].quantum)
    return im3.instance(name,c)

def event_catalog(q,threshold):
    active=q>threshold;edges=np.diff(np.r_[False,active,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    return [dict(start=int(s),end=int(e-1),duration=int(e-s),peak=float(q[s:e].max()),peak_day=int(s+np.argmax(q[s:e])),
        cumulative_mm=float(q[s:e].sum()),excess_mm=float((q[s:e]-threshold).sum()),censored=bool(s==0 or e==len(q))) for s,e in zip(starts,ends)]

def event_compare(before,after,threshold):
    a=event_catalog(before,threshold);b=event_catalog(after,threshold)
    overlap=np.array([[max(i['start'],j['start'])<=min(i['end'],j['end']) for j in b] for i in a],bool).reshape(len(a),len(b))
    ac=overlap.sum(1);bc=overlap.sum(0);pairs=[]
    for i in np.flatnonzero(ac==1):
        j=int(np.flatnonzero(overlap[i])[0])
        if bc[j]==1:
            pairs.append(dict(before=i,after=j,censored=a[i]['censored'] or b[j]['censored'],
                **{k+'_delta':b[j][k]-a[i][k] for k in ('start','end','duration','peak','peak_day','cumulative_mm','excess_mm')}))
    metrics=dict(before_events=len(a),after_events=len(b),membership_changed=int(np.count_nonzero((before>threshold)!=(after>threshold))),
        disappeared=int((ac==0).sum()),new=int((bc==0).sum()),splits=int((ac>1).sum()),merges=int((bc>1).sum()),matched=len(pairs),
        one_to_one_boundary_changed=sum(p['start_delta']!=0 or p['end_delta']!=0 for p in pairs),
        censored_before=sum(v['censored'] for v in a),censored_after=sum(v['censored'] for v in b),
        flow_rmse=float(np.sqrt(np.mean((after-before)**2))),flow_abs_max=float(abs(after-before).max()),
        all_days_cumulative_delta_mm=float((after-before).sum()))
    for k in ('start','end','duration','peak','peak_day','cumulative_mm','excess_mm'):
        vals=[abs(p[k+'_delta']) for p in pairs if not p['censored']]
        metrics[k+'_matched_uncensored_mae']=float(np.mean(vals)) if vals else None
    return dict(metrics=metrics,pairs=pairs,before=a,after=b)

def output_path(kind,station,name,phase,r):return OUT/'embedding'/kind/station/name/phase/f'r{r}'

def embed_one(cfg,kind,station,name,phase,r):
    dest=output_path(kind,station,name,phase,r);dest.mkdir(parents=True,exist_ok=True);rp=dest/'record.json'
    if rp.exists():
        rec=u.read(rp);assert rec['protocol_sha256']==u.sha(CFG)
        for f,h in rec['artifacts'].items():assert u.sha(dest/f)==h
        return rec
    t=time.monotonic();c=context(kind,station,phase);m=method(kind,name,c,phase);rep=c['rep'];x=c['x'];key=seed(kind,station,phase,r,'key');payload=seed(kind,station,phase,r,'payload')[:8]
    # Resume detector/scoring errors without generating a second watermark.
    recovered=(dest/'candidate.npz').exists()
    if not recovered:
        proposed,side,diag=m.embed(x,key,payload);projected=rep.project(proposed.reshape(c['ticks'].shape),c['ticks'],10)
        np.savez_compressed(dest/'candidate.npz',indices=c['idx'],values=rep.decode(projected).astype(c['raw'].dtype))
        u.write(dest/'side.json',side);u.write(dest/'embedding.json',dict(diagnostics=diag,key_hex=key.hex(),payload_hex=payload.hex(),protocol_sha256=u.sha(CFG)))
    else:assert u.read(dest/'embedding.json')['protocol_sha256']==u.sha(CFG)
    candidate=u.npload(dest/'candidate.npz')['values'];side=u.read(dest/'side.json');y=rep.encode(candidate).reshape(x.shape)
    decode=detect_case if kind=='camels' else im3.detect_case
    positive=decode(m,x,y,side,key,payload);control=decode(m,x,x,side,key,payload)
    trials=key_trials(m,x,y,side,payload,seed('negatives'),f'{kind}/{station}/{name}/{phase}/{r}',cfg['embedding']['negative_families'][phase])
    # Fold a wrong claimed message into each marked-input credential family.
    for trial in trials:
        if trial['input']=='marked' and m.information_bits:
            wrong=seed(kind,station,name,phase,r,'wrong-message',trial['family'])[:8]
            d=decode(m,x,y,side,key,wrong);trial['wrong_message_score']=d['score']
            if d['score']>trial['score']:trial.update(score=d['score'],claim_valid=d['claim_valid'])
    extra=None
    if kind=='hydraulic':
        donor=np.array(cfg['hydraulic'][phase]['donor_indices']);other=rep.encode(c['a']['values'][donor]).reshape(x.shape)
        extra=decode(m,x,other,side,key,payload)
    rec=dict(kind=kind,station=station,method=name,phase=phase,repeat=r,protocol_sha256=u.sha(CFG),positive=positive,unmarked_control=control,null_trials=trials,
        other_content=extra,key_hex=key.hex(),payload_hex=payload.hex(),parameters=m.p,capability=m.capability,information_bits=m.information_bits,
        side_bytes=(dest/'side.json').stat().st_size,support_samples=len(c['idx']),numerical_rows=len(x),
        scalar_modified_fraction=float(np.mean(candidate!=c['represented'])),modified_records=int(np.any(candidate!=c['represented'],axis=tuple(range(1,candidate.ndim))).sum()),
        normalized_rmse=float(np.sqrt(np.mean(((candidate-c['represented'])/rep.std)**2))),
        field_pass=bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all()),
        budget_pass=bool((abs(y-x)<=c['budget']+1e-10).all()),representation=rep.to_dict(),new_embedding=True,resumed_saved_candidate=recovered)
    if kind=='camels':
        rec['tmin_le_tmax_pass']=bool((candidate[:,3]<=candidate[:,2]).all())
        threshold=next(v['threshold_mm_day'] for v in cfg['camels'] if v['station']==station)
        rec['events']={}
        for tag,b,a in [('representation',c['raw'],c['represented']),('watermark',c['represented'],candidate),('total',c['raw'],candidate)]:
            result=event_compare(b[:,5],a[:,5],threshold);u.write(dest/f'events_{tag}.json',result);rec['events'][tag]=result['metrics']
    else:
        model=u.npload(ano.OUT/'anomaly_model/model.npz');br=u.read(ano.OUT/'anomaly_model/record.json');threshold=br['threshold']
        allidx=np.flatnonzero((c['a']['split']==sci.PHASES[phase])&c['a']['eligible']);pos=np.searchsorted(allidx,c['idx']);truth=c['a']['target'][allidx]!=100
        raw=ano.scores(model,c['a']['values'][allidx]);represented=raw.copy();marked=raw.copy()
        represented[pos]=ano.scores(model,c['represented']);marked[pos]=ano.scores(model,candidate)
        rec.update(task_threshold=threshold,normal_in_support=int((~truth[pos]).sum()),anomaly_in_support=int(truth[pos].sum()),anomaly={})
        for scope,ix in [('full',np.arange(len(allidx))),('affected',pos)]:
            rec['anomaly'][scope]={k:ano.changes(truth[ix],a[ix],b[ix],threshold) for k,a,b in [('representation',raw,represented),('watermark',represented,marked),('total',raw,marked)]}
        np.savez_compressed(dest/'scores.npz',indices=allidx,support_positions=pos,truth=truth,raw=raw,represented=represented,watermarked=marked)
    if phase=='validation':
        cal=[u.read(output_path(kind,station,name,'calibration',i)/'record.json') for i in range(3)]
        scores=[freeze_threshold(cal)]+[np.nextafter(q['other_content']['score'],np.inf) for q in cal if q['other_content'] is not None]
        dt=float(max(scores));rec['detection_validation']=summarize_validation(positive,control,trials,dt)
        if extra is not None:
            accepted=bool(extra['claim_valid'] and extra['score']>=dt);rec['detection_validation']['other_content_accepted']=accepted
            rec['detection_validation']['detection_checks_pass'] &= not accepted
        rec['calibration_records']={u.rel(output_path(kind,station,name,'calibration',i)/'record.json'):u.sha(output_path(kind,station,name,'calibration',i)/'record.json') for i in range(3)}
    rec['seconds']=time.monotonic()-t;rec['artifacts']={p.name:u.sha(p) for p in dest.iterdir() if p.name!='record.json'};u.write(rp,sci.clean(rec))
    print('EMBED',kind,station,name,phase,r,'score',positive['score'],'seconds',round(rec['seconds'],2),flush=True);return rec

def embeddings(kind):
    cfg=lock();stations=[v['station'] for v in cfg['camels']] if kind=='camels' else ['mixed64']
    for station in stations:
        for name in (CAM_METHODS if kind=='camels' else HYD_METHODS):
            for phase in ('calibration','validation'):
                for r in range(3):embed_one(cfg,kind,station,name,phase,r)

def align(a,b):
    tab=np.zeros((5,5),int);np.add.at(tab,(a,b),1);i,j=linear_sum_assignment(-tab);mapping=np.zeros(5,int);mapping[j]=i
    return mapping[b],mapping

def fit_clusters(z,starts):
    runs=[];centers=[];labels=[]
    for init in starts:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');c,_=kmeans2(z,z[init].copy(),iter=200,minit='matrix',missing='warn',check_finite=True)
        dist=cdist(z,c,'sqeuclidean');lab=dist.argmin(1);sse=float(dist[np.arange(len(z)),lab].sum())
        runs.append(dict(sse=sse,clusters=int(len(np.unique(lab))),warnings=[str(w.message) for w in caught]));centers.append(c);labels.append(lab)
    best=int(np.argmin([r['sse'] for r in runs]))
    return dict(centers=np.array(centers),labels=np.array(labels),runs=runs,best=best)

def cluster_compare(z0,f0,z1,f1,truth,support):
    rows=[]
    for pair,i,j in [('selected',f0['best'],f1['best'])]+[(f'start{k}',k,k) for k in range(5)]:
        a=f0['labels'][i];b=f1['labels'][j];aligned,mapping=align(a,b)
        row=dict(pair=pair,reference_start=i,candidate_start=j,partition=clu.agreement(a,b),aligned_changes=int((aligned!=a).sum()),
            support_changes=int((aligned[support]!=a[support]).sum()),unmodified_changes=int((aligned[np.setdiff1d(np.arange(len(a)),support)]!=a[np.setdiff1d(np.arange(len(a)),support)]).sum()),
            original_external=clu.agreement(truth,a),candidate_external=clu.agreement(truth,b),
            original_silhouette=clu.silhouette(z0,a),candidate_silhouette=clu.silhouette(z1,b),
            centroid_rmse=float(np.sqrt(np.mean((f0['centers'][i]-f1['centers'][j][np.argsort(mapping)])**2))),
            reference_sse=f0['runs'][i]['sse'],candidate_sse=f1['runs'][j]['sse'])
        rows.append(row)
    return rows

def recluster():
    cfg=lock();a=u.npload(u.directory('D21')/'prepared.npz');model=u.npload(clu.OUT/'cluster_model/model.npz')
    ids=np.flatnonzero((a['split']==3)&a['eligible']);raw=a['values'][ids];truth=a['target'][ids];assert len(ids)==120
    starts=np.array([np.random.default_rng(s).choice(len(ids),5,replace=False) for s in cfg['recluster']['seeds']])
    zraw=(raw-model['mean'])/model['scale'];base=fit_clusters(zraw,starts);cache={};summaries=[]
    root=OUT/'recluster';root.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(root/'clean.npz',indices=ids,truth=truth,starts=starts,centers=base['centers'],labels=base['labels'])
    u.write(root/'clean.json',dict(runs=base['runs'],best=base['best'],metrics=[dict(**clu.agreement(truth,l),silhouette=clu.silhouette(zraw,l)) for l in base['labels']],new_embedding=False))
    for job in cfg['cluster_jobs']:
        dest=root/job['method']/f'r{job["repeat"]}';dest.mkdir(parents=True,exist_ok=True)
        if (dest/'record.json').exists():summaries.append(u.read(dest/'record.json'));continue
        source=ROOT/job['record'];ca=u.npload(source.parent/'candidate.npz');_,ctrl=u.control(ROOT/job['control']);norm=u.read(ROOT/job['normalized_record'])
        assert np.array_equal(ca['indices'],ctrl['indices']);support=np.searchsorted(ids,ca['indices']);assert np.array_equal(ids[support],ca['indices'])
        represented=raw.copy();represented[support]=ctrl['represented'];marked=raw.copy();marked[support]=ca['values']
        zr=(represented-model['mean'])/model['scale'];zm=(marked-model['mean'])/model['scale'];digest=clu.fp(zr)
        if digest not in cache:cache[digest]=base if np.array_equal(zr,zraw) else fit_clusters(zr,starts)
        fr=cache[digest];fm=fit_clusters(zm,starts)
        comparisons={k:cluster_compare(z0,f0,z1,f1,truth,support) for k,z0,f0,z1,f1 in [('representation',zraw,base,zr,fr),('watermark',zr,fr,zm,fm),('total',zraw,base,zm,fm)]}
        np.savez_compressed(dest/'fits.npz',represented_centers=fr['centers'],represented_labels=fr['labels'],marked_centers=fm['centers'],marked_labels=fm['labels'],support_positions=support)
        rec=dict(**job,protocol_sha256=u.sha(CFG),source_sha256=u.sha(source),candidate_sha256=u.sha(source.parent/'candidate.npz'),support_samples=len(support),full_samples=120,
            comparisons=comparisons,reference_runs=fr['runs'],candidate_runs=fm['runs'],reference_best=fr['best'],candidate_best=fm['best'],
            detection_pass=norm['detection_pass'],information_bits=norm['information_bits'],side_bytes=norm['side_bytes'],
            new_embedding=False,fits_sha256=u.sha(dest/'fits.npz'),task='transductive re-clustering120 validation records; labels only for scoring')
        u.write(dest/'record.json',rec);summaries.append(rec);print('RECLUSTER',job['method'],job['repeat'],comparisons['watermark'][0]['aligned_changes'],flush=True)
    u.write(OUT/'recluster_results.json',summaries)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','camels','hydraulic','recluster']);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='recluster':recluster()
    else:embeddings(args.action)
