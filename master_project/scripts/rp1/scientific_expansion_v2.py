"""Scientific evaluation only: frozen D10/D20/D22 artifacts; no embedding or task model calls."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import sys, os, json, hashlib, time, argparse, importlib.metadata
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_scientific_expansion_v2'
REP=ROOT/'reports/rp1_scientific_expansion_v2'
CFG=ROOT/'configs/rp1/scientific_expansion_v2/protocol.json'
OLD=ROOT/'configs/rp1/statistics_core_v1/protocol.json'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT/'runtime/deps'))
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'runtime/mpl'))
from scripts.rp1 import statistics_core_v1 as io
from scripts.rp1.scientific_existing_v1 import aggregate
from wfdb.processing import XQRS
import wfdb
DIDS=('D10','D20','D22')
NAMES={'D10':'Beijing Air','D20':'PTB-XL','D22':'Gas Sensor Drift'}
USES={'D10':'完整日污染物均值、峰值与峰值时间','D20':'固定QRS峰提取与相邻峰间隔','D22':'传感器响应排序与同气体跨批次响应差异'}
LIMITS={
'D10':'Only complete 24-hour station-days in existing 2015 validation; outside saved embedding support raw records unchanged; no interpolation/AQI/threshold event claims.',
'D20':'Fixed II and V5 only, XQRS4.3.1 defaults at100Hz, 10s per record; output consistency not annotation accuracy; no whole12-lead or long-term interval variability claim.',
'D22':'128 derived features,16 sensors x8 features; gas labels0..5 and batches8..10; no per-record concentration; batch differences are not identified causal instrument drift.'}
PAIRS=[('representation',0,1),('watermark',1,2),('total',0,2)]
LEADS=['II','V5']
POLLUTANTS=['PM2.5','PM10','SO2','NO2','CO','O3']
FEATURES=['delta_R','normalized_delta_R','EMA_rise_0.001','EMA_rise_0.01','EMA_rise_0.1','EMA_decay_0.001','EMA_decay_0.01','EMA_decay_0.1']
SPECS={'D10':[(p+'__'+k,u,t) for p in POLLUTANTS for k,u,t in [
 ('daily_mean_delta','ug/m3','delta'),('daily_max_delta','ug/m3','delta'),
 ('earliest_peak_shift','hour','delta'),('peak_time_set_loss','fraction','error'),
 ('unique_peak_shift','hour','delta')]],
'D20':[(p+'__'+k,u,t) for p in LEADS for k,u,t in [
 ('peak_count_delta','count','delta'),('sequence_changed','fraction','error'),('unmatched_peak_fraction','fraction','error'),
 ('matched_peak_mae','ms','error'),('adjacent_interval_mae','ms','error')]],
'D22':[('standardized_response_rmse','train_std','error'),('delta_R_sensor_rank_loss','fraction','error'),
 ('normalized_delta_R_sensor_rank_loss','fraction','error')]}
PRIMARY={'D10':('PM2.5__daily_mean_delta','rms'),'D20':('II__sequence_changed','mean'),'D22':('standardized_response_rmse','rms')}

def match_peaks(a,b,tol=5):
    """Order-preserving maximum-cardinality then minimum absolute displacement matching."""
    a=np.asarray(a);b=np.asarray(b);n,m=len(a),len(b)
    cnt=np.zeros((n+1,m+1),int);cost=np.zeros((n+1,m+1));act=np.zeros((n+1,m+1),np.int8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            choices=[(cnt[i-1,j],-cost[i-1,j],1),(cnt[i,j-1],-cost[i,j-1],2)]
            if abs(a[i-1]-b[j-1])<=tol:
                choices.append((cnt[i-1,j-1]+1,-cost[i-1,j-1]-abs(a[i-1]-b[j-1]),3))
            k,c,ac=max(choices);cnt[i,j]=k;cost[i,j]=-c;act[i,j]=ac
    i,j=n,m;out=[]
    while i and j:
        ac=act[i,j]
        if ac==3:out.append((i-1,j-1));i-=1;j-=1
        elif ac==1:i-=1
        else:j-=1
    return list(reversed(out))

def peak_metrics(a,b):
    a=np.asarray(a);b=np.asarray(b);pairs=match_peaks(a,b)
    offsets=[(int(b[j])-int(a[i]))*10 for i,j in pairs]
    rr=[abs((b[j2]-b[j1])-(a[i2]-a[i1]))*10 for (i1,j1),(i2,j2) in zip(pairs,pairs[1:]) if i2==i1+1 and j2==j1+1]
    return dict(peak_count_delta=len(b)-len(a),sequence_changed=float(not np.array_equal(a,b)),
        unmatched_peak_fraction=(len(a)+len(b)-2*len(pairs))/(len(a)+len(b)) if len(a)+len(b) else np.nan,
        matched_peak_mae=float(np.mean(np.abs(offsets))) if offsets else np.nan,
        adjacent_interval_mae=float(np.mean(rr)) if rr else np.nan)

PEAK_CACHE={}
def peaks(signal):
    signal=np.asarray(signal,dtype=np.float64)
    key=hashlib.sha256(signal.tobytes()).hexdigest()
    if key not in PEAK_CACHE:
        assert np.isfinite(signal).all()
        if np.ptp(signal)==0:answer=np.array([],dtype=int)
        else:
            detector=XQRS(sig=signal,fs=100,conf=XQRS.Conf())
            detector.detect(learn=True,verbose=False);answer=detector.qrs_inds
        assert len(answer)<64 and (np.diff(answer)>0).all()
        PEAK_CACHE[key]=answer
    return PEAK_CACHE[key]

def peak_view(x,fields):
    out=np.full((len(x),len(LEADS),64),-1,dtype=np.int16)
    for i in range(len(x)):
        for j,lead in enumerate(LEADS):
            p=peaks(x[i,:,fields.index(lead)]);out[i,j,:len(p)]=p
    return out

def day_groups(entity,hours):
    gg=defaultdict(list)
    for i,(e,t) in enumerate(zip(entity,hours)):gg[(str(e),int(t)//24)].append(i)
    groups=[];names=[];excluded=[]
    for (e,d),ii in sorted(gg.items()):
        ii=np.array(sorted(ii,key=lambda k:hours[k]))
        if len(ii)==24 and np.array_equal(hours[ii]%24,np.arange(24)):
            groups.append(ii);names.append(e+'/'+str(np.datetime64(d,'D')))
        else:excluded.append(dict(station=e,day=str(np.datetime64(d,'D')),observed_hours=len(ii)))
    return np.array(groups,dtype=int),np.array(names),excluded

def day_view(x,groups,fields):
    v=np.asarray(x,dtype=float)[groups][:,:,[fields.index(p) for p in POLLUTANTS]]
    maximum=v.max(axis=1);sets=v==maximum[:,None,:]
    return dict(mean=v.mean(axis=1),maximum=maximum,sets=sets,earliest=sets.argmax(axis=1),unique=sets.sum(axis=1)==1)

def day_metrics(views):
    common_unique=np.logical_and.reduce([v['unique'] for v in views])
    out={}
    for pair,a,b in PAIRS:
        aa,bb=views[a],views[b];intersection=(aa['sets']&bb['sets']).sum(axis=1)
        union=(aa['sets']|bb['sets']).sum(axis=1);mm={}
        for j,p in enumerate(POLLUTANTS):
            mm[p+'__daily_mean_delta']=bb['mean'][:,j]-aa['mean'][:,j]
            mm[p+'__daily_max_delta']=bb['maximum'][:,j]-aa['maximum'][:,j]
            shift=bb['earliest'][:,j]-aa['earliest'][:,j]
            mm[p+'__earliest_peak_shift']=shift.astype(float)
            mm[p+'__peak_time_set_loss']=1-intersection[:,j]/union[:,j]
            mm[p+'__unique_peak_shift']=np.where(common_unique[:,j],shift,np.nan)
        out[pair]=mm
    return out

def gas_rank(x,col):
    values=np.asarray(x).reshape(-1,16,8)[:,:,col]
    r=rankdata(values,axis=1,method='average');r-=r.mean(axis=1,keepdims=True)
    return r,np.linalg.norm(r,axis=1)

def gas_metrics(xs,scale):
    rr=[[gas_rank(x,j) for j in [0,1]] for x in xs];out={}
    for pair,a,b in PAIRS:
        mm={'standardized_response_rmse':np.sqrt(np.mean(((xs[b]-xs[a])/scale)**2,axis=1))}
        for j,name in enumerate(['delta_R_sensor_rank_loss','normalized_delta_R_sensor_rank_loss']):
            ra,na=rr[a][j];rb,nb=rr[b][j];valid=np.logical_and.reduce([r[j][1]>0 for r in rr])
            rho=np.divide((ra*rb).sum(axis=1),na*nb,out=np.full(len(na),np.nan),where=valid)
            loss=np.clip(1-rho,0,2);loss[np.all(ra==rb,axis=1)&valid]=0;mm[name]=loss
        out[pair]=mm
    return out

def tests():
    assert match_peaks([10,20],[11,19])==[(0,0),(1,1)]
    assert match_peaks([10,20],[16])==[(1,0)]
    p=peak_metrics([10,30,50],[11,31,51]);assert p['matched_peak_mae']==10 and p['adjacent_interval_mae']==0
    assert peak_metrics([10,30,50],[10,50])['unmatched_peak_fraction']==.2
    assert np.isnan(peak_metrics([],[])['matched_peak_mae'])
    assert np.isnan(peak_metrics([10,30,50],[10,50])['adjacent_interval_mae'])
    h=np.r_[np.arange(24),np.arange(24,47)]
    g,n,e=day_groups(np.full(47,'s'),h);assert g.shape==(1,24) and len(e)==1
    a=np.tile(np.arange(24.)[:,None],(1,6));b=a.copy();b[0,0]+=24
    m=day_metrics([day_view(x,g,POLLUTANTS) for x in [a,a,b]])['watermark']
    assert m['PM2.5__daily_mean_delta'][0]==1 and m['PM2.5__earliest_peak_shift'][0]==-23
    a=np.tile(np.arange(128.),(2,1));m=gas_metrics([a,a,a+1],np.ones(128))['watermark']
    assert (m['standardized_response_rmse']==1).all() and (m['delta_R_sensor_rank_loss']==0).all()
    return ['peak matching: cardinality and distance','known fixed shift and RR identity','missing peak no skipped interval','empty peaks NA',
            'complete-day exclusion','known daily mean and peak shift','response normalization and rank identity']

def prepare():
    assert not CFG.exists()
    old=io.read(OLD);jobs=[j for j in old['jobs'] if j['dataset'] in DIDS]
    assert len(jobs)==261
    sources={}
    def keep(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        k=io.rel(p);h=io.sha(p)
        if k in old['sources']:assert h==old['sources'][k],k
        sources[k]=h
    for d in DIDS:
        keep(old['datasets'][d]['prepared']);keep(old['datasets'][d]['metadata'])
    for j in jobs:
        for k in ['record','normalized','candidate','control','control_arrays']:keep(j[k])
    for p in [OLD,Path(__file__),Path(io.__file__),ROOT/'scripts/rp1/scientific_existing_v1.py',
        ROOT/'reports/rp1_scientific_existing_v1/experiment2_main.csv',
        ROOT/'reports/rp1_scientific_existing_v1/three_experiments_master.csv',
        ROOT/'reports/rp1_statistics_core_v1/detection_details.csv']:keep(p)
    for p in (OUT/'runtime/deps/wfdb').rglob('*.py'):keep(p)
    cfg=dict(version='scientific-expansion-v2',datasets={d:old['datasets'][d] for d in DIDS},jobs=jobs,sources=sources,
        formula_tests=tests(),scope_limits=LIMITS,no_new=['datasets','embeddings','watermark detection','ML training','ML inference','attacks'],
        gas='Feature order 16 sensors x8 matches UCI; standard deviation ddof0 training batches1-5 only, no fitting model; unstandardized within-feature sensor ranks, average ties, constant rank NA. Same-gas batch8/9/10 centroid differences normalized by frozen training scales; full groups include unchanged records outside support; touched pairs separately.',
        air='All6 pollutants; complete24-hour station-days only, local source calendar no timezone conversion/interpolation. Maximum tie set Jaccard loss and earliest-hour shift; unique-peak shift only if all3 views unique. Touched days have >=1 support record; preserve support hour counts.',
        ptb=dict(algorithm='WFDB XQRS',version=wfdb.__version__,config=vars(XQRS.Conf()),leads=LEADS,fs=100,learn=True,
            meaning='same algorithm initializes/adapts per signal; no trained ML model or parameter search',
            matching='monotone maximum-cardinality then minimum absolute sample-distance, tie action fixed; <=5samples=50ms is matching window not application tolerance',
            intervals='only consecutive matched indices in BOTH sequences; no crossing missing peaks; no valid pair =>NA',
            no_annotations='Output consistency only; baseline technical checks do not estimate accuracy'),
        comparisons=['raw→represented','represented→watermarked','raw→watermarked'],
        evidence_urls=['https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset',
            'https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data',
            'https://wfdb.readthedocs.io/en/latest/processing.html#wfdb.processing.xqrs_detect'],
        environment=dict(python=sys.version,numpy=np.__version__,wfdb=wfdb.__version__,
          isolated_packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[str(OUT/'runtime/deps')])}))
    io.write(CFG,cfg)
    print('FROZEN',len(jobs),'artifacts',len(sources),'sources',flush=True)

def check(cfg):
    for p,h in cfg['sources'].items():assert io.sha(ROOT/p)==h,p

def precheck():
    cfg=io.read(CFG);check(cfg);tests()
    pre=[];counts=[]
    for did in DIDS:
        raw,idx,fields,units,_=io.load_dataset(did,cfg);assert np.isfinite(raw).all()
        common=dict(dataset=did,name=NAMES[did],numeric_records=len(raw),shape=list(raw.shape),fields=fields,units=units)
        with np.load(ROOT/cfg['datasets'][did]['prepared']) as z:
            if did=='D10':
                groups,names,excluded=day_groups(z['entity'][idx],z['time_hours'][idx])
                assert len(groups)>0
                np.savez_compressed(OUT/'air_calendar.npz',groups=groups,day_names=names,indices=idx)
                io.csvwrite(REP/'air_excluded_days.csv',excluded)
                common.update(complete_station_days=len(groups),incomplete_station_days=len(excluded),
                    complete_hour_records=groups.size,stations=len(np.unique(z['entity'][idx])))
            elif did=='D22':
                meta=io.read(ROOT/cfg['datasets'][did]['metadata']);b=np.array(meta['batch']);y=z['target']
                train=np.asarray(z['values'][z['split']==0],dtype=float);scale=train.std(axis=0)
                assert (scale>0).all() and fields==[f'sensor{j//8+1}_feature{j%8+1}' for j in range(128)]
                np.savez_compressed(OUT/'gas_context.npz',scale=scale,train_mean=train.mean(axis=0),indices=idx,batch=b[idx],target=y[idx])
                for gas in np.unique(y[idx]):
                    for batch in np.unique(b[idx]):
                        counts.append(dict(gas=int(gas),batch=int(batch),records=int(((y[idx]==gas)&(b[idx]==batch)).sum())))
                common.update(training_records=len(train),normalization='training ddof0 std',gas_batch_groups=len(counts),
                    validation_batches=np.unique(b[idx]).tolist(),concentration_available=False)
            else:
                assert raw.shape[1:]==(1000,12)
                assert io.read(ROOT/cfg['datasets'][did]['metadata'])['sample_period_seconds']==.01
                t=time.monotonic();p=peak_view(raw,fields)
                np.savez_compressed(OUT/'ptb_clean_peaks.npz',peaks=p,indices=idx)
                rows=[]
                for k in range(len(idx)):
                    for j,lead in enumerate(LEADS):
                        v=p[k,j];v=v[v>=0]
                        rows.append(dict(index=int(idx[k]),lead=lead,peaks=len(v),interval_defined=len(v)>=2,
                            minimum_interval_ms=float(np.diff(v).min()*10) if len(v)>1 else None))
                io.csvwrite(REP/'ptb_clean_diagnostics.csv',rows)
                common.update(algorithm='XQRS4.3.1',leads=LEADS,
                    record_leads=len(rows),records_leads_without_intervals=sum(not r['interval_defined'] for r in rows),
                    seconds=time.monotonic()-t,ground_truth_peak_accuracy='not measured: no peak annotations')
        common['status']='passed';pre.append(common)
        print('PRECHECK',did,io.js(common),flush=True)
    io.csvwrite(REP/'gas_batch_counts.csv',counts);io.csvwrite(REP/'precheck.csv',pre)
    io.write(OUT/'precheck.json',dict(status='passed',datasets=pre,checks=tests(),
        files={io.rel(p):io.sha(p) for p in [OUT/'air_calendar.npz',OUT/'gas_context.npz',OUT/'ptb_clean_peaks.npz']}))

def peak_comparisons(views):
    result={}
    for pair,a,b in PAIRS:
        mm={name:np.full(len(views[0]),np.nan) for name,_,_ in SPECS['D20']}
        for i in range(len(views[0])):
            for j,lead in enumerate(LEADS):
                aa=views[a][i,j];bb=views[b][i,j]
                for k,v in peak_metrics(aa[aa>=0],bb[bb>=0]).items():mm[lead+'__'+k][i]=v
        result[pair]=mm
    return result

def run(did):
    cfg=io.read(CFG);check(cfg);pre=io.read(OUT/'precheck.json');assert pre['status']=='passed'
    for p,h in pre['files'].items():assert io.sha(ROOT/p)==h,p
    finished=OUT/f'execution_{did}.json';assert not finished.exists()
    raw,idx,fields,units,_=io.load_dataset(did,cfg)
    with np.load(ROOT/cfg['datasets'][did]['prepared']) as z:rowids=z['row_ids'][idx]
    det={r['record']:r for r in io.rows(ROOT/'reports/rp1_statistics_core_v1/detection_details.csv')}
    if did=='D10':
        with np.load(OUT/'air_calendar.npz') as z:groups=z['groups'];names=z['day_names']
        base=day_view(raw,groups,fields)
    elif did=='D22':
        with np.load(OUT/'gas_context.npz') as z:scale=z['scale'];batch=z['batch'];target=z['target']
    else:
        with np.load(OUT/'ptb_clean_peaks.npz') as z:base=z['peaks']
        # Seed exact signal cache so unchanged records never invoke the algorithm again.
        for i in range(len(raw)):
            for j,lead in enumerate(LEADS):
                key=hashlib.sha256(np.asarray(raw[i,:,fields.index(lead)],dtype=np.float64).tobytes()).hexdigest()
                PEAK_CACHE[key]=base[i,j][base[i,j]>=0]
    details=[];art=[];groupdetails=[];t=time.monotonic()
    jobs=[j for j in cfg['jobs'] if j['dataset']==did]
    for num,job in enumerate(jobs,1):
        pos,rep,wm,si=io.get_triplet(job,raw,idx)
        assert np.isfinite(rep).all() and np.isfinite(wm).all()
        support=np.zeros(len(raw),bool);support[pos]=True
        dd=det[job['record']]
        m=dict(dataset=did,method=job['method'],repeat=job['repeat'],support_records=len(pos),full_records=len(raw),
            actual_modified_records=int(np.any(wm!=rep,axis=tuple(range(1,wm.ndim))).sum()),
            actual_modified_cells=int(np.count_nonzero(wm!=rep)),primary_detected=io.parse(dd['positive_accepted']),
            negative_false_families=io.parse(dd['negative_false_families']),negative_families=io.parse(dd['negative_families']),
            information_bits=job['information_bits'],original_required=job['original_required'],comparison_group=job['comparison_group'],
            task_full_scored=job['task_full_scored'],record=job['record'],control=job['control'],candidate_sha256=job['candidate_sha256'])
        payload=dict(indices=idx,row_ids=rowids,embedding_support=support)
        if did=='D10':
            xs=[raw,raw.copy(),raw.copy()];xs[1][pos]=rep;xs[2][pos]=wm
            views=[base]+[day_view(x,groups,fields) for x in xs[1:]]
            mm=day_metrics(views);touched=support[groups].any(axis=1)
            payload.update(day_names=names,day_support=touched,support_hours=support[groups].sum(axis=1),groups=groups)
            scopes=[('support_touched_complete_days',touched),('all_complete_validation_days',np.ones(len(groups),bool))]
            m.update(complete_days=len(groups),touched_complete_days=int(touched.sum()),
                support_hours_in_complete_days=int(support[groups].sum()),support_hours_excluded=len(pos)-int(support[groups].sum()))
            for name,v in zip(['raw','represented','watermarked'],views):
                for key,val in v.items():payload[name+'__'+key]=val
        elif did=='D20':
            views=[base,base.copy(),base.copy()]
            views[1][pos]=peak_view(rep,fields);views[2][pos]=peak_view(wm,fields)
            # Calculate support only; outside views identical, including undefined values.
            identity=peak_comparisons([base]*3)['watermark'] if num==1 else identity
            mm={pair:{k:np.array(identity[k],copy=True) for k in identity} for pair,_,_ in PAIRS}
            support_metrics=peak_comparisons([v[pos] for v in views])
            for pair,_,_ in PAIRS:
                for k,v in support_metrics[pair].items():mm[pair][k][pos]=v
            for name,v in zip(['raw','represented','watermarked'],views):payload[name+'__peaks']=v
            scopes=[('embedding_support',support),('full_validation_numeric',np.ones(len(raw),bool))]
            m['modified_selected_lead_records']=int(np.any(wm[:,:,[fields.index(l) for l in LEADS]]!=rep[:,:,[fields.index(l) for l in LEADS]],axis=(1,2)).sum())
        else:
            xs=[np.asarray(raw,dtype=float),np.asarray(raw,dtype=float).copy(),np.asarray(raw,dtype=float).copy()]
            xs[1][pos]=rep;xs[2][pos]=wm
            mm=gas_metrics(xs,scale)
            scopes=[('embedding_support',support),('full_validation_numeric',np.ones(len(raw),bool))]
            centroids=[]
            for x in xs:
                centroids.append({(int(g),int(b)):x[(target==g)&(batch==b)].mean(axis=0)/scale for g in np.unique(target) for b in np.unique(batch)})
            payload.update(batch=batch,target=target)
            touched_groups=set((int(target[p]),int(batch[p])) for p in pos)
            m['touched_gas_batch_groups']=len(touched_groups)
            for pair,a,b in PAIRS:
                for gas in np.unique(target):
                    for b1,b2 in [(8,9),(8,10),(9,10)]:
                        aa=centroids[a][(int(gas),b2)]-centroids[a][(int(gas),b1)]
                        bb=centroids[b][(int(gas),b2)]-centroids[b][(int(gas),b1)]
                        delta=float(np.sqrt(np.mean((bb-aa)**2)));ref=float(np.sqrt(np.mean(aa**2)))
                        groupdetails.append(dict(**m,comparison=pair,gas=int(gas),batch_a=b1,batch_b=b2,
                            count_a=int(((target==gas)&(batch==b1)).sum()),count_b=int(((target==gas)&(batch==b2)).sum()),
                            support_a=int((support&(target==gas)&(batch==b1)).sum()),support_b=int((support&(target==gas)&(batch==b2)).sum()),
                            touched=(int(gas),b1) in touched_groups or (int(gas),b2) in touched_groups,
                            response_difference_rmse=delta,reference_difference_rms=ref,
                            relative_response_difference=delta/ref if ref>0 else None,
                            difference_length_delta=float(np.sqrt(np.mean(bb**2))-ref)))
            keys=sorted(centroids[0]);payload['centroid_keys']=np.array(keys)
            for name,cc in zip(['raw','represented','watermarked'],centroids):payload[name+'__centroids']=np.array([cc[k] for k in keys])
        file=OUT/'per_record'/did/job['method']/f"r{job['repeat']}.npz"
        for pair,_,_ in PAIRS:
            for key,unit,kind in SPECS[did]:
                payload[pair+'__'+key]=mm[pair][key]
                for scope,mask in scopes:
                    details.append(dict(**m,scope=scope,comparison=pair,metric=key,unit=unit,kind=kind,
                        **aggregate(mm[pair][key][mask],kind),per_record_file=io.rel(file)))
        file.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(file,**payload)
        art.append(dict(**m,path=io.rel(file),sha256=io.sha(file)))
        if num%6==0 or num==len(jobs):
            print('PROGRESS',did,num,'/',len(jobs),'seconds',round(time.monotonic()-t,1),flush=True)
            io.write(OUT/f'progress_{did}.json',dict(completed=num,total=len(jobs),seconds=time.monotonic()-t))
    io.csvwrite(REP/f'details_{did}.csv',details);io.csvwrite(REP/f'artifacts_{did}.csv',art)
    if groupdetails:io.csvwrite(REP/'gas_batch_difference.csv',groupdetails)
    io.write(finished,dict(status='completed',dataset=did,methods=len(jobs)//3,artifacts=len(art),metric_rows=len(details),
        seconds=time.monotonic()-t,protocol_sha256=io.sha(CFG),outputs={io.rel(p):io.sha(p) for p in [REP/f'details_{did}.csv',REP/f'artifacts_{did}.csv']},
        new_embedding=0,new_watermark_detection=0,new_model_training=0,new_model_inference=0,new_attack=0))
    print('DONE',did,len(art),'artifacts',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','precheck','run','test']);p.add_argument('--dataset',choices=DIDS)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='precheck':precheck()
    elif a.action=='run':run(a.dataset)
    else:print(tests())
