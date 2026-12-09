"""Scientific-use evaluation of frozen D09/D13/D14/D21 watermark artifacts.
No embedding, detector, model fitting, prediction, or attack calls.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, hashlib, json, sys, time
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as io
CFG=ROOT/'configs/rp1/scientific_existing_v1/protocol.json'
OUT=ROOT/'results/rp1_scientific_existing_v1'
REPORT=ROOT/'reports/rp1_scientific_existing_v1'
OLD=ROOT/'configs/rp1/statistics_core_v1/protocol.json'
MASTER=ROOT/'reports/rp1_statistics_core_v1/three_experiments_master.csv'
DATASETS=('D09','D13','D14','D21')
NAMES={'D09':'Household Power','D13':'Concrete','D14':'HAR','D21':'RNA-Seq'}
USES={'D09':'采样分钟分表外电量','D13':'水灰比与水胶比','D14':'合向量与窗口频谱','D21':'选定表达字段排序'}
LIMITS={
 'D09':'Only each exact-hour sampled minute; no hourly/daily energy total. Derived residual, not an exact conservation constraint.',
 'D13':'Recorded water/(cement) and water/(cement+slag+fly ash); no aggregate moisture correction or strength acceptance threshold.',
 'D14':'Filtered 128-point 50Hz overlapping windows. Magnitude frequency is not true step frequency; no trajectory or whole-record event claim.',
 'D21':'Only 512 training-selected gene_XX columns; no raw counts, gene annotation, pathway or differential-expression claim.'}
# kind: delta / error / similarity. Similarities have identity=1.
SPECS={
 'D09':[('unmetered_energy_delta','Wh','delta'),('unmetered_energy_relative_delta','fraction','delta'),('negative_residual_flip','fraction','error')],
 'D13':[('water_cement_ratio_delta','dimensionless','delta'),('water_binder_ratio_delta','dimensionless','delta'),
        ('water_cement_relative_delta','fraction','delta'),('water_binder_relative_delta','fraction','delta')],
 'D14':[('acc_magnitude_rmse','g','error'),('gyro_magnitude_rmse','rad/s','error'),
        ('acc_peak_frequency_delta','Hz','delta'),('gyro_peak_frequency_delta','Hz','delta'),
        ('acc_spectrum_tv','fraction','error'),('gyro_spectrum_tv','fraction','error'),
        ('acc_frequency_defined_flip','fraction','error'),('gyro_frequency_defined_flip','fraction','error')],
 'D21':[('top20_overlap','fraction','similarity'),('spearman_rank','correlation','similarity')]}
PRIMARY={'D09':('unmetered_energy_delta','rms'),'D13':('water_binder_ratio_delta','rms'),
         'D14':('acc_magnitude_rmse','rms'),'D21':('top20_overlap','mean_deviation')}
PAIRS=[('representation',0,1),('watermark',1,2),('total',0,2)]
def arr(x):return np.asarray(x,dtype=np.float64)
def derive(did,x,fields):
    x=arr(x); assert np.isfinite(x).all()
    if did=='D09':
        p={n:fields.index(n) for n in ['Global_active_power','Sub_metering_1','Sub_metering_2','Sub_metering_3']}
        v=x[:,p['Global_active_power']]*1000/60-sum(x[:,p[n]] for n in ['Sub_metering_1','Sub_metering_2','Sub_metering_3'])
        return dict(scalar=v[:,None],valid=np.isfinite(v)[:,None])
    if did=='D13':
        p={n:fields.index(n) for n in ['Cement','Blast Furnace Slag','Fly Ash','Water']}
        den=np.column_stack([x[:,p['Cement']],x[:,p['Cement']]+x[:,p['Blast Furnace Slag']]+x[:,p['Fly Ash']]])
        valid=np.isfinite(den)&(den>0)
        v=np.full_like(den,np.nan);np.divide(x[:,p['Water'],None],den,out=v,where=valid)
        return dict(scalar=v,valid=valid,denominator=den)
    if did=='D14':
        assert fields==['total_acc_x','total_acc_y','total_acc_z','body_gyro_x','body_gyro_y','body_gyro_z']
        assert x.shape[1:]==(128,6)
        mag=np.stack([np.linalg.norm(x[:,:,:3],axis=-1),np.linalg.norm(x[:,:,3:],axis=-1)],axis=-1)
        centered=mag-mag.mean(axis=1,keepdims=True)
        win=np.hanning(128)
        power=abs(np.fft.rfft(centered*win[None,:,None],axis=1))**2
        power[:,1:-1]*=2
        power=power[:,1:,:]  # remove DC, retain Nyquist
        mass=power.sum(axis=1)
        floor=(100*np.finfo(float).eps*np.maximum(np.max(abs(mag),axis=1),np.finfo(float).tiny))**2*win.sum()**2
        valid=mass>floor
        prob=np.zeros_like(power);np.divide(power,mass[:,None,:],out=prob,where=valid[:,None,:])
        peak=np.argmax(power,axis=1);frequency=(peak+1)*(50/128)
        frequency=np.where(valid,frequency,np.nan)
        peak_power=power.max(axis=1)
        ambiguous=((abs(power-peak_power[:,None,:])<=1e-12*peak_power[:,None,:]).sum(axis=1)>1)&valid
        return dict(magnitude=mag,spectrum=prob,scalar=frequency,valid=valid,ambiguous=ambiguous)
    if did=='D21':
        assert x.shape[1]==512
        order=np.argsort(-x,axis=1,kind='stable') # field order resolves exact ties
        top=order[:,:20]
        cut=np.take_along_axis(x,order[:,19:21],axis=1)
        ranks=rankdata(x,axis=1,method='average');centered=ranks-ranks.mean(axis=1,keepdims=True)
        norm=np.linalg.norm(centered,axis=1)
        return dict(top=top,rank=centered,rank_norm=norm,valid=(norm>0)[:,None],ties=cut[:,0]==cut[:,1])
    raise ValueError(did)

def metrics(did,views):
    common=np.logical_and.reduce([d['valid'] for d in views])
    out={}
    if did in ('D09','D13'):
        scale=np.maximum.reduce([abs(d['scalar']) for d in views])
        relvalid=common & (np.minimum.reduce([abs(d['scalar']) for d in views])>1e-12*np.maximum(scale,np.finfo(float).tiny))
    for pair,a,b in PAIRS:
        da,db=views[a],views[b];m={}
        if did=='D09':
            v=np.where(common[:,0],db['scalar'][:,0]-da['scalar'][:,0],np.nan)
            m['unmetered_energy_delta']=v
            m['unmetered_energy_relative_delta']=np.divide(v,abs(da['scalar'][:,0]),out=np.full_like(v,np.nan),where=relvalid[:,0])
            m['negative_residual_flip']=np.where(common[:,0],(da['scalar'][:,0]<0)!=(db['scalar'][:,0]<0),np.nan)
        elif did=='D13':
            for j,key in enumerate(['water_cement','water_binder']):
                v=np.where(common[:,j],db['scalar'][:,j]-da['scalar'][:,j],np.nan)
                m[key+'_ratio_delta']=v
                m[key+'_relative_delta']=np.divide(v,abs(da['scalar'][:,j]),out=np.full_like(v,np.nan),where=relvalid[:,j])
        elif did=='D14':
            for j,key in enumerate(['acc','gyro']):
                m[key+'_magnitude_rmse']=np.sqrt(np.mean((da['magnitude'][:,:,j]-db['magnitude'][:,:,j])**2,axis=1))
                m[key+'_peak_frequency_delta']=np.where(common[:,j],db['scalar'][:,j]-da['scalar'][:,j],np.nan)
                m[key+'_spectrum_tv']=np.where(common[:,j],.5*abs(da['spectrum'][:,:,j]-db['spectrum'][:,:,j]).sum(axis=1),np.nan)
                m[key+'_frequency_defined_flip']=(da['valid'][:,j]!=db['valid'][:,j]).astype(float)
        elif did=='D21':
            overlap=(da['top'][:,:,None]==db['top'][:,None,:]).any(axis=2).sum(axis=1)/20
            den=da['rank_norm']*db['rank_norm']
            rho=np.divide((da['rank']*db['rank']).sum(axis=1),den,out=np.full(len(den),np.nan),where=common[:,0])
            rho=np.clip(rho,-1,1)
            # identical rank vectors have exact identity, not floating-point nonzero change.
            rho[np.all(da['rank']==db['rank'],axis=1)&common[:,0]]=1
            m.update(top20_overlap=overlap,spearman_rank=rho)
        out[pair]=m
    return out

def aggregate(v,kind):
    v=arr(v);valid=np.isfinite(v);a=v[valid];identity=1. if kind=='similarity' else 0.
    d=abs(a-identity)
    if not len(a):return dict(n=len(v),valid_n=0,undefined_n=len(v))
    return dict(n=len(v),valid_n=int(valid.sum()),undefined_n=int((~valid).sum()),
                mean=float(a.mean()),rms=float(np.sqrt(np.mean(a*a))),minimum=float(a.min()),maximum=float(a.max()),
                mean_deviation=float(d.mean()),p50_abs=float(np.quantile(d,.5)),p95_abs=float(np.quantile(d,.95)),max_abs=float(d.max()),
                different_records=int(np.count_nonzero(d)),different_fraction=float(np.mean(d!=0)),
                signed_mean_delta=float(a.mean()) if kind=='delta' else None)

def recursive(o,key):
    if isinstance(o,dict):
        if key in o:return o[key]
        for v in o.values():
            r=recursive(v,key)
            if r is not None:return r
    if isinstance(o,list):
        for v in o:
            r=recursive(v,key)
            if r is not None:return r
    return None

def tests():
    f=['Global_active_power','Global_reactive_power','Voltage','Global_intensity','Sub_metering_1','Sub_metering_2','Sub_metering_3']
    a=np.array([[1.2,0,230,5,3,4,5.]])
    np.testing.assert_allclose(derive('D09',a,f)['scalar'],[[8.]])
    b=a.copy();b[0,0]+=.006
    np.testing.assert_allclose(metrics('D09',[derive('D09',v,f) for v in [a,a,b]])['watermark']['unmetered_energy_delta'],[.1])
    f=['Cement','Blast Furnace Slag','Fly Ash','Water']
    a=np.array([[200.,50,50,150],[0,0,0,1]])
    q=derive('D13',a,f);np.testing.assert_allclose(q['scalar'][0],[.75,.5]);assert not q['valid'][1].any()
    x=np.tile(np.arange(512),(2,1)).astype(float);x[1]=1
    d=derive('D21',x,[])
    assert d['top'][1].tolist()==list(range(20))
    m=metrics('D21',[d,d,d])['watermark']
    np.testing.assert_equal(m['top20_overlap'],[1,1]);assert np.isnan(m['spearman_rank'][1])
    y=x.copy();y[0,0]=1000
    m=metrics('D21',[d,d,derive('D21',y,[])])['watermark']
    np.testing.assert_allclose(m['top20_overlap'][0],.95)
    f=['total_acc_x','total_acc_y','total_acc_z','body_gyro_x','body_gyro_y','body_gyro_z']
    t=np.arange(128)/50;x=np.zeros((2,128,6));x[0,:,0]=2+.5*np.sin(2*np.pi*(50/128*5)*t);x[1,:,0]=2
    d=derive('D14',x,f);np.testing.assert_allclose(d['scalar'][0,0],50/128*5);assert not d['valid'][1,0]
    m=metrics('D14',[d,d,d])['watermark'];np.testing.assert_allclose(m['acc_magnitude_rmse'],0);assert np.isnan(m['acc_peak_frequency_delta'][1])
    # common-mask accounting and global RMS from equal-length windows
    z=aggregate(np.array([0.,3.,np.nan]),'error');np.testing.assert_allclose(z['rms'],np.sqrt(4.5));assert z['undefined_n']==1
    return dict(status='passed',checks=['official minute-energy formula','known energy perturbation','distinct cement/binder denominators',
       'undefined denominator','RNA stable tie handling','constant-rank undefined','single top20 replacement',
       'HAR known frequency','zero-spectrum undefined','identity perturbation','common mask','RMS aggregation'])

def prepare():
    assert not CFG.exists(),'Protocol exists; use run/verify.'
    cfg=io.read(OLD);jobs=[j for j in cfg['jobs'] if j['dataset'] in DATASETS]
    assert len(jobs)==336
    source={}
    def keep(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        h=io.sha(p);key=io.rel(p)
        if key in cfg['sources']:assert h==cfg['sources'][key],key
        source[key]=h
    pre=[]
    for did in DATASETS:
        ds=cfg['datasets'][did]
        keep(ds['prepared']);keep(ds['metadata'])
        raw,idx,fields,units,meta=io.load_dataset(did,cfg)
        if did=='D14':assert io.read(ds['metadata'])['sampling_rate_hz']==50
        derived=derive(did,raw,fields)
        with np.load(ROOT/ds['prepared'],allow_pickle=False) as z:
            group=z['subject_id'][idx] if 'subject_id' in z.files else None
        pre.append(dict(dataset=did,name=NAMES[did],shape=list(raw.shape),fields=fields,units=units,
                        numeric_records=len(raw),raw_nonfinite_cells=int((~np.isfinite(raw)).sum()),
                        derived_undefined=int((~derived['valid']).sum()),independent_subjects=len(np.unique(group)) if group is not None else None,
                        denominator_min=np.min(derived['denominator'],axis=0).tolist() if 'denominator' in derived else None,
                        metadata=meta,scope_limit=LIMITS[did]))
    for job in jobs:
        for key in ['record','normalized','candidate','control','control_arrays']:keep(job[key])
        assert source[job['candidate']]==job['candidate_sha256']
    for p in [OLD,MASTER,ROOT/'reports/rp1_statistics_core_v1/experiment2_main.csv',
              ROOT/'reports/rp1_statistics_core_v1/detection_details.csv',Path(__file__),Path(io.__file__)]:keep(p)
    spec=dict(version='scientific-existing-v1',datasets={d:cfg['datasets'][d] for d in DATASETS},jobs=jobs,sources=source,
      precheck=pre,formula_checks=tests(),no_new=['embedding','detection','training','inference','attacks','datasets'],
      scopes=['embedding_support','full_validation_numeric'],
      comparisons=['representation: raw to represented','watermark: represented to marked','total: raw to marked'],
      relative='Only common finite positive denominators; reference magnitude stable relative to all3 views. NA rather than arbitrary epsilon.',
      rna='Top20 descending stable sort, original selected field order resolves ties; Spearman average ranks; constant rows NA; fixed512 fields.',
      har='Two vector magnitudes; subtract per-window mean; symmetric Hann128; rFFT no padding; one-sided squared amplitude, removeDC; lowest bin wins tie; fs50Hz; TV of normalized spectral masses. All3-view common spectral validity, flag definition transitions.',
      concrete='Water/Cement and Water/(Cement+Blast Furnace Slag+Fly Ash), recorded kg/m3; no unobserved aggregate absorption correction.',
      power='Global_active_power*1000/60 - Sub_metering_1 - Sub_metering_2 - Sub_metering_3; sampled-minute Wh only.',
      evidence_urls=['https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption',
        'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones',
        'https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq',
        'https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength',
        'https://www.concrete.org/frequentlyaskedquestions.aspx?faqid=756',
        'https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/pccp/04150/chapt9.cfm'])
    io.write(CFG,spec);io.csvwrite(REPORT/'precheck.csv',pre)
    print('FROZEN',len(jobs),'jobs',len(source),'sources',flush=True)

def check_sources(cfg):
    for p,h in cfg['sources'].items():assert io.sha(ROOT/p)==h,p

def run():
    cfg=io.read(CFG);check_sources(cfg);tests();start=time.monotonic()
    assert not (OUT/'execution.json').exists(),'Completed result already exists.'
    details=[];coverage=[];legacy=[];artifact_index=[];baselines=[];group_rows=[]
    det={r['record']:r for r in io.rows(ROOT/'reports/rp1_statistics_core_v1/detection_details.csv')}
    for did in DATASETS:
        raw,idx,fields,units,meta=io.load_dataset(did,cfg);rawview=derive(did,raw,fields)
        with np.load(ROOT/cfg['datasets'][did]['prepared'],allow_pickle=False) as z:
            rowids=z['row_ids'][idx];group=z['subject_id'][idx] if 'subject_id' in z.files else np.full(len(idx),-1)
        base=metrics(did,[rawview]*3)['watermark']
        for k,v in rawview.items():
            if k in ['scalar','valid','ties','ambiguous','denominator']:
                a=np.asarray(v);baselines.append(dict(dataset=did,quantity=k,shape=list(a.shape),
                    min=float(np.nanmin(a)),max=float(np.nanmax(a)),mean=float(np.nanmean(a)),undefined=int((~np.isfinite(a)).sum())))
        jobs=[j for j in cfg['jobs'] if j['dataset']==did];t=time.monotonic()
        for num,job in enumerate(jobs,1):
            pos,rep,wm,si=io.get_triplet(job,raw,idx);r=raw[pos]
            views=[derive(did,x,fields) for x in [r,rep,wm]];mm=metrics(did,views)
            support=np.zeros(len(idx),bool);support[pos]=True
            changed=np.any(wm!=rep,axis=tuple(range(1,wm.ndim)))
            dd=det[job['record']]
            meta_row=dict(dataset=did,method=job['method'],repeat=job['repeat'],support_records=len(pos),
                full_records=len(idx),actual_modified_records=int(changed.sum()),actual_modified_cells=int(np.count_nonzero(wm!=rep)),
                primary_detected=io.parse(dd['positive_accepted']),negative_false_families=io.parse(dd['negative_false_families']),
                negative_families=io.parse(dd['negative_families']),information_bits=job['information_bits'],
                original_required=job['original_required'],comparison_group=job['comparison_group'],
                task_full_scored=job['task_full_scored'],record=job['record'],control=job['control'],
                candidate_sha256=job['candidate_sha256'],source_protocol=io.rel(CFG))
            file=OUT/'per_record'/did/job['method']/f"r{job['repeat']}.npz"
            payload=dict(indices=idx,row_ids=rowids,embedding_support=support,subject_id=group)
            viewdiag={}
            for i,name in enumerate(['raw','represented','watermarked']):
                vv=views[i]
                viewdiag[name]={k:int(np.asarray(vv[k]).sum()) for k in ['ties','ambiguous'] if k in vv}
                viewdiag[name]['undefined_outputs']=int((~vv['valid']).sum())
                if did in ['D09','D13','D14']:
                    scalar=rawview['scalar'].copy();scalar[pos]=vv['scalar'];payload[name+'_scalar']=scalar
                if did=='D21':
                    top=rawview['top'].copy();top[pos]=vv['top'];payload[name+'_top20']=top
            for pair,_,_ in PAIRS:
                for name,unit,kind in SPECS[did]:
                    full=base[name].copy();full[pos]=mm[pair][name]
                    payload[pair+'__'+name]=full
                    for scope,mask in [('embedding_support',support),('full_validation_numeric',np.ones(len(idx),bool))]:
                        stat=aggregate(full[mask],kind)
                        details.append(dict(**meta_row,scope=scope,comparison=pair,metric=name,unit=unit,kind=kind,**stat,
                                            per_record_file=io.rel(file),view_diagnostics=viewdiag))
                    if did=='D14' and pair=='watermark':
                        for g in np.unique(group):
                            mask=(group==g)&support
                            group_rows.append(dict(dataset=did,method=job['method'],repeat=job['repeat'],subject_id=int(g),
                                metric=name,unit=unit,**aggregate(full[mask],kind),per_record_file=io.rel(file)))
            if did=='D21':
                record=io.read(job['record']);old=recursive(record,'top20_expression_overlap')
                # Preserve and validate historical quicksort tie policy separately.
                wfull=raw.copy();wfull[pos]=wm
                oldtop=np.argsort(raw,axis=1)[:,-20:];newtop=np.argsort(wfull,axis=1)[:,-20:]
                historical=float(np.mean((oldtop[:,:,None]==newtop[:,None,:]).any(axis=2).sum(axis=1)/20))
                canonical=float(payload['total__top20_overlap'].mean())
                if old is not None:np.testing.assert_allclose(old,historical,rtol=0,atol=1e-12)
                legacy.append(dict(**meta_row,legacy_saved=old,legacy_formula_recheck=historical,canonical_stable_total=canonical,
                    saved_reused=old is not None,canonical_minus_legacy_formula=canonical-historical,
                    reuse_status='saved aggregate retained; common scopes and paired increments supplemented' if old is not None else 'previously missing; evaluated from existing artifact'))
            file.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(file,**payload)
            artifact_index.append(dict(**meta_row,path=io.rel(file),sha256=io.sha(file),view_diagnostics=viewdiag))
            if num%15==0:print('PROGRESS',did,num,'/',len(jobs),round(time.monotonic()-t,1),'s',flush=True)
        coverage.append(dict(dataset=did,name=NAMES[did],methods=len(jobs)//3,artifacts=len(jobs),full_numeric_records=len(idx),
                            subject_count=len(np.unique(group)) if did=='D14' else None,metrics=[s[0] for s in SPECS[did]],scope_limit=LIMITS[did]))
        print('DONE',did,len(jobs),'artifacts',flush=True)
    assert len(artifact_index)==336
    io.csvwrite(REPORT/'scientific_details.csv',details);io.csvwrite(REPORT/'dataset_coverage.csv',coverage)
    io.csvwrite(REPORT/'rna_legacy_reuse.csv',legacy);io.csvwrite(REPORT/'clean_derived_summary.csv',baselines)
    io.csvwrite(REPORT/'har_subject_summary.csv',group_rows);io.csvwrite(REPORT/'artifact_index.csv',artifact_index)
    io.write(OUT/'execution.json',dict(status='completed',protocol_sha256=io.sha(CFG),artifacts=336,method_dataset_pairs=112,
        metric_rows=len(details),datasets=coverage,seconds=time.monotonic()-start,source_files=len(cfg['sources']),
        old_rna_reused=sum(r['saved_reused'] for r in legacy),old_rna_missing_filled=sum(not r['saved_reused'] for r in legacy),
        new_embedding=0,new_detection=0,new_training=0,new_inference=0,new_attack=0,
        outputs={io.rel(REPORT/f):io.sha(REPORT/f) for f in ['scientific_details.csv','dataset_coverage.csv','rna_legacy_reuse.csv','artifact_index.csv','har_subject_summary.csv']}))
    print('COMPLETE',len(details),'metric rows',round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','test']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    else:print(json.dumps(tests()))
