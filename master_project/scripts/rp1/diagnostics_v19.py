"""Source-bound G1/G2 follow-up analysis. No new training or watermark trials."""
import argparse, csv, hashlib, itertools, json, os, platform, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import generation_controls_v17 as c
g,s,v,a=c.g,c.s,c.v,c.a
ROOT=g.ROOT
OUT=ROOT/'results/rp1_temporal_pod_diagnostics_v19'
CFG=ROOT/'configs/rp1/temporal_pod_diagnostics_v19/protocol.json'
MASKS=['random_20pct_seed11','random_20pct_seed23','block_nino34']
KINDS=['U','M','C']
REL=[('UM','U','M'),('UC','U','C'),('MC','M','C')]
LAGS=[1,7,30]
PRIMARY=['daily_change_RMS_C','residual_daily_change_RMS_C','residual_lag1_corr',
         'raw_lag1_corr','residual_lag7_corr','residual_lag30_corr',
         'MHW_days','MHW_complete_mean_duration_days','complete_event_duration_days',
         'MHW_starts','MHW_censored_event_count']
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return g.sha(Path(p))
def csvwrite(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('empty table '+str(p))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def record_folder(r):return OUT/'generation'/'runs'/r['method']/f"site{r['site']}"/r['setting']/f"r{r['index']:04d}"
def freeze():
    assert not CFG.exists(), 'protocol already frozen'
    c.check()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'tmp').mkdir(exist_ok=True)
    selection=read(c.OUT/'selection.json')['records']
    assert len(selection)==4712
    masks=dict(np.load(g.core.POD/'missing_masks.npz'))
    rep=dict(np.load(g.core.POD/'representation.npz'))
    support={}
    for i,m in enumerate(MASKS):support['original_'+m]=dict(mask=masks[m],models=[m],role='original hidden score')
    support['triple_hidden']=dict(mask=np.logical_and.reduce([masks[m] for m in MASKS]),models=MASKS,role='local shared hidden diagnostic')
    for i,j in itertools.combinations(range(3),2):
        name=f'pair_{i}{j}_hidden'
        support[name]=dict(mask=masks[MASKS[i]]&masks[MASKS[j]],models=[MASKS[i],MASKS[j]],role='pairwise shared hidden diagnostic')
    support['full_ocean']=dict(mask=np.ones(len(rep['weights']),bool),models=MASKS,role='fixed full-field sensitivity; includes observed cells')
    catalog=[];payload={}
    for name,entry in support.items():
        ix=np.flatnonzero(entry['mask']);w=rep['weights'][ix].astype(np.float64);w/=w.sum()
        payload[name+'_indices']=ix;payload[name+'_weights']=w
        catalog.append(dict(support=name,cells=len(ix),models=entry['models'],role=entry['role'],
            area_weight_fraction=float(rep['weights'][ix].sum()/rep['weights'].sum()),
            effective_cells=float(1/np.sum(w*w))))
    np.savez_compressed(OUT/'pod_supports.npz',**payload)
    dump(OUT/'pod_supports.json',catalog)
    files=[Path(__file__),ROOT/'reports/rp1_paper_evidence_v18/supplement_plan.json',
        ROOT/'reports/rp1_paper_evidence_v18/supplement_preflight.json',c.CFG,s.CFG,v.CFG,
        c.OUT/'selection.json',s.OUT/'references.json',s.OUT/'references.npz',
        g.core.POD/'representation.npz',g.core.POD/'reconstruction_model.npz',
        g.core.POD/'missing_masks.npz',g.core.POD/'evaluation_reference.npz',
        ROOT/'data/sst.wkmean.1990-present.nc',OUT/'pod_supports.npz',OUT/'pod_supports.json']
    # Bind all raw/compact generation and POD input records, not just selected successes.
    for r in selection:
        p=g.ROOT/r['v16_result'];q=c.folder(r)
        files += [p,p.parent/'science.npz',q/'metrics.json',q/'science.npz',g.ROOT/r['source_result']]
        for native in [q/'native_control.npz',(g.ROOT/r['source_result']).parent/'native.npz']:
            if native.exists():files.append(native)
    for dataset,root in [('weekly_2022',g.OUT),('weekly_2019',ROOT/'results/rp1_boundary_validation_v14')]:
        files+=list((root/'reconstruction'/dataset).glob('pod_*/*'))
        files+=[root/'reconstruction'/dataset/'metrics.csv']
        for p in (root/'runs'/dataset).glob('*/r*/metrics.json'):files += [p,p.parent/'candidate.npz']
    for file in [Path(s.__file__),Path(c.__file__),Path(v.__file__),Path(a.__file__),
                 ROOT/'scripts/rp1/daily_mhw_dhw_v1.py',ROOT/'scripts/rp1/grouped_budget_v13.py']:
        files.append(file)
    files+=list((a.OUT/'models').glob('site*/model.npz'))
    for folder in [a.OUT/'diffusion',a.OUT/'timewak']:
        files+=list(folder.glob('checkpoint.pt'))+list(folder.glob('normalization.npz'))
    files=list(dict.fromkeys(files));assert all(p.exists() for p in files)
    manifest={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    dump(OUT/'source_manifest.json',dict(created_utc=now(),files=manifest))
    dump(CFG,dict(version=19,created_utc=now(),source_manifest_sha256=sha(OUT/'source_manifest.json'),
        status='analysis registered before v19 outcomes; v16-v18 results already known; not prospective independent validation',
        scope='User-authorized G1 and G2; no new training, embedding trials, detector calibration, or scientific acceptance threshold.',
        G1=dict(pairs=4712,site_triplets=6512,raw_shape='480 consecutive days;128 rows joint TimeWak or512 rows single-site',
            identity='Read retained native arrays or regenerate exactly and match v15 U/M and v17 C hashes;no new samples.',
            days='2025 scoring,84 prior+31 following;real2012-2020 and2025 separately',
            metrics=PRIMARY,lags=LAGS,season='Frozen1982-2011 climatological mean;no per-generated-table seasonal fit',
            difference_energy='raw daily increment MSE = residual increment MSE + fixed seasonal increment MSE + 2mean(residual_increment*seasonal_increment)',
            events='Full-context5-day episodes,merge<=2-day gaps;include complete events overlapping scoreyear at full duration;retain censored/undefined;pooled event distribution is conditional on complete events',
            contrasts='Signed M-U means and UM/UC/MC W1;MC-UC paired-table excess;historical/current real values are descriptive climate context,not iid target or tolerance',
            sample_unit='table;TimeWak sites share table IDs;TableMark16/15 share samples;all failures retained',
            uncertainty='1000 deterministic paired-table bootstrap;TableMark within identity;pointwise descriptive95%;no equivalence/multiplicity assurance',
            all_metrics=True),
        G2=dict(products={'weekly_2022':81,'weekly_2019':40},model_rows=363,models=MASKS,
            fixed='rank64,relative_penalty0.01;frozen basis,climate and observation masks;use saved candidate coefficients and exact original input',
            supports=catalog,weights='Fixed existing area weights;normalize within each support in float64;exact historical float32 normalization retained separately for replication',
            main='Triple27 is local only;pairwise1720/108/112;full ocean44219 includes observed cells,not hidden-only skill',
            metrics=['output_RMS_C','task_RMSE_change_C','original_RMSE_C','candidate_RMSE_C','observed_modified_values'],
            comparisons='Same product,year,support,weights,time;model B minus A. Observation masks change inference operator and available inputs,not pure missing fraction.',
            decomposition='delta_task_MSE = output_MSE + 2weighted_mean(original_error*output_delta)',
            unit='one product,not model row/week/gridcell;2022 and2019 separate;all detection failures remain',
            statistics='Descriptive paired census;no blanket ranking or unlicensed tolerance;three-repeat2022 andten-repeat2019 not pooled.'),
        execution=dict(timeout_seconds_per_command=2400,neural_device='cuda:1',neural_CPU_fallback=False,
            output_directory=str(OUT.relative_to(ROOT)),new_raw_products_retained=False),
        frozen_scientific_sources_unchanged=True))
    print('FROZEN',len(files),'sources',flush=True)
def check():
    cfg=read(CFG);assert sha(OUT/'source_manifest.json')==cfg['source_manifest_sha256']
    assert sha(__file__)==read(OUT/'source_manifest.json')['files'][str(Path(__file__).relative_to(ROOT))]['sha256']
    return cfg
def corr(prev,current):
    p=prev-prev.mean(0);q=current-current.mean(0);den=np.sqrt(np.sum(p*p,0)*np.sum(q*q,0))
    return np.divide(np.sum(p*q,0),den,out=np.full(den.shape,np.nan),where=den>0)
def diagnostics(q,site,dates=a.DATES,year=2025,old=None):
    dates=np.asarray(dates,dtype='datetime64[D]');ctx=s.context(site);years,months,doy=g.science.calendar(dates)
    ix=np.flatnonzero(years==year);n=q.shape[0];assert ix[0]>=84 and len(dates)-ix[-1]-1>=31
    x=q.T.astype(float)*ctx['scale'];season=ctx['mean'][doy];res=x-season[:,None]
    d=x[ix]-x[ix-1];dr=res[ix]-res[ix-1];ds=season[ix]-season[ix-1]
    raw_energy=np.mean(d*d,0);res_energy=np.mean(dr*dr,0);season_energy=np.mean(ds*ds);cross=2*np.mean(dr*ds[:,None],0)
    np.testing.assert_allclose(raw_energy,res_energy+season_energy+cross,atol=1e-11,rtol=1e-11)
    vals=dict(daily_change_RMS_C=np.sqrt(raw_energy),residual_daily_change_RMS_C=np.sqrt(res_energy),
        raw_daily_increment_MSE_C2=raw_energy,residual_daily_increment_MSE_C2=res_energy,
        seasonal_daily_increment_MSE_C2=np.full(n,season_energy),season_residual_cross_C2=cross,
        SST_mean_C=x[ix].mean(0),SST_std_C=x[ix].std(0),residual_std_C=res[ix].std(0))
    for lag in LAGS:
        vals[f'raw_lag{lag}_corr']=corr(x[ix-lag],x[ix])
        vals[f'residual_lag{lag}_corr']=corr(res[ix-lag],res[ix])
    mu=np.broadcast_to(ctx['mean'][:,None],(366,n));th=np.broadcast_to(ctx['threshold'][:,None],(366,n))
    member,_,events=g.science.mhw_events(dates,x,mu,th)
    starts=np.zeros(n);relevant=np.zeros(n);censored=np.zeros(n);complete=np.zeros(n);totaldur=np.zeros(n);lengths=[]
    for e in events:
        if e['end_index']<ix[0] or e['start_index']>ix[-1]:continue
        j=e['cell'];relevant[j]+=1;starts[j]+=ix[0]<=e['start_index']<=ix[-1]
        if e['censored']:censored[j]+=1
        else:complete[j]+=1;totaldur[j]+=e['duration_days'];lengths.append(e['duration_days'])
    vals.update(MHW_days=member[ix].sum(0)*365/len(ix),MHW_starts=starts,
        MHW_censored_event_count=censored,MHW_relevant_event_count=relevant,
        MHW_complete_mean_duration_days=np.divide(totaldur,complete,out=np.full(n,np.nan),where=complete>0),
        complete_event_duration_days=np.array(lengths,float))
    if old is not None:
        for key in ['daily_change_RMS_C','residual_lag1_corr','MHW_days','MHW_starts',
                    'MHW_censored_event_count','MHW_relevant_event_count','MHW_complete_mean_duration_days','SST_mean_C','SST_std_C']:
            np.testing.assert_allclose(vals[key],old[:,s.METRICS.index(key)],rtol=1e-11,atol=1e-11,equal_nan=True,err_msg=key)
    hist=np.bincount(np.array(lengths,int),minlength=len(dates)+1)
    payload=dict(event_duration_histogram=hist,full_daily_SST_mean_C=x.mean(1),
                 full_daily_residual_mean_C=res.mean(1),full_daily_SST_std_C=x.std(1),
                 MHW_probability=member[ix].mean(1))
    meta=dict(rows=n,score_days=len(ix),complete_events=len(lengths),censored_events=int(censored.sum()),
        relevant_events=int(relevant.sum()),sequences_without_complete_event=int(np.sum(complete==0)),
        sequences_without_relevant_event=int(np.sum(relevant==0)),
        sequence_metric_unit='sequence; durations pooled over complete events separately',energy_identity_max_abs=float(np.max(abs(raw_energy-res_energy-season_energy-cross))))
    return vals,payload,meta
def gen_run(method,device):
    check();start=time.monotonic();loader=s.Loader(method,device);control=c.Control.__new__(c.Control)
    control.method=method;control.engine=loader.engine
    selection=[r for r in read(c.OUT/'selection.json')['records'] if r['method']==method];done=0
    for r in selection:
        dest=record_folder(r)
        if (dest/'result.json').exists():raise RuntimeError('Refusing overwrite '+str(dest))
        old=read(ROOT/r['source_result']);ur,mr,mode=loader.get(old)
        cr=read(c.folder(r)/'metrics.json')
        native=c.folder(r)/'native_control.npz'
        if native.exists():
            assert sha(native)==cr['native_file_sha256']
            with np.load(native) as z:qr=z['control'].copy()
            cmode='read_retained'
        else:qr=control.generate(r);cmode='regenerated_exact_old_control'
        assert g.base.arrhash(qr)==cr['control_array_sha256']
        path=ROOT/r['v16_result']
        assert sha(path)==r['v16_result_sha256'] and sha(path.parent/'science.npz')==r['v16_science_sha256']
        assert sha(c.folder(r)/'science.npz')==cr['science_file_sha256']
        sites={};payload={}
        with np.load(path.parent/'science.npz') as before,np.load(c.folder(r)/'science.npz') as beforec:
            for site in (range(4) if method=='TimeWak' else [r['site']]):
                vals={};metas={}
                for kind,raw,oldkind,stored in [('U',ur,'unmarked',before),('M',mr,'marked',before),('C',qr,'control',beforec)]:
                    q=raw[:,:,site] if raw.ndim==3 else raw
                    vv,pp,mm=diagnostics(q,site,old=stored[f'site{site}_{oldkind}'])
                    vals[kind]=vv;metas[kind]=mm
                    np.testing.assert_allclose(pp['MHW_probability'],stored[f'site{site}_{oldkind}_MHW_probability'],rtol=0,atol=0)
                    for key,val in pp.items():payload[f'site{site}_{kind}_{key}']=val
                st=dict(moments={kind:{key:s.describe(val) for key,val in vv.items()} for kind,vv in vals.items()},meta=metas,
                    distances={key:{rel:s.distances(vals[left][key],vals[right][key]) for rel,left,right in REL} for key in vals['U']})
                sites[str(site)]=st
        dest.mkdir(parents=True)
        np.savez_compressed(dest/'curves.npz',**payload)
        dump(dest/'result.json',dict(method=method,site=r['site'],setting=r['setting'],index=r['index'],buyer=cr['buyer'],
            detection=cr['detection'],retrieval_UM=mode,retrieval_C=cmode,
            source_v15=r['source_result'],source_v16=r['v16_result'],source_v17=str((c.folder(r)/'metrics.json').relative_to(ROOT)),
            native_hashes={k:g.base.arrhash(z) for k,z in [('U',ur),('M',mr),('C',qr)]},
            sites=sites,curves_sha256=sha(dest/'curves.npz'),protocol_sha256=sha(CFG)))
        done+=1
        if done%50==0:print('G1',method,done,len(selection),round(time.monotonic()-start,1),'s',flush=True)
    dump(OUT/'execution'/f'G1_{method}.json',dict(status='COMPLETE',records=done,elapsed_seconds=time.monotonic()-start,
        native_hashes_matched=done*3,old_site_vectors_rechecked=sum(len(read(record_folder(r)/'result.json')['sites'])*3 for r in selection),
        new_trials=0,neural_device=device if method in ['TabWak','TimeWak'] else None))
    print('G1 DONE',method,done,flush=True)
def gen_references():
    check();orig=read(s.OUT/'references.json')['rows'];old_dates=np.load(g.core.REF/'dates.npy')
    old_q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r')
    new_dates=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'dates.npy') for y in [2024,2025,2026]])
    new_q=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'original.npy') for y in [2024,2025,2026]])
    out=[];payload={}
    with np.load(s.OUT/'references.npz') as prev:
        for r in orig:
            site,year,cell=r['site'],r['year'],r['cell'];dates,q=(new_dates,new_q) if year==2025 else (old_dates,old_q)
            first=np.datetime64(f'{year}-01-01')-np.timedelta64(84,'D')
            last=np.datetime64(f'{year+1}-01-01')+np.timedelta64(31,'D')
            keep=(dates>=first)&(dates<last);raw=np.asarray(q[keep,cell],np.int16)[None]
            assert g.base.arrhash(raw)==r['raw_array_sha256']
            vv,pp,mm=diagnostics(raw,site,dates[keep],year,prev[f'site{site}_y{year}'])
            for key,val in vv.items():out.append(dict(site=site,year=year,metric=key,**s.describe(val)))
            for key,val in pp.items():payload[f'site{site}_y{year}_{key}']=val
    csvwrite(OUT/'generation/real_annual_context.csv',out)
    np.savez_compressed(OUT/'generation/real_curves.npz',**payload)
    print('G1 REFERENCES',len(orig),len(out),flush=True)
def pod_run():
    check();start=time.monotonic();rep=dict(np.load(g.core.POD/'representation.npz'));model=dict(np.load(g.core.POD/'reconstruction_model.npz'))
    masks=dict(np.load(g.core.POD/'missing_masks.npz'));rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank]
    weights=rep['weights'];basis=(u/np.sqrt(weights)[:,None]).T;catalog=read(OUT/'pod_supports.json')
    supports=dict(np.load(OUT/'pod_supports.npz'));allrows=[];audits=[];weekly=[]
    for dataset,root in [('weekly_2022',g.OUT),('weekly_2019',ROOT/'results/rp1_boundary_validation_v14')]:
        state=g.load_state(dataset);truth=state['q'].T.astype(float)*state['scale'];clim=rep['climatology_C'][state['iso_weeks']-1]
        rs=[read(p) for p in sorted((root/'runs'/dataset).glob('*/r*/metrics.json'))];rs=[r for r in rs if r['status']=='computed']
        assert len(rs)==(81 if dataset=='weekly_2022' else 40)
        for maskname in MASKS:
            hidden=masks[maskname];obs=np.flatnonzero(~hidden);uo=u[obs];gram=uo.T@uo
            matrix=gram+float(model['relative_penalty'])*np.trace(gram)/rank*np.eye(rank)
            oc=np.linalg.solve(matrix,((truth[:,obs]-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            original=oc@basis+clim
            for r in rs:
                p=root/'reconstruction'/dataset/('pod_'+maskname)/f"{r['point']}_r{r['repeat']:03d}"
                old=read(p.with_suffix('.json'));assert sha(p.with_suffix('.npz'))==old['coefficients_sha256']
                with np.load(p.with_suffix('.npz')) as z:coef=z['coefficients']
                y=g.base.load_candidate(root/'runs'/dataset/r['point']/f"r{r['repeat']:03d}",state['q']).T.astype(float)*state['scale']
                observed=y[:,obs]-truth[:,obs]
                fresh=np.linalg.solve(matrix,((y[:,obs]-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
                np.testing.assert_allclose(coef,fresh,rtol=0,atol=2e-12)
                pred=coef@basis+clim
                legacy,_=g.base.metrics(pred,original,truth,hidden,weights,state['ref']['coordinates'])
                for key,val in legacy.items():np.testing.assert_allclose(val,old['metrics'][key],rtol=1e-9,atol=2e-12,err_msg=str(p)+key)
                assert np.count_nonzero(observed)==old['metrics']['observed_modified_values']
                audits.append(dict(dataset=dataset,point=r['point'],repeat=r['repeat'],model=maskname,coefficients_max_abs=float(abs(coef-fresh).max()),
                    old_metric_max_abs=float(max(abs(legacy[k]-old['metrics'][k]) for k in legacy)),observed_modified_values=int(np.count_nonzero(observed))))
                for entry in catalog:
                    if maskname not in entry['models']:continue
                    support=entry['support'];ix=supports[support+'_indices'];w=supports[support+'_weights']
                    diff=pred[:,ix]-original[:,ix];err=original[:,ix]-truth[:,ix]
                    outmse=diff*diff@w;cross=2*(err*diff@w);base=err*err@w;cand=(err+diff)**2@w
                    np.testing.assert_allclose(cand-base,outmse+cross,rtol=1e-7,atol=2e-12)
                    met=dict(output_RMS_C=float(np.sqrt(outmse.mean())),output_max_C=float(abs(diff).max()),
                        original_RMSE_C=float(np.sqrt(base.mean())),candidate_RMSE_C=float(np.sqrt(cand.mean())),
                        task_RMSE_change_C=float(np.sqrt(cand.mean())-np.sqrt(base.mean())),
                        output_MSE_C2=float(outmse.mean()),error_alignment_cross_C2=float(cross.mean()),
                        task_MSE_change_C2=float(cand.mean()-base.mean()))
                    head=dict(dataset=dataset,point=r['point'],method=r['method'],repeat=r['repeat'],model=maskname,support=support,
                        cells=len(ix),role=entry['role'],detected=r['detected'],observed_gate=r['observed_gate'],
                        observed_modified_values=int(np.count_nonzero(observed)),source_result=str(p.with_suffix('.json').relative_to(ROOT)))
                    allrows.append(dict(**head,**met))
                    for j,date in enumerate(state['dates']):
                        weekly.append(dict(dataset=dataset,point=r['point'],repeat=r['repeat'],model=maskname,support=support,date=str(date),
                            output_RMS_C=float(np.sqrt(outmse[j])),task_RMSE_change_C=float(np.sqrt(cand[j])-np.sqrt(base[j]))))
            print('G2',dataset,maskname,len(rs),round(time.monotonic()-start,1),'s',flush=True)
    csvwrite(OUT/'pod/scores.csv',allrows);csvwrite(OUT/'pod/weekly_scores.csv',weekly);csvwrite(OUT/'pod/replay_audit.csv',audits)
    dump(OUT/'execution/G2.json',dict(status='COMPLETE',products=121,model_rows=len(audits),support_rows=len(allrows),
        saved_coefficients_and_old_metrics_replayed=True,elapsed_seconds=time.monotonic()-start,new_training=False))
    print('G2 DONE',len(audits),len(allrows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','generation','references','pod']);p.add_argument('--method');p.add_argument('--device',default='cuda:1')
    args=p.parse_args()
    if args.stage=='freeze':freeze()
    elif args.stage=='generation':gen_run(args.method,args.device)
    elif args.stage=='references':gen_references()
    else:pod_run()
