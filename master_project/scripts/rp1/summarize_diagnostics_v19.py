"""Summaries for frozen G1/G2 diagnostics; all configurations retained."""
from collections import defaultdict
import hashlib
import itertools
import numpy as np
import diagnostics_v19 as d
from diagnostics_v19 import ROOT,OUT,read,dump,rows,csvwrite
def finite(x):return np.nan if x is None or x=='' else float(x)
def bootstrap_mean(values,buyers,key):
    x=np.array(values,float);buyers=np.array(buyers);ok=np.isfinite(x);x=x[ok];buyers=buyers[ok]
    if not len(x):return dict(n=0,mean=None,low=None,high=None)
    rng=np.random.default_rng(19041+int(hashlib.sha256(str(key).encode()).hexdigest()[:8],16))
    if key[0]=='TableMark':
        boot=sum(np.mean(buyers==b)*rng.choice(x[buyers==b],size=(1000,np.sum(buyers==b))).mean(1) for b in np.unique(buyers))
    else:boot=rng.choice(x,size=(1000,len(x))).mean(1)
    return dict(n=len(x),mean=float(x.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)))
def gen_summary():
    groups=defaultdict(list);paths=sorted((OUT/'generation/runs').glob('*/*/*/r*/result.json'))
    assert len(paths)==4712,len(paths)
    for path in paths:
        r=read(path);assert d.sha(path.parent/'curves.npz')==r['curves_sha256']
        for variant,det in r['detection'].items():
            if not det['eligible']:continue
            for site,st in r['sites'].items():
                groups[(r['method'],int(site),r['setting'],variant)].append((r,st,det))
    background=rows(OUT/'generation/real_annual_context.csv');summary=[];meta=[];events=[];curves=[]
    for key,records in sorted(groups.items()):
        method,site,setting,variant=key;head=dict(method=method,site=site,setting=setting,variant=variant,n_tables=len(records),
            physical_table_rows=128 if method=='TimeWak' else 512,observed_detection_gate=sum(det['observed_gate'] for _,_,det in records))
        buyers=[r['buyer'] if r['buyer'] is not None else -1 for r,_,_ in records]
        for metric in records[0][1]['moments']['U']:
            out=dict(**head,metric=metric,metric_sampling_unit='complete event within table' if metric=='complete_event_duration_days' else 'sequence within table')
            means={}
            for kind in d.KINDS:
                means[kind]=np.array([finite(st['moments'][kind][metric]['mean']) for _,st,_ in records])
                valid=means[kind][np.isfinite(means[kind])]
                out.update({kind+'_valid_tables':len(valid),kind+'_mean':float(valid.mean()) if len(valid) else None,
                    kind+'_table_q10':float(np.quantile(valid,.1)) if len(valid) else None,
                    kind+'_table_q90':float(np.quantile(valid,.9)) if len(valid) else None,
                    kind+'_mean_within_table_q50':float(np.nanmean([finite(st['moments'][kind][metric]['q50']) for _,st,_ in records])) if len(valid) else None})
            dd={}
            for rel,_,_ in d.REL:
                dd[rel]=np.array([finite(st['distances'][metric][rel]['W1']) for _,st,_ in records])
                ok=dd[rel][np.isfinite(dd[rel])]
                out.update({rel+'_W1_mean':float(ok.mean()) if len(ok) else None,rel+'_valid_tables':len(ok)})
            for name,values in [('signed_M_minus_U',means['M']-means['U']),('extra_W1_MC_minus_UC',dd['MC']-dd['UC'])]:
                b=bootstrap_mean(values,buyers,key+(metric,name))
                out.update({name+'_'+k:v for k,v in b.items()})
            real=[r for r in background if int(r['site'])==site and r['metric']==metric]
            old=[finite(r['mean']) for r in real if int(r['year'])!=2025];old=np.array(old);old=old[np.isfinite(old)]
            cur=[finite(r['mean']) for r in real if int(r['year'])==2025]
            out.update(historical_valid_years=len(old),historical_min=float(min(old)) if len(old) else None,
                historical_max=float(max(old)) if len(old) else None,historical_mean=float(np.mean(old)) if len(old) else None,
                real2025=cur[0] if cur and np.isfinite(cur[0]) else None,
                interpretation='Fixed-model conditional table diagnostics;real years are non-iid climate context;pointwise CI,not equivalence or quality acceptance')
            summary.append(out)
        for kind in d.KINDS:
            ms=[st['meta'][kind] for _,st,_ in records];nr=sum(x['rows'] for x in ms)
            meta.append(dict(**head,kind=kind,sequence_records=nr,
                complete_events=sum(x['complete_events'] for x in ms),censored_events=sum(x['censored_events'] for x in ms),
                relevant_events=sum(x['relevant_events'] for x in ms),
                no_complete_event_sequences=sum(x['sequences_without_complete_event'] for x in ms),
                no_relevant_event_sequences=sum(x['sequences_without_relevant_event'] for x in ms),
                no_complete_event_fraction=sum(x['sequences_without_complete_event'] for x in ms)/nr,
                censored_fraction=sum(x['censored_events'] for x in ms)/sum(x['relevant_events'] for x in ms) if sum(x['relevant_events'] for x in ms) else None))
            hist=[];daily=[]
            for r,_,_ in records:
                with np.load(d.record_folder(r)/'curves.npz') as f:
                    h=f[f'site{site}_{kind}_event_duration_histogram'].astype(float);hist.append(h/h.sum() if h.sum() else np.full(len(h),np.nan))
                    daily.append(f[f'site{site}_{kind}_full_daily_SST_mean_C'])
            hh=np.array(hist);ok=np.isfinite(hh).all(1);law=hh[ok].mean(0) if ok.any() else np.full(hh.shape[1],np.nan)
            for duration,p in enumerate(law):
                if np.isfinite(p) and p>0:events.append(dict(**head,kind=kind,duration_days=duration,mean_table_probability=float(p),valid_tables=int(ok.sum())))
            ensemble=np.array(daily);ctx=d.s.context(site);_,_,doy=d.g.science.calendar(d.a.DATES)
            for j,date in enumerate(d.a.DATES):
                curves.append(dict(**head,kind=kind,date=str(date),SST_table_mean_C=float(ensemble[:,j].mean()),
                    SST_table_q10_C=float(np.quantile(ensemble[:,j],.1)),SST_table_q90_C=float(np.quantile(ensemble[:,j],.9)),
                    frozen_seasonal_C=float(ctx['mean'][doy[j]])))
    csvwrite(OUT/'generation/diagnostic_summary.csv',summary);csvwrite(OUT/'generation/event_completeness.csv',meta)
    csvwrite(OUT/'generation/event_duration_laws.csv',events);csvwrite(OUT/'generation/ensemble_curves.csv',curves)
    dump(OUT/'generation/summary.json',dict(physical_triplets=len(paths),site_triplets=sum(len(read(p)['sites']) for p in paths),
        statistical_groups=len(groups),metric_rows=len(summary),event_rows=len(events),curve_rows=len(curves),new_independent_trials=0,
        CI='1000 paired-table bootstrap;withinidentity forTableMark;pointwise descriptive'))
    print('G1 SUMMARIZED',len(summary),flush=True)
def pod_summary():
    raw=rows(OUT/'pod/scores.csv');lookup={(r['dataset'],r['point'],r['repeat'],r['model'],r['support']):r for r in raw}
    products=sorted(set((r['dataset'],r['point'],r['repeat']) for r in raw));assert len(products)==121
    pairrows=[]
    for dataset,point,repeat in products:
        for i,j in itertools.combinations(range(3),2):
            ma,mb=d.MASKS[i],d.MASKS[j]
            la=lookup[(dataset,point,repeat,ma,'original_'+ma)]
            lb=lookup[(dataset,point,repeat,mb,'original_'+mb)]
            for support in ['triple_hidden',f'pair_{i}{j}_hidden','full_ocean']:
                ra=lookup[(dataset,point,repeat,ma,support)];rb=lookup[(dataset,point,repeat,mb,support)]
                out=dict(dataset=dataset,point=point,repeat=repeat,method=ra['method'],model_A=ma,model_B=mb,
                    support=support,cells=int(ra['cells']),observed_gate=ra['observed_gate'],
                    A_observed_modified_values=int(ra['observed_modified_values']),B_observed_modified_values=int(rb['observed_modified_values']))
                for metric in ['output_RMS_C','task_RMSE_change_C','original_RMSE_C']:
                    va,vb=float(ra[metric]),float(rb[metric]);old=float(lb[metric])-float(la[metric])
                    out.update({metric+'_A':va,metric+'_B':vb,metric+'_B_minus_A':vb-va,
                        metric+'_own_support_B_minus_A':old,
                        metric+'_strict_sign_reversal_vs_own':bool(abs(old)>1e-12 and abs(vb-va)>1e-12 and old*(vb-va)<0)})
                pairrows.append(out)
    csvwrite(OUT/'pod/paired_comparisons.csv',pairrows)
    groups=defaultdict(list)
    for r in raw:groups[(r['dataset'],r['method'],r['point'],r['model'],r['support'])].append(r)
    sums=[]
    for key,rs in sorted(groups.items()):
        head=dict(zip(['dataset','method','point','model','support'],key));head.update(n_products=len(rs),cells=int(rs[0]['cells']),observed_gate=sum(r['observed_gate']=='True' for r in rs))
        for metric in ['output_RMS_C','task_RMSE_change_C','original_RMSE_C','candidate_RMSE_C','output_MSE_C2','error_alignment_cross_C2','task_MSE_change_C2']:
            xx=np.array([float(r[metric]) for r in rs]);head.update({metric+'_mean':float(xx.mean()),metric+'_min':float(xx.min()),metric+'_max':float(xx.max())})
        sums.append(head)
    csvwrite(OUT/'pod/configuration_summary.csv',sums)
    bypair=defaultdict(list)
    for r in pairrows:bypair[(r['dataset'],r['model_A'],r['model_B'],r['support'])].append(r)
    descriptions=[]
    for key,rs in sorted(bypair.items()):
        out=dict(zip(['dataset','model_A','model_B','support'],key));out.update(n_products=len(rs),cells=rs[0]['cells'])
        for metric in ['output_RMS_C','task_RMSE_change_C']:
            x=np.array([r[metric+'_B_minus_A'] for r in rs])
            out.update({metric+'_B_gt_A':int(np.sum(x>1e-12)),metric+'_A_gt_B':int(np.sum(x< -1e-12)),metric+'_numerical_ties':int(np.sum(abs(x)<=1e-12)),
                metric+'_sign_reversals_vs_own':sum(r[metric+'_strict_sign_reversal_vs_own'] for r in rs)})
        out['interpretation']='Coverage counts across heterogeneous configurations,not a method superiority probability'
        descriptions.append(out)
    csvwrite(OUT/'pod/support_sensitivity.csv',descriptions)
    dump(OUT/'pod/summary.json',dict(products=len(products),source_model_rows=363,support_score_rows=len(raw),paired_support_rows=len(pairrows),
        configuration_rows=len(sums),different_mask_comparison_scope='Same support,weights,product,date;both observation input and fitted observation operator differ',
        numerical_tie_C=1e-12,not_a_scientific_tolerance=True))
    print('G2 SUMMARIZED',len(sums),len(pairrows),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generation','pod']);args=p.parse_args()
    if args.stage=='generation':gen_summary()
    else:pod_summary()
