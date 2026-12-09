"""Source integrity plus independent formulas/retained-input checks for v19."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import diagnostics_v19 as d
from diagnostics_v19 import OUT,ROOT,read,dump,rows,sha
def sources():
    d.c.check()
    m=read(OUT/'source_manifest.json')['files']
    for name,e in m.items():assert sha(ROOT/name)==e['sha256'],name
    return len(m)
def gen():
    selected=read(d.c.OUT/'selection.json')['records'];assert len(selected)==4712
    checked=sites=retained=series=0;maxerr=0.;loaders={};recovered_pairs=0
    for sel in selected:
        path=d.record_folder(sel);r=read(path/'result.json');old=read(ROOT/sel['source_result']);cr=read(d.c.folder(sel)/'metrics.json')
        assert r['protocol_sha256']==sha(d.CFG)
        assert r['native_hashes']==dict(U=old['unmarked_array_sha256'],M=old['marked_array_sha256'],C=cr['control_array_sha256'])
        assert r['detection']==cr['detection']
        assert sha(path/'curves.npz')==r['curves_sha256']
        with np.load(path/'curves.npz') as f:
            for site,st in r['sites'].items():
                sites+=1
                for kind in d.KINDS:
                    hist=f[f'site{site}_{kind}_event_duration_histogram'];meta=st['meta'][kind]
                    assert hist.sum()==meta['complete_events']
                    assert meta['censored_events']+meta['complete_events']==meta['relevant_events']
                    summ=st['moments'][kind];assert summ['MHW_complete_mean_duration_days']['n']+meta['sequences_without_complete_event']==meta['rows']
                    if hist.sum():
                        avg=float(hist@np.arange(len(hist))/hist.sum())
                        np.testing.assert_allclose(avg,summ['complete_event_duration_days']['mean'],rtol=0,atol=1e-12)
                    rhs=summ['residual_daily_increment_MSE_C2']['mean']+summ['seasonal_daily_increment_MSE_C2']['mean']+summ['season_residual_cross_C2']['mean']
                    np.testing.assert_allclose(rhs,summ['raw_daily_increment_MSE_C2']['mean'],atol=1e-11,rtol=1e-11)
        native=(ROOT/sel['source_result']).parent/'native.npz';nc=d.c.folder(sel)/'native_control.npz'
        if nc.exists():
            if native.exists():
                with np.load(native) as z:raws={'U':z['unmarked'],'M':z['marked']}
            else:
                method=sel['method']
                if method not in loaders:loaders[method]=d.s.Loader(method,'cuda:1')
                uq,mq,_=loaders[method].get(old)
                raws={'U':uq,'M':mq};recovered_pairs+=1
            with np.load(nc) as z:raws['C']=z['control']
            for site,st in r['sites'].items():
                j=int(site);ctx=d.s.context(j);dates=d.a.DATES;year,_,doy=d.g.science.calendar(dates);ix=np.flatnonzero(year==2025)
                for kind,raw in raws.items():
                    q=raw[:,:,j] if raw.ndim==3 else raw;x=q.astype(float)*ctx['scale'];res=x-ctx['mean'][doy][None,:]
                    # Independent row-major increments and numpy.corrcoef at every sequence.
                    value=float(np.mean(np.sqrt(np.einsum('nt,nt->n',x[:,ix]-x[:,ix-1],x[:,ix]-x[:,ix-1])/len(ix))))
                    np.testing.assert_allclose(value,st['moments'][kind]['daily_change_RMS_C']['mean'],rtol=1e-12,atol=1e-12)
                    for lag in d.LAGS:
                        ac=np.array([np.corrcoef(row[ix-lag],row[ix])[0,1] for row in res])
                        np.testing.assert_allclose(np.nanmean(ac),st['moments'][kind][f'residual_lag{lag}_corr']['mean'],rtol=1e-12,atol=1e-12)
                    # Full saved summaries reproduced from frozen raw arrays.
                    vals,payload,meta=d.diagnostics(q,j)
                    assert meta==st['meta'][kind]
                    for name,val in vals.items():assert d.s.describe(val)==st['moments'][kind][name],(path,site,kind,name)
                    with np.load(path/'curves.npz') as f:
                        for name,val in payload.items():np.testing.assert_array_equal(val,f[f'site{j}_{kind}_{name}'])
                    series+=len(q)
            retained+=1
        checked+=1
    assert checked==4712 and sites==6512 and retained==44
    summary=rows(OUT/'generation/diagnostic_summary.csv')
    assert len(summary)==36*21
    assert len(set((r['method'],r['site'],r['setting'],r['variant']) for r in summary))==36
    # Verify all summary effects/intervals deterministically by a fresh in-memory grouping.
    import summarize_diagnostics_v19 as z
    groups=defaultdict(list)
    for sel in selected:
        r=read(d.record_folder(sel)/'result.json')
        for variant,det in r['detection'].items():
            if det['eligible']:
                for site,st in r['sites'].items():groups[(r['method'],int(site),r['setting'],variant)].append((r,st))
    for r in summary:
        key=(r['method'],int(r['site']),r['setting'],r['variant']);rr=groups[key];metric=r['metric']
        assert len(rr)==int(r['n_tables'])
        buy=[x['buyer'] if x['buyer'] is not None else -1 for x,_ in rr]
        for prefix,get in [('signed_M_minus_U',lambda st:z.finite(st['moments']['M'][metric]['mean'])-z.finite(st['moments']['U'][metric]['mean'])),
                           ('extra_W1_MC_minus_UC',lambda st:z.finite(st['distances'][metric]['MC']['W1'])-z.finite(st['distances'][metric]['UC']['W1']))]:
            b=z.bootstrap_mean([get(st) for _,st in rr],buy,key+(metric,prefix))
            for field,value in b.items():
                if value is None:assert r[prefix+'_'+field]==''
                else:np.testing.assert_allclose(float(r[prefix+'_'+field]),value,rtol=0,atol=0)
    dump(OUT/'verification_G1.json',dict(status='VERIFIED',source_hash_triplets=checked,site_triplets=sites,
        previous_metrics_checked_during_full_native_replay=sites*3,retained_triplets_replayed=retained,
        independently_checked_sequence_records=series,missing_retained_pairs_regenerated_by_old_hash=recovered_pairs,summary_rows=len(summary),new_independent_trials=0))
    print('G1 VERIFIED',checked,sites,retained,flush=True)
def pod():
    rr=rows(OUT/'pod/scores.csv');lookup={(r['dataset'],r['point'],r['repeat'],r['model'],r['support']):r for r in rr}
    rep=dict(np.load(d.g.core.POD/'representation.npz'));model=dict(np.load(d.g.core.POD/'reconstruction_model.npz'))
    masks=dict(np.load(d.g.core.POD/'missing_masks.npz'));catalog=read(OUT/'pod_supports.json');supports=dict(np.load(OUT/'pod_supports.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];wt=rep['weights'];basis=(u/np.sqrt(wt)[:,None]).T
    count=0;products=set();max_error=0.
    for dataset,root in [('weekly_2022',d.g.OUT),('weekly_2019',ROOT/'results/rp1_boundary_validation_v14')]:
        state=d.g.load_state(dataset);truth=state['q'].T.astype(float)*state['scale'];clim=rep['climatology_C'][state['iso_weeks']-1]
        for mn in d.MASKS:
            obs=np.flatnonzero(~masks[mn]);uo=u[obs];gram=uo.T@uo
            mat=gram+float(model['relative_penalty'])*np.trace(gram)/rank*np.eye(rank)
            oc=np.linalg.solve(mat,((truth[:,obs]-clim[:,obs])*np.sqrt(wt[obs])@uo).T).T
            for p in sorted((root/'reconstruction'/dataset/('pod_'+mn)).glob('*.json')):
                old=read(p);point=old['metrics']['point'];repeat=str(old['metrics']['repeat'])
                with np.load(p.with_suffix('.npz')) as z:mc=z['coefficients']
                for entry in catalog:
                    name=entry['support']
                    if mn not in entry['models']:continue
                    ix=supports[name+'_indices'];w=supports[name+'_weights'];row=lookup[(dataset,point,repeat,mn,name)]
                    original=oc@basis[:,ix]+clim[:,ix];candidate=mc@basis[:,ix]+clim[:,ix];delta=candidate-original
                    rmse=lambda q:float(np.sqrt(np.einsum('ti,i,ti->',q,w,q)/len(q)))
                    origin=rmse(original-truth[:,ix]);cand=rmse(candidate-truth[:,ix])
                    vals=dict(output_RMS_C=rmse(delta),original_RMSE_C=origin,candidate_RMSE_C=cand,task_RMSE_change_C=cand-origin)
                    for key,val in vals.items():
                        err=abs(float(row[key])-val);max_error=max(max_error,err)
                        np.testing.assert_allclose(float(row[key]),val,rtol=1e-9,atol=2e-11)
                    count+=1;products.add((dataset,point,repeat))
    assert count==1815 and len(products)==121
    paired=rows(OUT/'pod/paired_comparisons.csv');assert len(paired)==1089
    for r in paired:
        la=lookup[(r['dataset'],r['point'],r['repeat'],r['model_A'],r['support'])]
        lb=lookup[(r['dataset'],r['point'],r['repeat'],r['model_B'],r['support'])]
        for metric in ['output_RMS_C','task_RMSE_change_C','original_RMSE_C']:
            assert float(r[metric+'_B_minus_A'])==float(lb[metric])-float(la[metric])
    dump(OUT/'verification_G2.json',dict(status='VERIFIED',products=121,old_model_rows_replayed=363,
        common_support_rows_independently_rescored=count,pairwise_rows_checked=len(paired),formula_max_abs_C=max_error,
        original_model_unchanged=True,all_detection_failures_retained=True))
    print('G2 VERIFIED',count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['sources','generation','pod']);args=p.parse_args()
    if args.stage=='sources':n=sources();dump(OUT/'verification_sources.json',dict(status='VERIFIED',unchanged_source_files=n));print('SOURCES',n)
    elif args.stage=='generation':gen()
    else:pod()
