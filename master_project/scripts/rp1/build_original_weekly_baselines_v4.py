#!/usr/bin/env python3
"""Train-only weekly SST POD/ridge forecast and fixed-POD gap-filling baselines.

No watermarks, future fitting, DINEOF reproduction claim, or RP2 work. Public
forecast() and reconstruct() accept only observed input arrays and saved models.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import argparse, csv, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import scan_baseline_parameters_v3 as b
import expand_regions_events_v3 as regions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/rp1_original_weekly_baselines_v4'
REG = ROOT/'configs/rp1/rp1_original_weekly_baselines_v4.json'
SOURCE = ROOT/'data/processed/oisst_train_original.nc'
TR = np.arange(1,1044)
VA = np.arange(1044,1253)
TE = np.arange(1253,1617)
RANKS = [16,32,64]
ALPHAS = [.001,.1,10.]
LAMBDAS = [.0001,.01,1.]
LAGS = 8

def log(s): print(datetime.now(timezone.utc).isoformat(),s,flush=True)
def dump(p,x): b.dump(p,x)
def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'complete.json').exists(), 'Already complete; preserve outputs'
    if REG.exists():
        assert b.sha(REG)==(OUT/'registry.sha256').read_text().strip();return
    cfg=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        status='FIXED_BEFORE_MODEL_FITTING_AND_TEST_SCORING',source=str(SOURCE.relative_to(ROOT)),
        source_sha256=b.sha(SOURCE),ocean_indices_sha256=b.sha(b.ARRAYS/'ocean_indices.npy'),
        source_script_sha256=b.sha(Path(__file__)),train_indices=[1,1044],validation_indices=[1044,1253],test_indices=[1253,1617],
        dates=dict(train=['1990-01-07','2009-12-27'],validation=['2010-01-03','2013-12-29'],test=['2014-01-05','2020-12-20']),
        scope='Original weekly OI.v2 only; 44219 frozen ocean cells, current 364-week extension interval, not an unseen independent confirmation',
        climatology='Per-cell mean by ISO week fitted to train only; ISO week 53 uses train week 53 if available, otherwise week 52',
        pod='Train-only cosine-latitude weighted anomaly snapshot POD; no centering or normalization fitted to validation/test',
        forecast=dict(leads_weeks=[1,4,8],history_weeks=LAGS,ranks=RANKS,ridge_relative_penalties=ALPHAS,
          methods=['persistence','train_seasonal_climatology','POD_direct_ridge'],
          selection='lowest validation global area-weighted field MSE separately for each lead; tie lower rank then stronger penalty',
          targets='All 364 test target weeks for every lead; origins precede targets. History can use previous observed validation/test weeks, never future values',
          train_rule='Every history and target index is within training period; direct separate model per lead; train feature mean/std and target score std only'),
        reconstruction=dict(ranks=RANKS,relative_penalties=LAMBDAS,
          random_hidden_fractions=[.2,.5],mask_seeds=[11,23,37],
          contiguous_blocks=[dict(id='block_nino34',lat=[-5,5],lon=[190,240]),dict(id='block_wtio',lat=[-10,10],lon=[50,70]),dict(id='block_tna',lat=[5,25],lon=[305,345])],
          methods=['train_seasonal_climatology','regularized_gappy_POD'],
          selection='lowest arithmetic mean of per-mask validation hidden-cell area-weighted MSE, same rank/penalty for all nine masks',
          observation='Masks fixed before scoring, differ across seeds, held fixed through time; fit coefficients using current observed cells only; simulate gaps in already interpolated OISST',
          not_claimed='Not original DINEOF iterative refitting or moving-mask DSOVT; no daily data'),
        metrics=['area_weighted_RMSE_C','area_weighted_MAE_C','bias_C','anomaly_correlation_against_train_climatology','per_week_error','seven_region_error'],
        judgement='No final science pass/fail tolerance; this run establishes Original model and target references',RP2=False,watermark_evaluation=False)
    dump(REG,cfg);(OUT/'registry.sha256').write_text(b.sha(REG)+'\n');log('Registered design')

def load():
    assert b.sha(SOURCE)==json.loads(REG.read_text())['source_sha256']
    idx=np.load(b.ARRAYS/'ocean_indices.npy')
    with b.netCDF4.Dataset(SOURCE) as nc:
        v=nc['sst'];v.set_auto_maskandscale(False)
        x=np.asarray(v[:1617]).reshape(1617,-1)[:,idx].astype(float)*.01
        lat=np.asarray(nc['lat'][:]);lon=np.asarray(nc['lon'][:]);t=nc['time']
        dates=b.netCDF4.num2date(t[:1617],t.units,only_use_cftime_datetimes=False)
    with b.netCDF4.Dataset(ROOT/'data/lsmask.nc') as nc:
        assert np.array_equal(np.flatnonzero(np.asarray(nc['mask'][0]).ravel()==1),idx)
    expected=np.load(b.ARRAYS/'eval_anomalies.npy',mmap_mode='r')[:,:364]
    assert np.array_equal(x[TE].T-np.load(b.ARRAYS/'train_mean.npy')[:,None],expected)
    assert np.isfinite(x).all() and len(idx)==44219
    weeks=np.array([d.isocalendar()[1]-1 for d in dates])
    coords=np.column_stack([lat[idx//360],lon[idx%360]])
    w=np.cos(np.deg2rad(coords[:,0]))
    d=dict(idx=idx,lat=lat,lon=lon)
    selections={'global':np.ones(len(idx),bool)}
    for rr in regions.REGIONS: selections[rr['id']]=regions.weights(d,rr)[0]
    return x,weeks,np.array([str(d)[:10] for d in dates]),coords,w,idx,selections

def fit_representation(x,weeks,w):
    clim=np.empty((53,x.shape[1]))
    for k in range(53):
        rows=TR[weeks[TR]==k]
        if not len(rows): rows=TR[weeks[TR]==51]
        clim[k]=x[rows].mean(axis=0)
    a=x-clim[weeks]; aw=a[TR]*np.sqrt(w)
    gram=aw@aw.T
    values,v=eigh(gram,subset_by_index=[len(TR)-max(RANKS),len(TR)-1])
    order=np.argsort(values)[::-1];values=values[order];v=v[:,order]
    u=(aw.T@v)/np.sqrt(values)
    assert np.max(abs(u.T@u-np.eye(max(RANKS))))<1e-8
    scores=(a*np.sqrt(w))@u
    np.savez_compressed(OUT/'representation.npz',climatology_C=clim,U_area_weighted=u,weights=w,eigenvalues=values,train_indices=TR)
    dump(OUT/'representation_diagnostics.json',dict(orthogonality_max_error=float(np.max(abs(u.T@u-np.eye(max(RANKS))))),
        train_anomaly_variance_explained={str(r):float(values[:r].sum()/np.trace(gram)) for r in RANKS},train_only=True))
    return clim,a,u,scores

def lag_features(scores,origins,r):
    return np.concatenate([scores[origins-j,:r] for j in range(LAGS)],axis=1)

def fit_forecast(scores,h,r,alpha):
    targets=TR[TR>=TR[0]+LAGS-1+h]; origins=targets-h
    history=origins[:,None]-np.arange(LAGS)
    assert history.min()>=TR.min() and targets.max()<=TR.max() and np.all(history.max(axis=1)<targets)
    f=lag_features(scores,origins,r); mean=f.mean(axis=0);std=f.std(axis=0);std[std<1e-10]=1
    xs=(f-mean)/std; xs=np.column_stack([xs,np.ones(len(xs))])
    ys_std=scores[TR,:r].std(axis=0);ys_std[ys_std<1e-10]=1
    yy=scores[targets,:r]/ys_std
    g=xs.T@xs;penalty=alpha*np.trace(g[:-1,:-1])/(g.shape[0]-1)
    reg=np.eye(g.shape[0])*penalty;reg[-1,-1]=0
    beta=np.linalg.solve(g+reg,xs.T@yy)
    return dict(rank=r,lead=h,feature_mean=mean,feature_std=std,target_std=ys_std,beta=beta,
                ridge_relative_penalty=alpha,train_target_indices=targets)

def forecast_coefficients(model,scores,origins):
    xs=(lag_features(scores,origins,int(model['rank']))-model['feature_mean'])/model['feature_std']
    return np.column_stack([xs,np.ones(len(xs))])@model['beta']*model['target_std']

def forecast(history_C,history_iso_weeks,target_iso_weeks,representation,model):
    """Input (sample, 8, ocean_cell), oldest first; output SST, no targets read.

    ISO week inputs are one-based; target calendar is known at forecast time.
    representation/model can be loaded with np.load(...). Caller supplies observed
    history only; model lead specifies which future target dates to request.
    """
    assert history_C.shape[1]==LAGS
    r=int(model['rank']);clim=representation['climatology_C'];u=representation['U_area_weighted'][:,:r]
    a=history_C-clim[np.asarray(history_iso_weeks)-1]
    sc=(a*np.sqrt(representation['weights']))@u
    features=np.concatenate([sc[:,-1-j,:] for j in range(LAGS)],axis=1)
    xs=(features-model['feature_mean'])/model['feature_std']
    z=np.column_stack([xs,np.ones(len(xs))])@model['beta']*model['target_std']
    return z@(u/np.sqrt(representation['weights'])[:,None]).T+clim[np.asarray(target_iso_weeks)-1]

def reconstruct(observed_C,observed_indices,iso_weeks,representation,model):
    """Input only available cells (time, observed_cell); hidden targets unavailable."""
    r=int(model['rank']);lam=float(model['relative_penalty']);w=representation['weights'];u=representation['U_area_weighted'][:,:r]
    o=np.asarray(observed_indices);uo=u[o];g=uo.T@uo;penalty=lam*np.trace(g)/r
    a=(observed_C-representation['climatology_C'][np.asarray(iso_weeks)-1][:,o])*np.sqrt(w[o])
    coef=np.linalg.solve(g+penalty*np.eye(r),(a@uo).T).T
    return coef@(u/np.sqrt(w)[:,None]).T+representation['climatology_C'][np.asarray(iso_weeks)-1]

def metric_rows(pred,truth,clim,weights,selections,context,hidden=None):
    rows=[]
    for region,sel0 in selections.items():
        sel=sel0 if hidden is None else sel0&hidden
        if not np.any(sel):
            rows.append(dict(**context,region=region,cells=0,weeks=len(truth),RMSE_C=None,MAE_C=None,bias_C=None,anomaly_correlation=None));continue
        w=weights[sel];w=w/w.sum();e=pred[:,sel]-truth[:,sel]
        pa=pred[:,sel]-clim[:,sel];ta=truth[:,sel]-clim[:,sel]
        # Weighted pooled anomaly pattern correlation, explicitly centered.
        pa=pa-(pa@w).mean();ta=ta-(ta@w).mean()
        den=np.sqrt(np.mean(pa**2@w)*np.mean(ta**2@w))
        corr=float(np.mean(pa*ta@w)/den) if den>1e-15 else None
        rows.append(dict(**context,region=region,cells=int(sel.sum()),weeks=len(truth),RMSE_C=float(np.sqrt(np.mean(e**2@w))),
           MAE_C=float(np.mean(abs(e)@w)),bias_C=float(np.mean(e@w)),anomaly_correlation=corr))
    return rows

def per_week(pred,truth,w,dates,context,hidden=None):
    if hidden is not None: pred=pred[:,hidden];truth=truth[:,hidden];w=w[hidden]
    w=w/w.sum();e=pred-truth
    return [dict(**context,date=str(d),RMSE_C=float(r),MAE_C=float(m),bias_C=float(bias)) for d,r,m,bias in zip(dates,np.sqrt(e**2@w),abs(e)@w,e@w)]

def run_forecasts(x,weeks,dates,w,clim,a,u,scores,selections):
    choices=[];metrics=[];weekly=[];selection=[]
    valnorm=np.sum(a[VA]**2*w,axis=1)
    for h in [1,4,8]:
        best=None
        for r in RANKS:
            residual=valnorm-np.sum(scores[VA,:r]**2,axis=1)
            for alpha in ALPHAS:
                model=fit_forecast(scores,h,r,alpha); pred=forecast_coefficients(model,scores,VA-h)
                mse=float(np.mean(residual+np.sum((pred-scores[VA,:r])**2,axis=1))/w.sum())
                selection.append(dict(lead_weeks=h,rank=r,relative_penalty=alpha,validation_RMSE_C=float(np.sqrt(mse))))
                key=(mse,r,-alpha)
                if best is None or key<best[0]:best=(key,model)
        model=best[1];np.savez_compressed(OUT/f'forecast_h{h}_model.npz',**model)
        choices.append(dict(lead_weeks=h,rank=model['rank'],relative_penalty=model['ridge_relative_penalty'],validation_RMSE_C=float(np.sqrt(best[0][0]))))
        pred=forecast_coefficients(model,scores,TE-h)@(u[:,:model['rank']]/np.sqrt(w)[:,None]).T+clim[weeks[TE]]
        np.savez_compressed(OUT/f'forecast_h{h}_predictions.npz',predicted_SST_C=pred,target_indices=TE,origin_indices=TE-h)
        for name,p in [('persistence',x[TE-h]),('train_seasonal_climatology',clim[weeks[TE]]),('POD_direct_ridge',pred)]:
            ctx=dict(task='forecast',method=name,lead_weeks=h)
            metrics+=metric_rows(p,x[TE],clim[weeks[TE]],w,selections,ctx)
            weekly+=per_week(p,x[TE],w,dates[TE],ctx)
        # Validate public inference interface on first three test targets.
        rep=np.load(OUT/'representation.npz');selected=np.load(OUT/f'forecast_h{h}_model.npz')
        history=(TE[:3]-h)[:,None]-np.arange(LAGS-1,-1,-1)
        via_api=forecast(x[history],weeks[history]+1,weeks[TE[:3]]+1,rep,selected)
        assert np.allclose(via_api,pred[:3],atol=1e-10,rtol=0)
        log(f'Forecast h={h}: {choices[-1]} test RMSE={metrics[-8]["RMSE_C"]:.5f}')
    write_csv(OUT/'forecast_validation_grid.csv',selection);write_csv(OUT/'forecast_metrics.csv',metrics);write_csv(OUT/'forecast_per_week.csv',weekly)
    dump(OUT/'forecast_selected_models.json',choices)

def make_masks(coords):
    masks={};n=len(coords)
    for fraction in [.2,.5]:
        for seed in [11,23,37]:
            sel=np.zeros(n,bool);sel[np.random.default_rng(seed).choice(n,int(round(n*fraction)),replace=False)]=True
            masks[f'random_{int(fraction*100)}pct_seed{seed}']=sel
    for rr in json.loads(REG.read_text())['reconstruction']['contiguous_blocks']:
        masks[rr['id']]=(coords[:,0]>=rr['lat'][0])&(coords[:,0]<=rr['lat'][1])&(coords[:,1]>=rr['lon'][0])&(coords[:,1]<=rr['lon'][1])
    np.savez_compressed(OUT/'missing_masks.npz',**masks)
    dump(OUT/'mask_catalog.json',[dict(mask=k,hidden_cells=int(v.sum()),hidden_fraction=float(v.mean())) for k,v in masks.items()])
    return masks

def run_reconstruction(x,weeks,dates,w,clim,a,u,masks,selections):
    selection=[];best=None;cache={}
    # Validation targets are used solely to select rank/penalty, never coefficients.
    for name,hidden in masks.items():
        observed=~hidden;uo=u[observed];uh=u[hidden]
        cache[name]=(uo.T@uo,(a[VA][:,observed]*np.sqrt(w[observed]))@uo,
          uh.T@uh,(a[VA][:,hidden]*np.sqrt(w[hidden]))@uh,
          np.sum(a[VA][:,hidden]**2*w[hidden],axis=1))
    for r in RANKS:
        for lam in LAMBDAS:
            losses=[]
            for name,hidden in masks.items():
                g,rhs,gh,targetdot,norm=cache[name];g=g[:r,:r]
                coef=np.linalg.solve(g+lam*np.trace(g)/r*np.eye(r),rhs[:,:r].T).T
                mse=float(np.mean(np.sum((coef@gh[:r,:r])*coef,axis=1)-2*np.sum(coef*targetdot[:,:r],axis=1)+norm)/w[hidden].sum())
                losses.append(mse);selection.append(dict(mask=name,rank=r,relative_penalty=lam,validation_RMSE_C=float(np.sqrt(max(0,mse)))))
            key=(float(np.mean(losses)),r,-lam)
            if best is None or key<best[0]:best=(key,dict(rank=r,relative_penalty=lam))
    model=best[1];np.savez_compressed(OUT/'reconstruction_model.npz',**model)
    dump(OUT/'reconstruction_selected_model.json',dict(**model,validation_equal_mask_mean_MSE_C2=best[0][0]))
    write_csv(OUT/'reconstruction_validation_grid.csv',selection)
    metrics=[];weekly=[];rep=np.load(OUT/'representation.npz')
    for name,hidden in masks.items():
        obs=np.flatnonzero(~hidden)
        pred=reconstruct(x[TE][:,obs],obs,weeks[TE]+1,rep,model)
        np.savez_compressed(OUT/f'reconstruction_{name}_predictions.npz',hidden_predicted_SST_C=pred[:,hidden],hidden_ocean_rows=np.flatnonzero(hidden),target_indices=TE)
        for method,p in [('train_seasonal_climatology',clim[weeks[TE]]),('regularized_gappy_POD',pred)]:
            ctx=dict(task='reconstruction',method=method,mask=name)
            metrics+=metric_rows(p,x[TE],clim[weeks[TE]],w,selections,ctx,hidden)
            weekly+=per_week(p,x[TE],w,dates[TE],ctx,hidden)
        log(f'Reconstruction {name}: {int(hidden.sum())} hidden cells, RMSE={metrics[-8]["RMSE_C"]:.5f}')
    write_csv(OUT/'reconstruction_metrics.csv',metrics);write_csv(OUT/'reconstruction_per_week.csv',weekly)

def run():
    prepare();start=time.time();x,weeks,dates,coords,w,idx,selections=load();log('Input identity verified; loaded global weekly Original')
    np.savez_compressed(OUT/'evaluation_reference.npz',original_SST_C=x[TE],target_indices=TE,dates=dates[TE],iso_weeks=weeks[TE]+1,ocean_flat_indices=idx,coordinates=coords)
    # Geometry masks frozen before any POD/model fitting or validation evaluation.
    masks=make_masks(coords)
    clim,a,u,scores=fit_representation(x,weeks,w);log('Training-only climatology and POD fitted')
    run_forecasts(x,weeks,dates,w,clim,a,u,scores,selections)
    run_reconstruction(x,weeks,dates,w,clim,a,u,masks,selections)
    checks=dict(input_identity_exact=True,source_hash_unchanged=b.sha(SOURCE)==json.loads(REG.read_text())['source_sha256'],
      training_before_validation=bool(TR.max()<VA.min()),validation_before_test=bool(VA.max()<TE.min()),
      train_target_max_index=int(TR.max()),test_target_count=len(TE),test_dates=[str(dates[TE[0]]),str(dates[TE[-1]])],
      test_used_for_model_selection=False,climatology_and_POD_fit_indices=[int(TR.min()),int(TR.max()+1)],
      missing_region_without_hidden_cells='NA, not zero error',forecast_public_inference_matches_saved_predictions=True,
      missing_inputs_interface='Only observed values and their rows passed into reconstruct; hidden truth is not passed',
      model_selection='Validation only; no train+validation refit',RP2=False,watermarks=False)
    assert checks['source_hash_unchanged']
    dump(OUT/'verification.json',checks)
    files={str(p.relative_to(ROOT)):b.sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='complete.json'}
    dump(OUT/'complete.json',dict(status='COMPLETE',elapsed_seconds=time.time()-start,registry_sha256=b.sha(REG),files_sha256=files))
    log('Complete')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);args=ap.parse_args()
    prepare() if args.stage=='prepare' else run()
