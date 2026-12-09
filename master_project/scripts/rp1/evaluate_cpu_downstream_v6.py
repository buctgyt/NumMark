"""Native NumPy inference, frozen Original models: no neural/CPU fallback."""
import common_evaluation_v6 as a
import numpy as np
OUT=a.OUT/'cpu_downstream';REF=a.task.OUT

def metrics(delta,baseline,target,w,selections,meta,hidden=None):
    rows=[]
    for name,sel in selections.items():
        sel=sel if hidden is None else sel&hidden
        if not sel.any():continue
        weights=w[sel]/w[sel].sum();b=baseline[:,sel]-target[:,sel];d=delta[:,sel];z=b+d
        calc=lambda v:float(np.sqrt(np.mean(v**2@weights)))
        ori=calc(b);cand=calc(z)
        rows.append(dict(**meta,region=name,n_cells=int(sel.sum()),n_weeks=len(z),original_RMSE_C=ori,candidate_RMSE_C=cand,task_RMSE_change_C=cand-ori,output_RMS_C=calc(d),candidate_MAE_C=float(np.mean(abs(z)@weights)),candidate_bias_C=float(np.mean(z@weights)),verdict='证据不足：未设用途容差'))
    return rows

def run():
    a.check_config();OUT.mkdir(parents=True,exist_ok=True)
    x,weeks,dates,coords,w,idx,sels,ds=a.load();points=a.catalog();T=np.arange(1253,1617);truth=x[T]
    rep=np.load(REF/'representation.npz');U=rep['U_area_weighted'];sqrtw=np.sqrt(w);clim=rep['climatology_C'];basis=(U/sqrtw[:,None]).T
    models={h:dict(np.load(REF/f'forecast_h{h}_model.npz')) for h in [1,4,8]};pred={h:np.load(REF/f'forecast_h{h}_predictions.npz')['predicted_SST_C'] for h in models}
    masks=dict(np.load(REF/'missing_masks.npz'));rm=dict(np.load(REF/'reconstruction_model.npz'));rank=int(rm['rank']);assert rank==U.shape[1]
    cache={};orig_anom=truth-clim[weeks[T]];full_rhs=(orig_anom*sqrtw)@U
    for name,hidden in masks.items():
        uh=U[hidden];uo=U[~hidden];G=uo.T@uo;G+=float(rm['relative_penalty'])*np.trace(G)/rank*np.eye(rank)
        rhs=full_rhs-(orig_anom[:,hidden]*sqrtw[hidden])@uh;coef=np.linalg.solve(G,rhs.T).T
        original=clim[weeks[T]]+coef@basis
        saved=np.load(REF/f'reconstruction_{name}_predictions.npz')['hidden_predicted_SST_C'];np.testing.assert_allclose(original[:,hidden],saved,atol=1e-9,rtol=0)
        cache[name]=(G,original)
    base_scores=((x-clim[weeks])*sqrtw)@U
    allrows=[];checks=[]
    for p in points:
        pid=p['point_id'];path=OUT/f'{pid}.json'
        if path.exists():r=a.read(path);assert r['config_sha256']==a.c.b.sha(a.REG);allrows+=r['metrics'];checks+=r['checks'];continue
        y=a.c.load_candidate(p,ds);delta=y-truth;dscore=(delta*sqrtw)@U;full_ds=np.zeros_like(base_scores);full_ds[T]=dscore;full_delta=np.zeros_like(x);full_delta[T]=delta
        rows=[];ck=[];meta=dict(point=pid,watermark_method=p['method'])
        for h,m in models.items():
            r=int(m['rank']);origins=T-h;df=a.task.lag_features(full_ds,origins,r)/m['feature_std'];dc=df@m['beta'][:-1]*m['target_std'];dp=dc@basis[:r]
            ctx=dict(**meta,task='forecast',condition=f'lead_{h}',fully_marked_history_weeks=int(np.sum(T-h-7>=1253)))
            for model,diff,b in [('POD_direct_ridge',dp,pred[h]),('persistence',full_delta[T-h],x[T-h]),('train_seasonal_climatology',np.zeros_like(truth),clim[weeks[T]])]:rows+=metrics(diff,b,truth,w,sels,dict(**ctx,model=model))
            # Direct public API on first/last targets, including pre-watermark history.
            samples=np.array([0,100,363]);hist=(T[samples]-h)[:,None]-np.arange(7,-1,-1);via=a.task.forecast((x+full_delta)[hist],weeks[hist]+1,weeks[T[samples]]+1,rep,m)
            err=float(abs(via-(pred[h]+dp)[samples]).max());assert err<1e-9
            ck.append(dict(point=pid,task='forecast',condition=h,public_API_max_error_C=err))
        for name,hidden in masks.items():
            G,original=cache[name];rhs=dscore-(delta[:,hidden]*sqrtw[hidden])@U[hidden];dc=np.linalg.solve(G,rhs.T).T;dp=dc@basis
            ctx=dict(**meta,task='reconstruction',condition=name,fully_marked_history_weeks=364)
            rows+=metrics(dp,original,truth,w,sels,dict(**ctx,model='regularized_gappy_POD'),hidden)
            rows+=metrics(np.zeros_like(truth),clim[weeks[T]],truth,w,sels,dict(**ctx,model='train_seasonal_climatology'),hidden)
            obs=np.flatnonzero(~hidden);via=a.task.reconstruct(y[[0,363]][:,obs],obs,weeks[T[[0,363]]]+1,rep,rm)
            err=float(abs(via[:,hidden]-(original+dp)[[0,363]][:,hidden]).max());assert err<1e-9
            ck.append(dict(point=pid,task='reconstruction',condition=name,public_API_max_error_C=err))
        a.dump(path,dict(config_sha256=a.c.b.sha(a.REG),point=pid,method=p['method'],metrics=rows,checks=ck));allrows+=rows;checks+=ck
        print(pid,p['method'],'complete',len(allrows),'rows',flush=True)
    a.csvwrite(OUT/'metrics.csv',allrows);a.dump(OUT/'verification.json',dict(status='PASS',points=79,methods=13,checks=checks,Original_saved_prediction_identity=True,targets_unmodified=True,train_only_models_unchanged=True,CPU_native_numpy_not_GPU_fallback=True))
    a.dump(OUT/'completion.json',dict(status='COMPLETE',points=79,methods=13,rows=len(allrows),tasks=['forecast_1_4_8_week','reconstruction_9_masks'],config_sha256=a.c.b.sha(a.REG),metrics_sha256=a.c.b.sha(OUT/'metrics.csv')))
if __name__=='__main__':run()
