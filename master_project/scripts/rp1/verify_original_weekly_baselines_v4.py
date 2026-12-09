#!/usr/bin/env python3
"""Recompute selected validation errors and verify deployable input-only models."""
import json
import numpy as np
import build_original_weekly_baselines_v4 as m

def run():
    out=m.OUT
    complete=json.loads((out/'complete.json').read_text())
    assert complete['status']=='COMPLETE'
    for p,sha in complete['files_sha256'].items(): assert m.b.sha(m.ROOT/p)==sha,p
    cfg=json.loads(m.REG.read_text())
    assert m.b.sha(m.REG)==complete['registry_sha256']
    assert m.b.sha(m.Path(m.__file__))==cfg['source_script_sha256']
    x,weeks,dates,coords,w,idx,selections=m.load()
    rep=np.load(out/'representation.npz')
    for k in range(53):
        rows=m.TR[weeks[m.TR]==k]
        if not len(rows): rows=m.TR[weeks[m.TR]==51]
        assert np.array_equal(rep['climatology_C'][k],x[rows].mean(axis=0))
    checks=[]
    for chosen in json.loads((out/'forecast_selected_models.json').read_text()):
        h=chosen['lead_weeks'];model=np.load(out/f'forecast_h{h}_model.npz')
        t=model['train_target_indices'];assert t.min()-h-m.LAGS+1>=m.TR.min() and t.max()==m.TR.max()
        hist=(m.VA-h)[:,None]-np.arange(m.LAGS-1,-1,-1)
        pred=m.forecast(x[hist],weeks[hist]+1,weeks[m.VA]+1,rep,model)
        rmse=float(np.sqrt(np.mean((pred-x[m.VA])**2@w)/w.sum()))
        # Stored source coordinates/area weights are float32; directly expanding
        # sqrt(weight) projections and weighted SSE differs at ~5e-10 degrees.
        assert abs(rmse-chosen['validation_RMSE_C'])<1e-8
        saved=np.load(out/f'forecast_h{h}_predictions.npz');assert np.array_equal(saved['target_indices'],m.TE)
        assert np.isfinite(saved['predicted_SST_C']).all()
        checks.append(dict(task='forecast',lead=h,validation_RMSE_C=rmse,
          absolute_numerical_difference_C=abs(rmse-chosen['validation_RMSE_C']),selected_objective_recomputed=True))
    masks=np.load(out/'missing_masks.npz');model=np.load(out/'reconstruction_model.npz');losses=[]
    for name in masks.files:
        hidden=masks[name];obs=np.flatnonzero(~hidden)
        pred=m.reconstruct(x[m.VA][:,obs],obs,weeks[m.VA]+1,rep,model)
        e=pred[:,hidden]-x[m.VA][:,hidden]
        losses.append(float(np.mean(e**2@w[hidden])/w[hidden].sum()))
        assert np.isfinite(np.load(out/f'reconstruction_{name}_predictions.npz')['hidden_predicted_SST_C']).all()
    selected=json.loads((out/'reconstruction_selected_model.json').read_text())
    assert abs(np.mean(losses)-selected['validation_equal_mask_mean_MSE_C2'])<1e-8
    checks.append(dict(task='reconstruction',validation_equal_mask_mean_MSE_C2=float(np.mean(losses)),
      absolute_numerical_difference_C2=abs(np.mean(losses)-selected['validation_equal_mask_mean_MSE_C2']),selected_objective_recomputed=True))
    # Independent exact low-rank synthetic recovery; hidden values are unavailable.
    gen=np.random.default_rng(123);u,_=np.linalg.qr(gen.normal(size=(12,2)))
    truth=gen.normal(size=(5,2))@u.T;obs=np.arange(8)
    pred=m.reconstruct(truth[:,obs],obs,np.ones(5,dtype=int),
         dict(weights=np.ones(12),U_area_weighted=u,climatology_C=np.zeros((53,12))),dict(rank=2,relative_penalty=0))
    assert np.max(abs(pred-truth))<1e-12
    m.dump(out/'postrun_verification.json',dict(status='PASS',manifest_hashes_verified=len(complete['files_sha256']),
      registered_source_matches_execution=True,climatology_exact_train_only=True,numerical_comparison_atol=1e-8,
      validation_objectives=checks,synthetic_hidden_recovery_max_error=float(np.max(abs(pred-truth))),
      interpretation='Recomputed from saved models with current observations only; no hidden/future target supplied to model'))
    print(json.dumps(checks),flush=True)

if __name__=='__main__': run()
