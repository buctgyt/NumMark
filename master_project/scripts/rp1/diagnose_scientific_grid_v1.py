"""Post-run frozen-model diagnostics; no selection or rerunning embeddings."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/rp1'),str(ROOT/'src')]
import scientific_grid_v1 as run
from watermark.benchmark import scientific_grid as g
from watermark.benchmark.common import dump

def diagnose():
    run.locked();out=run.OUT;x,ids,labels=g.load_grid('D06','validation');model=run.load_model('D06')
    before=g.features(x);before_z=(before-model['mean'])/model['scale']
    logits=before_z@model['coef'].T+model['intercept'];base=logits.argmax(1)
    groups=['mean','standard_deviation','q10','q50','q90','quadrant00','quadrant01','quadrant10','quadrant11']
    # Sensitivity channel chosen solely by the smallest training feature scale.
    index=int(np.argmin(model['scale']));channel=index%13
    rows=[]
    for r in run.records('validation'):
        if r['dataset']!='D06' or r['repeat']!=0:continue
        with np.load(out/r['folder']/'candidate_tiles.npz') as z:y=g.scatter(x,z['positions'],z['tiles'])
        after=g.features(y);delta=(after-before)/model['scale']
        contributions=delta[:,:,None]*model['coef'].T[None]
        change=contributions.sum(1)
        with np.load(out/r['folder']/'task_arrays.npz') as z:
            assert np.allclose(change,z['logits']-logits,rtol=1e-9,atol=1e-10)
            actual=z['predictions']
        selected=np.arange(len(model['scale']))%13==channel
        counterfactual=(logits+contributions[:,~selected].sum(1)).argmax(1)
        by_feature=np.mean(np.sum(np.abs(contributions),axis=2),axis=0)
        top=np.argsort(by_feature)[-5:][::-1]
        rows.append(dict(method=r['method'],level=r['level'],repeat=0,
            actual_prediction_flips=int(np.count_nonzero(actual!=base)),
            feature_counterfactual_flips_without_selected_channel_changes=int(np.count_nonzero(counterfactual!=base)),
            counterfactual_scope='posthoc frozen linear classifier feature intervention; not another watermark run, physical causal claim or independent validation',
            mean_change_in_selected_std_feature=float((after-before)[:,13+channel].mean()),
            top_features=[dict(feature=groups[i//13],stored_channel_one_based=int(i%13+1),
                training_scale=float(model['scale'][i]),mean_absolute_logit_contribution=float(by_feature[i])) for i in top]))
    dump(out/'feature_sensitivity_diagnostic.json',dict(scope='posthoc explanation; fixed repeat0 for every level/method',
        parameters_models_thresholds_unchanged=True,channel_selection='smallest training feature scale, not validation labels or outcomes',
        selected_stored_channel_one_based=channel+1,selected_feature=groups[index//13],training_scale=float(model['scale'][index]),
        physical_band_name_not_assumed=True,rows=rows))
    print('Frozen-model feature diagnostic completed',flush=True)

if __name__=='__main__':diagnose()
