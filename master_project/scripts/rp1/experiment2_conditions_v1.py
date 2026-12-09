"""Explain current utility results using recorded statistics and cached predictions.

No embedding, model inference, fitting, attacks, or parameter search.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_e2_conditions_v1'
SOURCES = {}


def track(p):
    p = Path(p)
    name = str(p.relative_to(ROOT))
    if name not in SOURCES:
        SOURCES[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def read(p):
    return json.loads(track(p).read_text())


def fp(x):
    return hashlib.sha256(str((x.shape, x.dtype.str)).encode()+np.ascontiguousarray(x).tobytes()).hexdigest()


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def prepared(ds):
    if ds in ['D01','D03','D07','D08','D09','D10']:
        sub = f'legacy_uniform_v4/{ds}'
    elif ds in ['D18','D19','D20']:
        sub = f'scientific_expansion_v3/{ds}'
    elif ds in ['D21','D22','D23']:
        sub = f'domain_expansion_v5/{ds}'
    elif ds == 'D24':
        sub = 'covertype_v1/D24'
    else:
        sub = 'numerical_expansion_v1/'+dict(D11='online_shoppers',D12='shuttle',D13='concrete',D14='har',D15='hydraulic',D16='appliances',D17='D17')[ds]
    return ROOT/'data/derived'/sub/'prepared.npz'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(track(ROOT/'reports/rp1_experiment2_systematic_v1/all_configurations.csv'))
    fields, rows, records = [], [], {}
    max_error = 0.
    for r in base.itertuples():
        rec = read(ROOT/r.source)
        records[(r.dataset,r.method)] = rec
        for c in rec['checks']:
            sd = dict(zip(c['distortion']['field_names'], c['distortion']['training_std']))
            fs = [s for s in c['validation_statistics'] if s['comparison']=='watermark']
            valid = [s for s in fs if sd[s['field']] > 0]
            assert len({s['count'] for s in valid}) == 1
            p = np.mean([s['modified_fraction'] for s in valid])
            energy = np.mean([(s['rmse']/sd[s['field']])**2 for s in valid])
            amp = np.sqrt(energy/p) if p else 0.
            max_error = max(max_error, abs(energy-p*amp**2))
            for s in fs:
                scale = sd[s['field']]
                fields.append(dict(dataset=r.dataset,method=r.method,repeat=c['repeat'],field=s['field'],
                    training_std=scale,rmse=s['rmse'],modified_fraction=s['modified_fraction'],
                    changed_cell_rms=s['rmse']/np.sqrt(s['modified_fraction']) if s['modified_fraction'] else 0.,
                    standardized_rmse=s['rmse']/scale if scale else np.nan,count=s['count'],
                    source=r.source))
            rows.append(dict(dataset=r.dataset,method=r.method,repeat=c['repeat'],
                modified_cell_fraction=p,changed_cell_standardized_rms=amp,nrmse_full=np.sqrt(energy),
                modified_fields=sum(s['modified_fraction']>0 for s in fs),total_fields=len(fs),
                task_change=c['task']['watermark']['primary'],
                prediction_change_rmse=c['task']['watermark']['prediction_change_rmse'],
                source=r.source))
    repeats = pd.DataFrame(rows)
    repeats.to_csv(OUT/'modification_decomposition_repeats.csv',index=False)
    field = pd.DataFrame(fields)
    field.to_csv(OUT/'field_changes.csv',index=False)
    summary = repeats.groupby(['dataset','method']).mean(numeric_only=True).drop(columns='repeat').reset_index()
    np.testing.assert_allclose(base.merge(summary,on=['dataset','method']).nrmse_full_x,
                               base.merge(summary,on=['dataset','method']).nrmse_full_y,rtol=1e-9,atol=1e-14)
    summary = summary.merge(base.drop(columns=['nrmse_full','task_change','modified_fields']),on=['dataset','method'],validate='one_to_one')
    summary.to_csv(OUT/'configuration_conditions.csv',index=False)

    # Predictions are reused by exact input-values and index hashes. References are
    # selected by exact metric dictionaries AND the recorded prediction distance.
    scopes, missing = [], []
    for ds, group in base[~base.dataset.isin(['D04','D25'])].groupby('dataset'):
        cache, by_input, by_metrics = {}, {}, {}
        for path in (ROOT/'results/rp1_recovery_evaluation_v1/task_cache'/ds).glob('*.json'):
            meta = json.loads(path.read_text())
            cache[path] = meta
            by_input.setdefault((meta['input_values_sha256'],meta['indices_sha256']),[]).append(path)
            by_metrics.setdefault((canonical(meta['metrics']),meta['indices_sha256']),[]).append(path)
        with np.load(track(prepared(ds)),allow_pickle=False) as z:
            ids = np.flatnonzero((z['split']==3)&(z['eligible'] if 'eligible' in z else True))
            dependencies = None
            if ds in ['D09','D10']:
                task_mask = z['split'][z['task_target_indices']]==3
                ids = z['task_target_indices'][task_mask]
                dependencies = z['task_input_indices'][task_mask]
            elif ds=='D16':
                dependencies = np.maximum(ids[:,None]-np.arange(5,-1,-1),0)
            values = z['values'] if ds in ['D03','D24'] else None
            target = z['target'] if 'target' in z else None
        arrays = {}
        def prediction(path):
            if path not in arrays:
                track(path)
                with np.load(track(path.with_suffix('.npz')),allow_pickle=False) as z:
                    arrays[path] = z['prediction']
            return arrays[path]
        for r in group.itertuples():
            rec = records[(ds,r.method)]
            ix = np.asarray(rec['input_indices'],dtype=np.int64)
            index_hash = fp(ix)
            for c in rec['checks']:
                try:
                    candidates = by_input[(c['output_sha256'],index_hash)]
                    pw = prediction(candidates[0]); meta = cache[candidates[0]]
                    scoring = np.asarray(meta['indices']) if meta.get('indices') is not None else ids
                    assert scoring.ndim==1 and len(scoring)==len(pw), 'Cannot align scoring rows'
                    expected = c['task']['watermark']['prediction_change_rmse']
                    refs = by_metrics[(canonical(c['task']['watermark']['reference_metrics']),index_hash)]
                    if c['task']['representation']['prediction_change_rmse']==0:
                        exact = by_input.get((rec['input_sha256'],index_hash),[])
                        if exact: refs = exact
                    matches = []
                    for path in refs:
                        p0 = prediction(path)
                        distance = float(np.sqrt(np.mean((pw-p0)**2)))
                        if np.isclose(distance,expected,rtol=1e-10,atol=1e-15):
                            matches.append(path)
                    assert matches, 'No matching prediction reference'
                    unique = {fp(prediction(path)) for path in matches}
                    assert len(unique)==1, 'Ambiguous reference predictions'
                    p0 = prediction(matches[0])
                    direct = np.isin(scoring,ix)
                    support = np.isin(dependencies,ix).any(1) if dependencies is not None else direct
                    assert support.any()
                    delta = pw-p0
                    outside = float(np.max(abs(delta[~support]))) if (~support).any() else 0.
                    # BLAS may change last-bit summation order when the full
                    # array changes. Record it, and distinguish from task effects.
                    numerical_bound = 1e-12*max(1.,float(np.max(abs(p0))))
                    assert outside<=numerical_bound, 'Prediction change outside registered input rows'
                    item = dict(dataset=ds,method=r.method,repeat=c['repeat'],
                        scoring_records=len(scoring),input_scoring_records=int(support.sum()),
                        input_coverage_percent=100*support.mean(),
                        direct_input_record_percent=100*direct.mean(),
                        propagated_scoring_records=int((support&~direct).sum()),
                        forecast_dependencies_used=dependencies is not None,
                        full_prediction_rmse=expected,
                        input_prediction_rmse=float(np.sqrt(np.mean(delta[support]**2))),
                        outside_prediction_max_abs=outside,task_change=c['task']['watermark']['primary'],
                        reference_cache=str(matches[0].relative_to(ROOT)),candidate_cache=str(candidates[0].relative_to(ROOT)))
                    outside_energy = np.mean(delta[~support]**2) if (~support).any() else 0.
                    np.testing.assert_allclose(expected**2,support.mean()*item['input_prediction_rmse']**2+(1-support.mean())*outside_energy,rtol=1e-9,atol=1e-24)
                    masks = {'full':np.ones(len(scoring),bool),'input':support}
                    # Exact actually changed records only where export has left
                    # input values unchanged. Do not conflate input coverage with modifications.
                    if values is not None and all(s['rmse']==0 for s in c['input_statistics'] if s['comparison']=='representation'):
                        raw = values[ix]
                        assert fp(raw)==rec['input_sha256']
                        with np.load(track(ROOT/c['saved_product']),allow_pickle=False) as z: wm=z['values']
                        modified_ix = ix[np.any(wm!=raw,axis=tuple(range(1,raw.ndim)))]
                        changed = np.isin(scoring,modified_ix)
                        masks['modified'] = changed
                        item['modified_records'] = int(changed.sum())
                        item['modified_prediction_rmse'] = float(np.sqrt(np.mean(delta[changed]**2))) if changed.any() else 0.
                        assert not (~changed).any() or np.max(abs(delta[~changed]))<=numerical_bound, 'Changes outside modified records'
                    if r.primary_metric=='macro_f1_drop_pp' and ds!='D20':
                        if p0.ndim==2: a,b=p0.argmax(1),pw.argmax(1)
                        elif ds=='D01': a,b=p0>=.5,pw>=.5
                        else: a,b=p0,pw  # Cached class labels, not probabilities.
                        for name,mask in masks.items():
                            item[name+'_label_change_percent'] = 100*float(np.mean(a[mask]!=b[mask])) if mask.any() else 0.
                    if r.primary_metric=='rmse_relative_increase_percent' and target is not None:
                        y = target[scoring]
                        # Some reconstruction targets use a transformed output;
                        # use only shapes AND original RMSE that match exactly.
                        if y.shape==p0.shape:
                            rmse = np.sqrt(np.mean((p0-y)**2))
                            metric=next(k for k in c['task']['watermark']['reference_metrics'] if k=='rmse' or k.startswith('rmse_'))
                            ref=c['task']['watermark']['reference_metrics'][metric]
                            if np.isclose(rmse,ref,rtol=1e-10,atol=1e-10):
                                for name,mask in masks.items():
                                    if mask.any():
                                        v0=np.sqrt(np.mean((p0[mask]-y[mask])**2));vw=np.sqrt(np.mean((pw[mask]-y[mask])**2))
                                        item[name+'_task_rmse_before']=float(v0);item[name+'_task_rmse_after']=float(vw)
                                        item[name+'_task_rmse_increase_percent']=float(100*(vw-v0)/v0) if v0 else np.nan
                    scopes.append(item)
                except (AssertionError,KeyError) as e:
                    missing.append(dict(dataset=ds,method=r.method,repeat=c['repeat'],reason=str(e)))
        print(ds,'prediction scope complete',flush=True)
    detail = pd.DataFrame(scopes)
    detail.to_csv(OUT/'prediction_scope_repeats.csv',index=False)
    counts=detail.groupby(['dataset','method']).size().rename('available_products')
    complete=detail.merge(counts.reset_index(),on=['dataset','method'])
    complete=complete[complete.available_products==3]
    complete.groupby(['dataset','method']).mean(numeric_only=True).drop(columns='repeat').reset_index().to_csv(OUT/'prediction_scope_summary.csv',index=False)
    pd.DataFrame(missing,columns=['dataset','method','repeat','reason']).to_csv(OUT/'prediction_scope_gaps.csv',index=False)
    # Within-condition comparison retains each native parameter and auxiliary size.
    pairs=pd.read_csv(track(ROOT/'reports/rp1_experiment2_systematic_v1/within_condition_pairs.csv'))
    for label in ['a','b']:
        pairs=pairs.merge(summary[['dataset','method','modified_cell_fraction','changed_cell_standardized_rms','nrmse_full']].rename(columns={c:c+'_'+label for c in ['method','modified_cell_fraction','changed_cell_standardized_rms','nrmse_full']}),left_on=['dataset',label],right_on=['dataset','method_'+label],validate='many_to_one')
    pairs.to_csv(OUT/'matched_condition_pairs.csv',index=False)
    requirements = {
        'D04':['sst'], 'D07':['velocity_x','velocity_y'],
        'D09':['Global_active_power','Sub_metering_1','Sub_metering_2','Sub_metering_3'],
        'D10':['PM2.5'], 'D13':['Water','Cement','Blast Furnace Slag','Fly Ash'],
        'D14':['total_acc_x','total_acc_y','total_acc_z'], 'D18':['2m_temperature'],
        'D19':['streamflow_mm_day'], 'D20':['II'], 'D21':None, 'D22':None, 'D25':['elevation_m']}
    definitions=dict(D04='E2-03',D07='E2-27',D09='E2-41',D10='E2-44',D13='E2-42',D14='E2-39',
        D18='E2-29',D19='E2-31',D20='E2-35',D21='E2-38',D22='E2-43',D25='E2-22')
    purposes=pd.read_csv(track(ROOT/'reports/rp1_experiment2_systematic_v1/purpose_configurations.csv'))
    relevance=[]
    for r in base[base.dataset.isin(requirements)].itertuples():
        ff=field[(field.dataset==r.dataset)&(field.method==r.method)]
        needed=requirements[r.dataset] or ff.field.unique().tolist()
        assert set(needed)<=set(ff.field)
        relevant=ff[ff.field.isin(needed)]
        touched=bool((relevant.modified_fraction>0).any())
        pp=purposes[(purposes.dataset==r.dataset)&(purposes.method==r.method)&(purposes.definition_id==definitions[r.dataset])]
        pp=pp[pp.variant=='II'] if r.dataset=='D20' else pp[pp.variant.isna()]
        assert len(pp)==1 and pp.iloc[0].defined==3
        pp=pp.iloc[0]
        relevance.append(dict(dataset=r.dataset,method=r.method,definition_id=definitions[r.dataset],
            science_change=pp['mean'],science_min=pp['minimum'],science_max=pp['maximum'],
            task_change=r.task_change,required_fields=';'.join(needed),
            relevant_fields_modified=touched,zero_all_products=pp['maximum']==0,
            unchanged_by_untouched_inputs=(pp['maximum']==0 and not touched)))
    pd.DataFrame(relevance).to_csv(OUT/'science_field_dependencies.csv',index=False)
    # Exact contribution accounting for the fixed linear Bike model. This is
    # algebra on saved products and predictions, not a new prediction experiment.
    linear=[]
    with np.load(track(prepared('D03'))) as z:
        x=z['values']; y=z['target']; field_names=z['field_names']
        bike_ids=np.flatnonzero((z['split']==3)&z['eligible'])
    with np.load(track(prepared('D03').with_name('model.npz'))) as z:
        coef=z['weights'][1:1+x.shape[1]]/z['std'][:x.shape[1]]
    bike_scopes=detail[detail.dataset=='D03'].set_index(['method','repeat'])
    for r in base[base.dataset=='D03'].itertuples():
        rec=records[('D03',r.method)];ix=np.asarray(rec['input_indices'])
        for c in rec['checks']:
            if (r.method,c['repeat']) not in bike_scopes.index: continue
            assert all(s['rmse']==0 for s in c['input_statistics'] if s['comparison']=='representation')
            with np.load(track(ROOT/c['saved_product'])) as z: w=z['values']
            components=np.zeros((len(bike_ids),len(coef)))
            keep=np.isin(ix,bike_ids);positions=np.searchsorted(bike_ids,ix[keep])
            components[positions]=(w[keep]-x[ix[keep]])*coef
            row=bike_scopes.loc[(r.method,c['repeat'])]
            with np.load(track(ROOT/row.reference_cache.replace('.json','.npz'))) as z: p0=z['prediction']
            with np.load(track(ROOT/row.candidate_cache.replace('.json','.npz'))) as z: pw=z['prediction']
            np.testing.assert_allclose(components.sum(1),pw-p0,rtol=1e-7,atol=1e-10)
            total=pw-p0; mse_change=np.mean((pw-y[bike_ids])**2-(p0-y[bike_ids])**2)
            square=np.mean(total**2);cross=2*np.mean((p0-y[bike_ids])*total)
            np.testing.assert_allclose(mse_change,square+cross,rtol=1e-7,atol=1e-10)
            for j,name in enumerate(field_names):
                linear.append(dict(method=r.method,repeat=c['repeat'],field=name,coefficient=coef[j],
                    component_prediction_rms=float(np.sqrt(np.mean(components[:,j]**2))),
                    total_prediction_rms=float(np.sqrt(square)),task_mse_change=float(mse_change),
                    prediction_shift_squared=float(square),error_alignment_term=float(cross)))
    pd.DataFrame(linear).to_csv(OUT/'bike_linear_contributions.csv',index=False)
    write=dict(configurations=len(base),datasets=base.dataset.nunique(),methods=base.method.nunique(),
        decomposition_repeats=len(repeats),max_decomposition_squared_error=max_error,
        prediction_scope_repeats=len(detail),prediction_scope_gaps=missing,
        matched_pairs=len(pairs),new_embeddings=0,new_predictions=0,new_training=0,new_attacks=0,
        sources=SOURCES,
        analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.csv')})
    (OUT/'verification.json').write_text(json.dumps(write,ensure_ascii=False,indent=2))
    print({k:v for k,v in write.items() if k not in ['sources','outputs','prediction_scope_gaps']},'gaps',len(missing),flush=True)


if __name__=='__main__': main()
