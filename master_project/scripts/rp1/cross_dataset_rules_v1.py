"""Read existing products/results to describe rules and retrospectively check them.

Does not embed, fit, infer, attack, or change frozen rules. Historical independent
configurations remain a separate population from the current successful matrix.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_cross_dataset_rules_v1'
SOURCES = {}


def track(path):
    p = ROOT / path
    k = str(p.relative_to(ROOT))
    if k not in SOURCES:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024**2), b''):
                h.update(chunk)
        SOURCES[k] = h.hexdigest()
    return p


def read(path):
    return json.loads(track(path).read_text())


def csv(path):
    return pd.read_csv(track(path))


def save(name, rows):
    x = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    x.to_csv(OUT / (name + '.csv'), index=False)
    return x


def current():
    x = csv('reports/rp1_e2_conditions_v1/configuration_conditions.csv')
    fields = csv('reports/rp1_e2_conditions_v1/field_changes.csv')
    rows = []
    for r in x.itertuples():
        rec = read(r.source)
        a = fields[(fields.dataset == r.dataset) & (fields.method == r.method)]
        qs = []
        for c in rec['checks']:
            d = c['distortion']
            q = dict(zip(d['field_names'], d['quantum']))
            b = a[(a.repeat == c['repeat']) & (a.training_std > 0)]
            mass = b.modified_fraction.sum()
            aq = np.sqrt(sum(t.modified_fraction * (q[t.field] / t.training_std)**2
                             for t in b.itertuples()) / mass) if mass else 0.
            qs.append(aq)
        sd = np.asarray(rec['checks'][0]['distortion']['training_std'])
        q = np.asarray(rec['checks'][0]['distortion']['quantum'])
        rows.append(dict(dataset=r.dataset, method=r.method,
                         quantum_sd_median=float(np.median(q[sd > 0]/sd[sd > 0])),
                         one_tick_changed_rms=float(np.mean(qs)),
                         amplitude_tick_ratio=r.changed_cell_standardized_rms / np.mean(qs) if np.mean(qs) else np.nan,
                         input_scalar_count=int(np.prod(rec['input_shape'])),
                         bits_per_input_scalar=r.message_bits / np.prod(rec['input_shape'])))
    x = x.merge(pd.DataFrame(rows), on=['dataset', 'method'], validate='one_to_one')
    save('current_conditions', x)
    stats = []
    ml = x[x.primary_metric.isin(['macro_f1_drop_pp','rmse_relative_increase_percent'])]
    for m, a in ml.groupby('method'):
        rho = spearmanr(a.one_tick_changed_rms, a.changed_cell_standardized_rms).statistic if len(a) > 2 else np.nan
        cl = a[a.primary_metric == 'macro_f1_drop_pp']
        rg = a[a.primary_metric == 'rmse_relative_increase_percent']
        stats.append(dict(method=m, datasets=len(a), datasets_list=';'.join(a.dataset),
            modified_percent_median=100*a.modified_cell_fraction.median(),
            amplitude_median=a.changed_cell_standardized_rms.median(),
            amplitude_min=a.changed_cell_standardized_rms.min(), amplitude_max=a.changed_cell_standardized_rms.max(),
            tick_ratio_median=a.amplitude_tick_ratio.median(), tick_ratio_max=a.amplitude_tick_ratio.max(),
            quantum_amplitude_spearman=rho, classification_datasets=len(cl), regression_datasets=len(rg),
            macro_f1_max_drop_pp=max(0.,cl.task_change.max()) if len(cl) else np.nan,
            rmse_max_increase_percent=max(0.,rg.task_change.max()) if len(rg) else np.nan))
    save('within_method_summary', stats)
    # Entire input, not only scored rows, must preserve required fields.
    sci = csv('reports/rp1_conditioned_selection_v1/scientific_field_candidates.csv')
    save('scientific_field_conditions', sci)
    sg = []
    for ds, a in sci.groupby('dataset'):
        selected = a[a.required_fields_preserved_entire_input]
        assert (selected.science_max == 0).all()
        sg.append(dict(dataset=ds, configurations=len(a), field_preserving=len(selected),
            field_preserving_methods=';'.join(selected.method), unchanged_outputs=int(a.zero_all_products.sum()),
            changed_fields_but_unchanged_outputs=';'.join(a[a.zero_all_products & ~a.required_fields_preserved_entire_input].method),
            preserved_science_max=selected.science_max.max() if len(selected) else np.nan))
    save('scientific_field_summary', sg)
    scope = csv('reports/rp1_e2_conditions_v1/prediction_scope_summary.csv')
    scope = scope.merge(x[['dataset','method','dataset_name','primary_metric']], on=['dataset','method'], validate='one_to_one')
    save('scoring_scope_conditions', scope)
    sc = []
    for ds, a in scope.groupby('dataset'):
        finite = a[a.full_label_change_percent.notna()]
        sc.append(dict(dataset=ds, configurations=len(a),
            exposed_percent_min=a.input_coverage_percent.min(), exposed_percent_max=a.input_coverage_percent.max(),
            propagated_predictions_max=a.propagated_scoring_records.max(),
            local_label_change_gt_full=int((finite.input_label_change_percent > finite.full_label_change_percent).sum()),
            full_label_change_max=finite.full_label_change_percent.max(), local_label_change_max=finite.input_label_change_percent.max(),
            local_rmse_increase_max=a.input_task_rmse_increase_percent.max(),
            full_rmse_increase_max=a.full_task_rmse_increase_percent.max()))
    save('scoring_scope_summary', sc)
    save('capacity_forest', csv('reports/rp1_core_conclusions_v1/capacity_evidence.csv'))
    return x


def independent():
    hist = read('results/rp1_independent_science_v1/freeze.json')
    runtime = read('results/rp1_independent_science_v1/runtime_protocol.json')
    assert set(runtime['prior_source_id_overlap'].values()) == {0}
    params = read('reports/rp1_current_selection_v1/full_parameters.json')
    rules = read('reports/rp1_cross_dataset_rules_v1/frozen_rules.json')
    shortlist = rules['rules'][0]['shortlist']
    universe = rules['rules'][0]['independent_universe']
    details, audits, controls, fieldrows = [], [], [], []
    old_ids={}
    old_paths={'D07':'data/derived/legacy_uniform_v4/D07/prepared.npz',
               'D18':'data/derived/scientific_expansion_v3/D18/prepared.npz',
               'D23':'data/derived/domain_expansion_v5/D23/prepared.npz'}
    seen_ids={}
    for block_key in sorted(runtime['prior_source_id_overlap']):
        ds, block = block_key.split('/')
        prefix = f'results/rp1_independent_science_v1/controls/{ds}/{block}'
        control = read(prefix+'/record.json')
        arrays_path = track(prefix+'/arrays.npz')
        assert SOURCES[str(arrays_path.relative_to(ROOT))] == control['arrays_sha256']
        with np.load(arrays_path, allow_pickle=False) as z:
            reference = z['represented_values']
            idx = z['indices']
            ref_prediction = z['represented_prediction']
        data_path = f'data/derived/independent_science_v1/{ds}/{block}/prepared.npz'
        receipt = read(str(Path(data_path).with_name('receipt.json')))
        track(data_path)
        assert SOURCES[data_path] == receipt['prepared_sha256']
        with np.load(ROOT/data_path, allow_pickle=False) as z:
            target=z['target']
            new_ids=set(z['row_ids'].tolist())
        if ds not in old_ids:
            with np.load(track(old_paths[ds]),allow_pickle=False) as z:
                old_ids[ds]=set(z['row_ids'].tolist())
        assert not new_ids & old_ids[ds]
        assert not new_ids & seen_ids.setdefault(ds,set())
        seen_ids[ds].update(new_ids)
        metric='macro_f1' if ds=='D23' else 'rmse'
        controls.append(dict(dataset=ds, block=block, prepared_sha256=SOURCES[data_path],
                             prior_source_id_overlap=0, input_shape=str(reference.shape),
                             scored_records=control['scored_samples'],reference_metric=metric,
                             baseline_score=control['represented'][metric],simple_reference_score=control['simple'][metric],
                             simple_reference=control['simple_name']))
        for method in universe:
            cur = params[ds+'/'+method]
            cr = read(cur['source'])
            hp = hist['historical'][ds][method]['parameters']
            samep = all(v.get('p') == hp for v in cur['parameters'])
            samerep = (np.array_equal(cr['checks'][0]['distortion']['quantum'],control['representation']['quantum']) and
                       np.array_equal(cr['checks'][0]['distortion']['training_std'],control['representation']['training_std']))
            sameexport = cur['export_policy'] == 'historical_projected'
            samemessage = cur['message_bits'] == 64
            sameshape = list(cr['input_shape']) == list(reference.shape)
            # Constructor metadata alone is insufficient: record also representation,
            # export policy, input shape and whether current products are reused.
            aligned = samep and samerep and sameexport and samemessage and sameshape
            audits.append(dict(dataset=ds, block=block, method=method, constructor_parameters_equal=samep,
                representation_equal=samerep, export_equal=sameexport, message_equal=samemessage,
                input_shape_equal=sameshape, recorded_configuration_aligned=aligned,
                current_parameter_summary=json.dumps(cur['parameters'],sort_keys=True),
                independent_parameter_summary=json.dumps(hp,sort_keys=True),
                current_export=cur['export_policy'], independent_export='historical_projected',
                current_source=cur['source'], historical_source=hist['historical'][ds][method]['records'][0]))
            for repeat in range(3):
                folder = f'results/rp1_independent_science_v1/execution/{ds}/{block}/{method}/r{repeat}'
                r = read(folder+'/record.json')
                assert r['status'] == 'evaluated_including_failures'
                assert r['method_parameters'] == hp and r['information_bits'] == 64
                expected=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),dtype=np.uint8))[:64]
                decoded=np.asarray(r['positive']['bits'])
                assert decoded.shape==expected.shape
                assert float(np.mean(decoded!=expected))==r['positive']['message_ber']
                assert int(np.count_nonzero(decoded<0))==r['positive']['erased_bits']
                for name,h in r['artifacts'].items():
                    track(folder+'/'+name)
                    assert SOURCES[folder+'/'+name] == h, (folder,name)
                with np.load(ROOT/folder/'candidate.npz',allow_pickle=False) as z:
                    assert np.array_equal(idx,z['indices'])
                    marked=z['values']
                delta=marked.astype(float)-reference
                assert delta.shape == reference.shape
                changed=np.any(delta!=0,axis=tuple(range(delta.ndim-1)))
                # No credentials or payload are exported to these analysis tables.
                full=r['scopes']['full']['changes']['watermark']
                exposed=r['scopes']['affected']['changes']['watermark']
                with np.load(ROOT/folder/'prediction.npz',allow_pickle=False) as z:
                    prediction=z['prediction']
                np.testing.assert_allclose(np.sqrt(np.mean((prediction-ref_prediction)**2)),full['output_rmse'],rtol=1e-10,atol=1e-14)
                if ds=='D23':
                    classes=np.asarray(control['represented']['classes'])
                    def f1(pred):
                        labels=classes[pred.argmax(1)]
                        return np.mean([2*np.sum((target==c)&(labels==c))/max(1,np.sum(target==c)+np.sum(labels==c)) for c in classes])
                    np.testing.assert_allclose(f1(ref_prediction)-f1(prediction),full['macro_f1_degradation'],rtol=1e-10,atol=1e-14)
                else:
                    rmse0=np.sqrt(np.mean((ref_prediction-target)**2))
                    rmsew=np.sqrt(np.mean((prediction-target)**2))
                    np.testing.assert_allclose((rmsew-rmse0)/rmse0,full['rmse_relative_increase'],rtol=1e-8,atol=1e-14)
                scale=100.
                loss=scale*(full['macro_f1_degradation'] if ds=='D23' else full['rmse_relative_increase'])
                loss_exposed=scale*(exposed['macro_f1_degradation'] if ds=='D23' else exposed['rmse_relative_increase'])
                details.append(dict(dataset=ds,block=block,method=method,repeat=repeat,
                    BER=r['positive']['message_ber'],erased_bits=r['positive']['erased_bits'],
                    message_bits=r['information_bits'],side_bytes=r['side_bytes'],original_required=r['original_required'],
                    input_shape=str(marked.shape),scoring_records=r['full_scored_samples'],support_records=r['support_samples'],
                    primary_metric='macro_f1_drop_pp' if ds=='D23' else 'rmse_relative_increase_percent',
                    task_change=loss,exposed_task_change=loss_exposed,
                    prediction_output_rmse=full['output_rmse'],exposed_output_rmse=exposed['output_rmse'],
                    input_nrmse=r['watermark_nrmse'],modified_cell_fraction=float(np.mean(delta!=0)),
                    changed_fields=';'.join(np.asarray(control['representation']['columns'])[changed]),
                    current_configuration_aligned=aligned,source=folder+'/record.json'))
                for j,name in enumerate(control['representation']['columns']):
                    fieldrows.append(dict(dataset=ds,block=block,method=method,repeat=repeat,field=name,
                        changed_cells=int(np.count_nonzero(delta[...,j])),rmse=float(np.sqrt(np.mean(delta[...,j]**2)))))
    df=save('independent_repeats', details)
    save('independent_configuration_audit',audits)
    save('independent_inputs',controls)
    ff=save('independent_field_changes',fieldrows)
    assert len(df)==120 and len(controls)==10
    grouped=[]
    for (ds,b,m),a in df.groupby(['dataset','block','method']):
        grouped.append(dict(dataset=ds,block=b,method=m,BER_mean=a.BER.mean(),BER_min=a.BER.min(),BER_max=a.BER.max(),
             recovery_eligible=bool((a.BER==0).all()),task_change=a.task_change.mean(),task_min=a.task_change.min(),task_max=a.task_change.max(),
             task_harm=max(0.,a.task_change.mean()),output_rmse=a.prediction_output_rmse.mean(),
             exposed_task_change=a.exposed_task_change.mean(),current_configuration_aligned=a.current_configuration_aligned.all(),
             input_nrmse=a.input_nrmse.mean(),side_bytes_mean=a.side_bytes.mean(),
             modified_cell_percent=100*a.modified_cell_fraction.mean()))
    g=save('independent_configurations',grouped)
    checks=[]
    for (ds,b),a in g.groupby(['dataset','block']):
        eligible=a[a.recovery_eligible]
        assert len(eligible)>0
        best=eligible.task_harm.min()
        best_output=eligible.output_rmse.min()
        for label,candidates in [('frozen_HGW_NSHGW',shortlist),('QIM_only',['QIM']),('HGW_only',['HGW']),('NSHGW_only',['NSHGW'])]:
            picked=eligible[eligible.method.isin(candidates)]
            nonempty=len(picked)>0
            checks.append(dict(dataset=ds,block=b,strategy=label,prior_candidates=len(candidates),
                reduction_percent=100*(1-len(candidates)/len(universe)),eligible_all=len(eligible),eligible_selected=len(picked),
                eligible_reduction_percent=100*(1-len(picked)/len(eligible)),
                selected_methods=';'.join(picked.method),best_methods=';'.join(eligible[eligible.task_harm==best].method),
                best_task_harm=best,selected_task_harm=picked.task_harm.min() if nonempty else np.nan,
                excess_task_harm=picked.task_harm.min()-best if nonempty else np.nan,
                retains_task_best=bool(nonempty and picked.task_harm.min()==best),
                retains_output_best=bool(nonempty and picked.output_rmse.min()==best_output),
                best_output_rmse=best_output,selected_output_rmse=picked.output_rmse.min() if nonempty else np.nan))
    save('independent_rule_check',checks)
    # Required-field rule: ERA5 temperature difference uses column 0, PDE speed
    # reads both variables. HIGGS has no registered representative scientific use.
    fr=[]
    for (ds,b,m),a in ff.groupby(['dataset','block','method']):
        if ds=='D23':continue
        required=['2m_temperature'] if ds=='D18' else list(a.field.unique())
        keep=bool((a[a.field.isin(required)].changed_cells==0).all())
        fr.append(dict(dataset=ds,block=b,method=m,required_fields=';'.join(required),
            preserves_required_fields=keep,description='all saved products and entire embedded input'))
    save('independent_required_fields',fr)
    return g


def dem_capacity():
    """Use the existing geographic test to check the method-specific capacity gate."""
    rows=[]
    for region in ['N40W106','N39W106','N40W105']:
        for method in ['DEM-DCT','NSHGW','QIM']:
            for repeat in range(3):
                folder=(f'results/rp1_dem_benchmark_v1/execution/{method}/validation/r{repeat}'
                        if region=='N40W106' else
                        f'results/rp1_use_unified_v1/dem_transfer/{region}/{method}/r{repeat}')
                r=read(folder+'/record.json')
                e=read(folder+'/embedding.json')
                for name,h in r['artifacts'].items():
                    track(folder+'/'+name)
                    assert SOURCES[folder+'/'+name]==h
                if region!='N40W106':
                    old=read(r['old_record'])
                    assert old['parameters']==r['parameters']
                    assert old['information_bits']==r['information_bits']
                    assert old['payload_hex']==r['payload_hex']
                diag=e.get('diagnostics',{})
                rows.append(dict(dataset='D25',region=region,method=method,repeat=repeat,
                    information_bits=r['information_bits'],input_cells=r['input_cells'],
                    BER=r['positive']['message_ber'],erased_bits=r['positive']['erased_bits'],
                    eligible_groups=diag.get('eligible_groups'),rejected_groups=diag.get('rejected_groups'),
                    capacity_reject=(diag.get('eligible_groups',64)<r['information_bits']) if method=='NSHGW' else False,
                    slope_rmse_degrees=r['task']['all_interior']['slope_degrees']['rmse'],
                    projected_cells=r.get('projection_changed_cells',e.get('projected_cells')),
                    source=folder+'/record.json'))
    df=save('dem_capacity_independent',rows)
    n=df[df.method=='NSHGW']
    assert np.array_equal(n.erased_bits.to_numpy(),64-n.eligible_groups.to_numpy())
    assert ((n.BER>0)==n.capacity_reject).all()
    assert (df[df.method!='NSHGW'].BER==0).all()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rules=read('reports/rp1_cross_dataset_rules_v1/frozen_rules.json')
    for p,h in rules['sources'].items():
        track(p)
        assert SOURCES[p]==h, p
    x=current()
    g=independent()
    dem_capacity()
    out=dict(status='ANALYZED; derived arithmetic and artifact hashes checked, no experiment rerun',
        current_configurations=len(x),independent_configurations=len(g),independent_inputs=10,
        new_embeddings=0,new_training=0,new_predictions=0,new_attacks=0,
        cached_prediction_metric_checks=120,saved_message_BER_checks=120,dem_region_records=27,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources=SOURCES)
    (OUT/'verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='sources'},ensure_ascii=False))


if __name__=='__main__':main()
