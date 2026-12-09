"""Audit saved task baselines and comparison contracts; never execute watermark models."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.rp1 import use_impact_v1 as u

OUT = ROOT / 'results/rp1_task_quality_audit_v1'
REPORT = ROOT / 'reports/rp1_task_quality_audit_v1'
CFG = ROOT / 'configs/rp1/task_quality_audit_v1/protocol.json'
FILES = {}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def ahash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def source(path):
    path = Path(path)
    rel = u.rel(path)
    if rel not in FILES:
        FILES[rel] = u.sha(path)
    return rel


def read(path):
    source(path)
    return u.read(path)


@lru_cache(None)
def arrays(path):
    source(Path(path))
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def class_stats(y, pred, classes):
    true = np.array([np.count_nonzero(y == c) for c in classes])
    guessed = np.array([np.count_nonzero(pred == c) for c in classes])
    correct = np.array([np.count_nonzero((y == c) & (pred == c)) for c in classes])
    den = true + guessed
    f1 = np.divide(2 * correct, den, out=np.zeros(len(classes)), where=den > 0)
    return dict(accuracy=float(np.mean(y == pred)), macro_f1=float(f1.mean()),
                present_class_macro_f1=float(f1[true > 0].mean()),
                classes=classes.tolist(), true_counts=true.tolist(), predicted_counts=guessed.tolist(),
                correct_counts=correct.tolist(), missing_true_classes=classes[true == 0].tolist(),
                unpredicted_present_classes=classes[(true > 0) & (guessed == 0)].tolist(),
                zero_recall_present_classes=classes[(true > 0) & (correct == 0)].tolist(),
                distinct_predictions=int(np.count_nonzero(guessed)), min_present_class_count=int(true[true > 0].min()))


def regression(y, pred):
    delta = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return dict(rmse=float(np.sqrt(np.mean(delta ** 2))), mae=float(np.mean(np.abs(delta))))


@lru_cache(None)
def baseline(did):
    d = u.cover.directory(did)
    a = u.data(did)
    source(d / 'prepared.npz'); source(d / 'model.npz')
    meta = read(d / 'metadata.json')
    score = a['score_rows']; y = a['truth']; pred = u.full_raw(did)
    # Raw predictions are saved outputs, not inferred again.
    train = np.flatnonzero((a['split'] == 0) & a.get('eligible', True))
    if did in ('D09', 'D10'):
        target = a['task_target_indices']
        train = target[a['split'][target] == 0]
    assert not np.intersect1d(score, train).size
    assert len(pred) == len(y) and np.isfinite(pred).all() and np.isfinite(y).all()
    yt = a['target'][train]
    flags = []; refs = {}; stats = {}; units = 'scored records'
    if did in u.CLASS:
        classes = a['classes']; lab = u.labels(did, pred)
        stats = class_stats(y, lab, classes)
        train_counts = np.array([(yt == c).sum() for c in classes])
        majority = classes[train_counts.argmax()]
        simple = np.full(y.shape, majority)
        refs['training_majority'] = class_stats(y, simple, classes)
        refs['training_majority']['selected_label'] = majority.item()
        if stats['distinct_predictions'] == 1:
            flags.append('constant_prediction')
        if stats['zero_recall_present_classes']:
            flags.append('zero_recall_in_present_classes')
        if stats['missing_true_classes']:
            flags.append('missing_validation_classes')
        if stats['macro_f1'] <= refs['training_majority']['macro_f1']:
            flags.append('not_better_than_training_majority_macro_f1')
        primary = 'macro_f1'; value = stats[primary]
        gain = value - refs['training_majority'][primary]
        kind = 'classification'
    elif did == 'D20':
        model = arrays(str(d / 'model.npz'))
        prior = yt.mean(0)
        np.testing.assert_allclose(prior, model['training_prior'], rtol=0, atol=1e-14)
        simple = np.broadcast_to(prior, pred.shape)
        # Both model and constant prior already have separate development-only thresholds.
        # Reusing the model threshold would artificially make the constant baseline F1 zero.
        from scripts.rp1.prepare_ptbxl_v3 import metrics as multilabel_metrics
        source(ROOT / 'scripts/rp1/prepare_ptbxl_v3.py')
        refs['training_prior'] = multilabel_metrics(y, simple, model['prior_threshold'])
        lab = u.labels(did, pred)
        stats = dict(u.metrics(did, y, pred), positive_counts=y.sum(0).astype(int).tolist(),
                     predicted_positive_counts=lab.sum(0).astype(int).tolist(),
                     constant_output_labels=np.flatnonzero((lab.sum(0) == 0) | (lab.sum(0) == len(lab))).tolist(),
                     threshold=model['threshold'].tolist(), training_prior=prior.tolist(),
                     simple_threshold=model['prior_threshold'].tolist(),
                     simple_threshold_rule='own frozen development-only F1 threshold; same selection rule as model, not same numeric cutoff')
        if stats['constant_output_labels']:
            flags.append('some_labels_constant')
        primary = 'macro_f1'; value = stats[primary]
        gain = value - refs['training_prior'][primary]
        if gain <= 0:
            flags.append('not_better_than_training_prior_macro_f1')
        kind = 'multilabel_classification'
    elif did == 'D04':
        stats = dict(u.metrics(did, y, pred), scored_cell_years=len(y), scored_cell_days=int(y[..., 0].size),
                     event_cell_days=int(np.count_nonzero(y[..., 0])),
                     event_categories=dict(zip(*[v.tolist() for v in np.unique(y[..., 1], return_counts=True)])),
                     reference_role='original-derived event and DHW outputs, not independent labels or forecast truth')
        primary = 'event_preservation'; value = None; gain = None
        kind = 'deterministic_scientific_diagnostic'; units = 'cell-year records; correlated spatial cells'
        flags.append('event_diagnostic_not_forecasting')
    else:
        mean = np.mean(yt.astype(np.float64), axis=0)
        simple = np.broadcast_to(mean, y.shape)
        refs['training_mean'] = regression(y, simple)
        refs['training_mean']['rule'] = 'per output coordinate mean fitted only on training targets'
        stats = u.metrics(did, y, pred)
        primary = 'rmse'; value = stats[primary]
        gain = refs['training_mean']['rmse'] - value
        if gain <= 0:
            flags.append('not_better_than_training_mean_rmse')
        if did in ('D09', 'D10', 'D16', 'D18', 'D19'):
            # Persistence is fully defined by the existing input timing, never by test performance.
            with np.load(d / 'prepared.npz', allow_pickle=False) as f:
                x = f['values']
                if did in ('D09', 'D10'):
                    j = int(np.argmin(f['task_lags_hours']))
                    last = a['input_rows'][:, j]
                    assert np.all(last < score)
                    persistent = x[last, 0]
                    rule = 'lag 1 hour of target field; exact stored input dependency'
                elif did == 'D16':
                    persistent = x[score, 0]; rule = 'current input appliance energy predicting next 10-minute target'
                elif did == 'D18':
                    persistent = x[score, :, -1, 0]; rule = 'last 6-hour input temperature at each grid position'
                else:
                    persistent = x[score, -1, -1]; rule = 'last observed discharge in each 32-day input window'
            refs['persistence'] = dict(regression(y, persistent), rule=rule)
            if value >= refs['persistence']['rmse']:
                flags.append('not_better_than_persistence_rmse')
        kind = 'fixed_regression'
        if did == 'D07':
            kind = 'fixed_POD_reconstruction'; units = 'trajectories, not independent grid scalars'
            flags.append('only_four_validation_trajectories')
    split_check = dict(train_records=len(train), scored_validation_records=len(score), overlap=0)
    # Check entity separation only where the existing protocol treats those IDs as groups.
    with np.load(d / 'prepared.npz', allow_pickle=False) as f:
        for key in ('group_ids', 'subject_id', 'patient_ids', 'configuration_group'):
            if key not in f:
                continue
            groups = f[key]
            overlap = np.intersect1d(np.unique(groups[train]), np.unique(groups[score]))
            split_check[key + '_overlap_count'] = len(overlap)
            if len(overlap):
                flags.append('train_validation_' + key + '_overlap_requires_scope_interpretation')
    status = 'descriptive_task_evidence'
    if kind == 'deterministic_scientific_diagnostic':
        status = 'scientific_diagnostic_only'
    elif flags:
        status = 'descriptive_with_named_limits'
    result = dict(dataset=did, dataset_name=u.NAMES[did], task_kind=kind, primary_metric=primary,
                  original_primary=value, reference_improvement=gain, raw_metrics=stats, simple_references=refs,
                  split_check=split_check, task_quality_status=status, limitations=flags,
                  observation_unit=units, score_indices_sha256=ahash(score), original_prediction_sha256=ahash(pred),
                  model_sha256=u.sha(d / 'model.npz'), prepared_sha256=u.sha(d / 'prepared.npz'),
                  metadata=source(d / 'metadata.json'), task_definition=meta.get('task', meta.get('baseline')),
                  acceptance='diagnostic flags are not domain utility tolerances or SOTA requirements')
    return result, pred, simple if did != 'D04' else None


def support_check(did, mask, pred, simple):
    y = u.data(did)['truth'][mask]; flags = []
    out = dict(scored_records=int(mask.sum()), fraction=float(mask.mean()))
    if did in u.CLASS:
        stats = class_stats(y, u.labels(did, pred[mask]), u.data(did)['classes'])
        refs = class_stats(y, simple[mask], u.data(did)['classes'])
        out.update(stats, simple_macro_f1=refs['macro_f1'])
        if stats['missing_true_classes']: flags.append('affected_scope_missing_classes')
        if stats['distinct_predictions'] == 1: flags.append('affected_predictions_constant')
        if stats['zero_recall_present_classes']: flags.append('affected_zero_recall_classes')
    elif did == 'D20':
        lab = u.labels(did, pred[mask]); n = len(lab)
        out.update(positive_counts=y.sum(0).astype(int).tolist(), predicted_positive_counts=lab.sum(0).tolist(),
                   constant_labels=np.flatnonzero((lab.sum(0) == 0) | (lab.sum(0) == n)).tolist(),
                   missing_positive_labels=np.flatnonzero(y.sum(0) == 0).tolist())
        if out['missing_positive_labels']: flags.append('affected_scope_missing_positive_labels')
        if out['constant_labels']: flags.append('affected_some_labels_constant')
    elif did == 'D04':
        out.update(event_cell_days=int(np.count_nonzero(y[..., 0])), scored_cell_days=int(y[..., 0].size))
    else:
        out.update(original_rmse=regression(y, pred[mask])['rmse'], simple_rmse=regression(y, simple[mask])['rmse'])
        if out['original_rmse'] >= out['simple_rmse']: flags.append('affected_model_not_better_than_training_mean')
    out['flags'] = flags
    return out


@lru_cache(None)
def control_summary(path):
    p = ROOT / path; c = read(p)
    array_path = p.parent / ('arrays.npz' if (p.parent / 'arrays.npz').exists() else 'controls.npz')
    a = arrays(str(array_path)); rep = c.get('representation', {})
    recovered = None
    if not rep and 'capacity_controls/D24/' in path:
        # The capacity variant changes only the selected row count, as bound by its frozen code.
        profile = read(ROOT / 'configs/rp1/covertype_expansion_v1/capacity2048.json')
        assert u.sha(ROOT / profile['code_file']) == profile['code_sha256']
        base = read(ROOT / 'results/rp1_covertype_expansion_v1/controls/D24/validation/record.json')
        rep = base['representation']
        c = dict(c, field_budget_ticks=base['field_budget_ticks'])
        recovered = 'capacity2048 inherits representation and budget; frozen capacity code and parent controls checked'
    numerical_rep = {k: rep.get(k) for k in ['columns', 'quantum', 'training_std', 'integer_fields', 'nonnegative_fields', 'lower_ticks', 'upper_ticks', 'physical_budget', 'budget_ticks']}
    budget = c.get('field_budget_ticks', rep.get('budget_ticks'))
    return dict(indices=a['indices'], representation_sha256=digest(numerical_rep),
                represented_values_sha256=ahash(a['represented']), representation=numerical_rep,
                budget_ticks=budget, raw_field_violations=c.get('raw_field_violations'),
                represented_field_violations=c.get('represented_field_violations'), recovered_contract=recovered)


def contract(r):
    p = ROOT / r['record']; rec = read(p); cap = rec.get('method_capability', rec.get('capability', {}))
    method = r['method']; did = r['dataset']; c = control_summary(r['control_record'])
    v = rec.get('detection_validation', rec.get('validation', {}))
    function = cap.get('function', 'message' if rec['information_bits'] else 'presence')
    sidepath = p.parent / 'side.json'; side = read(sidepath) if sidepath.exists() else {}
    access = 'original_reference' if rec.get('original_required', cap.get('original_access', False)) else 'no_original_reference'
    informed = cap.get('comparison_group', rec.get('comparison_group', r.get('comparison_group'))) or 'no_additional_domain_information_declared'
    if 'original-equivalent' in informed or 'original_equivalent' in side:
        access = 'original_equivalent_side_information'
    if method == 'ECGMetadata':
        access = 'original_derived_magnitude_statistics'
    public = method in ('SelfID', 'ST-Mark')
    null_kind = rec.get('null_kind', 'alternative_public_reference' if method == 'ST-Mark' else 'wrong_key')
    family_count = v.get('families', v.get('wrong_family_count'))
    other_data = 'other_data' in rec
    null_inputs = sorted({t.get('input', 'unspecified') for t in rec.get('null_trials', [])})
    role = 'recipient_fingerprint' if method == 'Li2005-adapted' else function
    calibration = rec.get('calibration_records', [])
    if not calibration:
        base = p.parent.parent.parent / 'calibration'
        calibration = [u.rel(q) for q in sorted(base.glob('r*/record.json'))]
    calibration_sha = []
    for q in calibration:
        if isinstance(q, dict):
            continue
        q = ROOT / q
        if q.exists():
            cr = read(q)
            assert cr.get('phase') == 'calibration'
            calibration_sha.append(u.sha(q))
    notes = []
    if not calibration_sha: notes.append('calibration_record_link_unresolved')
    if c['budget_ticks'] is None: notes.append('field_budget_unresolved')
    key = dict(dataset=did, task_model=baseline(did)[0]['model_sha256'],
               score_indices=baseline(did)[0]['score_indices_sha256'],
               embedding_support=ahash(c['indices']), representation=c['representation_sha256'],
               represented_values=c['represented_values_sha256'], budget=c['budget_ticks'],
               function=role, information_bits=rec['information_bits'], access=access,
               informed_group=informed, credential='public_message_or_reference' if public else 'secret_key',
               negative_identity=null_kind, negative_families=family_count, negative_inputs=null_inputs,
               unrelated_data_control=other_data, confidence=v.get('one_sided_confidence', .95),
               target=v.get('target', .05))
    # Realized distortion and side-information bytes are outcomes, not forced-equal group keys.
    return dict(condition_key=key, group_id=did + '-' + digest(key)[:12], notes=notes,
                declared_comparison_group=r.get('comparison_group'), resolved_comparison_group=informed,
                access=access, method_identity=cap.get('identity', 'see frozen literature method contract'),
                side_keys=sorted(side), recovered_contract=c['recovered_contract'], calibration_records=calibration,
                calibration_records_resolved=len(calibration_sha), threshold=v.get('threshold'),
                record=r['record'], original_field_check=rec.get('field_constraints_pass'),
                original_budget_check=rec.get('budget_pass'), support_indices_sha256=ahash(c['indices']))


def prepare():
    if CFG.exists():
        for p, sha in u.read(CFG)['sources'].items():
            assert u.sha(ROOT / p) == sha, p
        print('REUSE_FROZEN_AUDIT_PROTOCOL', flush=True)
        return
    assert read(u.OUT / 'verification.json')['passed']
    paths = [u.OUT / 'details.json', u.REPORT / 'use_impact_main_table.csv', u.REPORT / 'direct_main_table.csv',
             u.REPORT / 'zero_main_table.csv', ROOT / 'scripts/rp1/use_impact_v1.py', Path(__file__),
             ROOT / 'configs/rp1/literature_adaptation_v8/method_contracts.json']
    for p in paths: source(p)
    protocol = dict(version='task-quality-audit-v1', sources=dict(FILES),
                    task='audit existing21dataset original baselines, saved1266 validations and comparison contracts',
                    reference_policy='training-only majority/prior/per-output mean; predefined persistence for five forecasts; OISST is deterministic diagnostic',
                    decision_policy='descriptive checks only; no universal quality cutoffs, statistical significance or application utility verdict',
                    comparison='same dataset/model/scoring/support/representation/budget/function/bits/access/null protocol; failures retained; side bytes and measured distortion remain outcomes',
                    repairs='append missing baseline and access metadata; no frozen historical model/embedding/threshold changes',
                    authorized_new_model_runs=0, robust_zero_runs=0)
    u.write(CFG, protocol)


def run():
    cfg = read(CFG)
    for p, sha in cfg['sources'].items(): assert u.sha(ROOT / p) == sha, p
    rr = read(u.OUT / 'details.json'); original = u.csvread(u.REPORT / 'use_impact_main_table.csv')
    grouped = defaultdict(list)
    for r in rr: grouped[(r['dataset'], r['method'])].append(r)
    base_rows = []
    for did in u.NAMES:
        b, pred, simple = baseline(did)
        base_rows.append(b); u.write(OUT / 'baselines' / (did + '.json'), b)
        print('BASELINE', did, b['task_quality_status'], b['limitations'], flush=True)
    checks = []; eligibility = []; changes = []
    for (did, method), records in sorted(grouped.items()):
        b, pred, simple = baseline(did); contracts = []
        for r in records:
            con = contract(r); contracts.append(con)
            c = control_summary(r['control_record']); mask = u.affected_mask(did, c['indices'])
            assert int(mask.sum()) == r['affected_scored_samples']
            affected = support_check(did, mask, pred, simple)
            old = r['scopes']['full']['metrics']['raw']
            current = u.metrics(did, u.data(did)['truth'], pred)
            for k, value in current.items():
                if value is not None: np.testing.assert_allclose(value, old[k], atol=1e-12, rtol=1e-12)
            checks.append(dict(dataset=did, method=method, repeat=r['repeat'],
                               contract=con, affected=affected, baseline_limitations=b['limitations']))
        assert len(records) == 3
        signatures = {x['group_id'] for x in contracts}
        assert len(signatures) == 1, (did, method, 'repeat contract changed')
        con = contracts[0]; affected = checks[-1]['affected']
        missing = sorted(set(v for c in contracts for v in c['notes']))
        local_flags = affected['flags']
        eligibility.append(dict(dataset=did, method=method, task_quality_status=b['task_quality_status'],
                                baseline_limitations=b['limitations'], affected_scope_limitations=local_flags,
                                affected_scope_audit=affected, comparison_group_id=con['group_id'],
                                resolved_information_access=con['access'],
                                resolved_comparison_group=con['resolved_comparison_group'],
                                condition_key=con['condition_key'], unresolved_evidence=missing,
                                source_records=[r['record'] for r in records],
                                detection_passes=sum(r['detection_pass'] is True for r in records),
                                task_interpretation='fixed-sample descriptive effects only; interpret listed class/sample limits',
                                cost_comparison_status='do not rank pipeline seconds across implementations; per-stage timing and external-reference costs require matching',
                                field_budget_outcome='pass_all' if all(r['declared_field_check']=='pass' and r['declared_embedding_budget_check']=='pass' for r in records) else 'failure_or_missing_retained'))
        if con['declared_comparison_group'] != con['resolved_comparison_group'] and con['resolved_comparison_group'] != 'no_additional_domain_information_declared':
            changes.append(dict(dataset=did, method=method, repair='recover_comparison_group_from_capability_or_sidecar',
                                previous=con['declared_comparison_group'], corrected=con['resolved_comparison_group'],
                                detector_access=con['access'], source=con['record'], model_runs=0))
        if con['recovered_contract'] or method == 'ECGMetadata':
            changes.append(dict(dataset=did, method=method,
                                repair='recover_capacity_representation_budget' if con['recovered_contract'] else 'expose_original_derived_statistics',
                                previous='missing from uniform comparison conditions',
                                corrected=con['recovered_contract'] or con['access'], source=con['record'], model_runs=0))
        print('PAIR', did, method, con['group_id'], local_flags, missing, flush=True)
    peers = defaultdict(list)
    for e in eligibility: peers[e['comparison_group_id']].append(e['method'])
    for e in eligibility:
        e['same_condition_methods'] = sorted(peers[e['comparison_group_id']])
        e['peer_method_count'] = len(e['same_condition_methods'])
        e['comparison_status'] = ('evidence_gap' if e['unresolved_evidence'] else 'same_condition_group' if e['peer_method_count'] > 1 else 'separate_condition_no_matched_peer')
        e['interpretation_status'] = ('requires_named_task_limitations' if e['baseline_limitations'] or e['affected_scope_limitations'] else 'descriptive_task_comparison')
    index = {(e['dataset'], e['method']): e for e in eligibility}
    augmented = []
    for row in original:
        new = dict(row)
        e = index.get((row['dataset'], row['method']))
        if e:
            new.update({k: v for k, v in e.items() if k not in ('dataset', 'method', 'source_records')})
        else:
            zero_status = 'input_unchanged_reuse_task' if row['status']=='evaluated_including_failures' else 'encoding_precheck_no_new_task_execution'
            new.update(task_quality_status=zero_status if row['group']=='zero_watermark' else 'not_executed_structure_incompatible',
                       comparison_status='zero_watermark_separate_protocol' if row['group']=='zero_watermark' else 'not_executed_structure_incompatible')
        augmented.append(new)
    u.csvwrite(REPORT / 'task_baseline_quality.csv', base_rows)
    u.csvwrite(REPORT / 'comparison_eligibility.csv', eligibility)
    u.csvwrite(REPORT / 'use_impact_main_table_audited.csv', augmented)
    u.csvwrite(REPORT / 'metadata_repairs.csv', changes)
    groups = [dict(group_id=g, dataset=g.split('-')[0], methods=sorted(ms), method_count=len(ms)) for g, ms in sorted(peers.items())]
    u.csvwrite(REPORT / 'comparison_groups.csv', groups)
    u.write(OUT / 'details.json', checks)
    # Include source hashes collected by the saved-output reader.
    FILES.update(u.SOURCES)
    summary = dict(datasets=21, direct_evaluated_pairs=len(eligibility), source_validation_records=len(checks),
                   main_rows=len(augmented), comparison_groups=len(groups),
                   comparison_status=dict(Counter(e['comparison_status'] for e in eligibility)),
                   baseline_flags={b['dataset']: b['limitations'] for b in base_rows if b['limitations']},
                   affected_scope_flagged_pairs=sum(bool(e['affected_scope_limitations']) for e in eligibility),
                   metadata_repairs=len(changes), new_embeddings=0, new_model_training=0, new_model_inference=0, new_robustness=0,
                   verification_status='analysis_complete_pending_independent_checks')
    u.write(OUT / 'summary.json', summary)
    u.write(OUT / 'source_receipt.json', dict(files=FILES, protocol_sha256=u.sha(CFG), details_sha256=u.sha(OUT/'details.json')))
    print('COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'run'])
    args = p.parse_args()
    (prepare if args.action == 'prepare' else run)()
