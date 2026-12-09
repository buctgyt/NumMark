"""Coverage/attack integrity checks, grouped tables and preserved global index."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v3 as run, image_payload_attacks_v3 as attack
from scripts.rp1 import review_image_payload_v1 as prior
from watermark.benchmark.detection_protocol import upper_binomial
csvread, csvwrite = prior.csvread, prior.csvwrite


def verify_decision(r, calibration=None):
    for field, score in [('validation', 'score'), ('paper_validation', 'paper_score')]:
        if field not in r: continue
        v = r[field]; threshold = v['threshold']
        if calibration is not None:
            expected = float(np.nextafter(max(s for c in calibration for s in
                [c['unmarked'][score], c['other_data'][score]]+[n[score] for n in c['null_trials']]), np.inf))
            assert threshold == expected
        false = sum(n[score] >= threshold for n in r['null_trials'])
        assert false == v['wrong_family_false_count']
        assert upper_binomial(false, 59) == v['conditional_upper95']
        assert v['detection_checks_pass'] == bool(r['positive'][score] >= threshold and
            r['unmarked'][score] < threshold and r['other_data'][score] < threshold and upper_binomial(false, 59) <= .05)


def verify_coverage():
    run.lock(); run.REPORT.mkdir(parents=True, exist_ok=True)
    paths = sorted((run.OUT/'execution').rglob('record.json')); assert len(paths) == 273, len(paths)
    counts = Counter(); localization = []
    for path in paths:
        r = run.read(path); assert r['protocol_sha256'] == run.sha(run.CFG/'protocol.json')
        for f, h in r['artifacts'].items(): assert run.sha(path.parent/f) == h
        counts['records_hashed'] += 1
        if r['phase'] != 'validation': continue
        did, name, repeat = r['dataset'], r['method'], r['repeat']; c = run.context(did, 'validation')
        arrays = np.load(path.parent/'candidate.npz', allow_pickle=False)
        np.testing.assert_array_equal(arrays['indices'], c['idx']); values = arrays['values']
        method = run.instance(name, c); key = bytes.fromhex(r['key_hex']); payload = bytes.fromhex(r['payload_hex'])
        proposal, side, diagnostic = method.embed(c['x'], key, payload)
        pub = c['rep'].decode(c['rep'].project(proposal.reshape(c['ticks'].shape), c['ticks'], 10)).astype(c['raw'].dtype)
        np.testing.assert_array_equal(pub, values)
        y = c['rep'].encode(values).reshape(c['x'].shape)
        decoded = run.detect_case(method, c['x'], y, side, key, payload)
        assert decoded == r['positive']
        for k, v in run.base.existing.checks(c, values, proposal).items(): assert r[k] == v, (path, k)
        cal = [run.read(run.location(did, name, 'calibration', j)/'record.json') for j in range(3)]
        verify_decision(r, cal); counts['validation_reembedding_and_decoding'] += 1
        before = run.detect_case(method, c['x'], proposal, side, key, payload)
        localization.append(dict(dataset=did, method=name, repeat=repeat,
            numerical_rows=len(c['x']), selected_cells=diagnostic['selected_cells'],
            committed_cells=diagnostic['committed_cells'], changed_cells=r['changed_cells'],
            constraint_rejections=diagnostic['rejected_by_constraints'], projected_cells=r['projection_changed_cells'],
            before_projection_score=before['score'], published_score=decoded['score'],
            before_projection_full=before['payload_match'], published_full=decoded['payload_match'],
            missing_bits=decoded['missing_bits'], tied_bits=decoded['tied_observed_bits'],
            detection_pass=r['validation']['detection_checks_pass'],
            limitation=('no_eligible_cells' if not diagnostic['selected_cells'] else
                'no_committed_cells' if not diagnostic['committed_cells'] else
                'message_incomplete_before_projection' if not before['payload_match'] else
                'message_lost_after_projection' if not decoded['payload_match'] else
                'negative_detection_failed' if not r['validation']['detection_checks_pass'] else 'basic_checks_pass')))
        if repeat == 0:
            task, prediction = run.evaluate(did, 'validation', values)
            np.testing.assert_array_equal(prediction, prior.load_prediction(path))
            assert task['metrics'] == r['task']['metrics']
            assert task.get('supplemental_task') == r['task'].get('supplemental_task')
            counts['configuration_task_replays'] += 1
    csvwrite(run.REPORT/'failure_localization.csv', localization)
    run.write(run.OUT/'coverage_verification.json', dict(status='verified', counts=dict(counts),
        tests='Gort cached positions, embedded values and decoding exactly match original with signed values, constraints and content/key changes'))
    print('COVERAGE_VERIFIED', dict(counts), flush=True)


def verify_attacks():
    attack.lock(); counts = Counter()
    # Independently compare new shared controls to the existing attack code on
    # Li's same64-cycle support; its marked data is ignored, never rewritten.
    for a in attack.ATTACKS:
        for level in attack.LEVELS:
            for repeat in range(3):
                cp = attack.control_path(a, level, repeat); cr = run.read(cp/'record.json')
                assert run.sha(cp/'arrays.npz') == cr['arrays_sha256']
                z = dict(np.load(cp/'arrays.npz', allow_pickle=False))
                old = attack.previous.attacked('Li2005-adapted', a, level, repeat)
                for key, index in [('positions', 3), ('target', 4), ('unmarked', 6), ('other', 7), ('mask', 8), ('donors', 9)]:
                    np.testing.assert_array_equal(z[key], old[index])
                counts['controls_equal_existing_attack_definition'] += 1
    paths = sorted((attack.OUT/'execution').rglob('record.json')); assert len(paths) == 180, len(paths)
    c = attack.context()
    for path in paths:
        r = run.read(path); assert r['protocol_sha256'] == run.sha(attack.CFG)
        for f, h in r['artifacts'].items(): assert run.sha(path.parent/f) == h
        assert run.sha(ROOT/r['source_record']) == r['source_sha256']
        assert run.sha(ROOT/r['control_record']) == r['control_sha256']
        source = run.read(ROOT/r['source_record'])
        assert source['validation']['threshold'] == r['validation']['threshold']
        assert source.get('paper_validation', source['validation'])['threshold'] == r['paper_validation']['threshold']
        z = dict(np.load((ROOT/r['control_record']).parent/'arrays.npz', allow_pickle=False))
        original = np.load((ROOT/r['source_record']).parent/'candidate.npz', allow_pickle=False)['values']
        expected = attack.transform(original, r['attack'], z)
        values = np.load(path.parent/'candidate.npz', allow_pickle=False)['values']
        np.testing.assert_array_equal(expected, values)
        verify_decision(r)
        pred = np.load(path.parent/'prediction.npz', allow_pickle=False)['prediction']
        classes = np.load(run.base.prior.directory('D15')/'model.npz', allow_pickle=False)['classes']
        assert r['task_marked'] == attack.class_metrics(z['target'], pred, classes)
        assert r['task_control'] == attack.class_metrics(z['target'], z['prediction'], classes)
        assert r['class_flips'] == int(np.count_nonzero(pred != z['prediction']))
        assert r['stats_marked'] == attack.stats(values)
        counts['processed_records_hashed_reconstructed_and_scored'] += 1
        if r['repeat'] == 0 and r['level'] in (10, 90):
            ids = c['ids'].reshape(len(c['idx']), -1)[z['positions']].ravel()
            method = run.instance(r['method'], c, ids=ids)
            decoded = run.detect_case(method, None, c['rep'].encode(values).reshape(-1, 4), {},
                bytes.fromhex(source['key_hex']), bytes.fromhex(source['payload_hex']))
            assert decoded == r['positive']
            np.testing.assert_array_equal(attack.prediction(values, z['positions']), pred)
            counts['receiver_and_task_replays_at_extreme_levels'] += 1
    run.write(run.OUT/'robustness_verification.json', dict(status='verified', counts=dict(counts)))
    print('ATTACKS_VERIFIED', dict(counts), flush=True)


old_changes = prior.prediction_changes


def prediction_changes(did, path, record):
    if did in run.PREVIOUS: return old_changes(did, path, record)
    c = run.context(did, 'validation'); a = c['a']; pred = prior.load_prediction(path)
    before = run.base.control(did, 'validation')[1]['represented_prediction']
    delta = pred-before
    if did in ('D09', 'D10'):
        pm = a['split'][a['task_target_indices']] == 3
        affected = np.isin(a['task_input_indices'][pm], c['idx']).any(axis=1)
    elif did == 'D16':
        rows = np.flatnonzero((a['split'] == 3) & a['eligible'])
        affected = np.isin(rows[:, None]-np.arange(6)[None, :], c['idx']).any(axis=1)
    else:
        rows = np.flatnonzero((a['split'] == 3) & a.get('eligible', np.ones(len(a['split']), bool)))
        affected = np.isin(rows, c['idx'])
    assert len(affected) == len(pred)
    r = dict(output_exactly_preserved=bool(np.array_equal(pred, before)), affected_scored_outputs=int(affected.sum()))
    if did in run.domain.CLASSES:
        prev = before.argmax(1) if before.ndim == 2 else before >= .5 if did == 'D01' else before
        after = pred.argmax(1) if pred.ndim == 2 else pred >= .5 if did == 'D01' else pred
        r['class_flips'] = int(np.count_nonzero(prev != after))
    if did == 'D20':
        threshold = np.load(run.base.prior.directory(did)/'model.npz', allow_pickle=False)['threshold']
        changes = (pred >= threshold) != (before >= threshold)
        r['multilabel_decisions_changed'] = int(changes.sum())
        r['records_with_any_label_changed'] = int(changes.any(axis=1).sum())
    if did not in run.domain.CLASSES or pred.ndim == 2 or did == 'D01':
        r.update(prediction_change_rmse=float(np.sqrt(np.mean(delta**2))),
            affected_prediction_change_rmse=float(np.sqrt(np.mean(delta[affected]**2))) if affected.any() else None,
            prediction_change_max=float(abs(delta).max()))
    else: r['note'] = 'Class identifiers have no metric distance; report label flips rather than label RMSE.'
    return r


def group_coverage():
    prior.prediction_changes = prediction_changes
    quality = {k:dict(v) for k, v in run.QUALITY.items()}
    quality['D16']['primary_metric'] = 'rmse_Wh'
    rows = []; supplemental = []
    for did in run.ALL_DATASETS:
        for name in run.NAMES:
            paths = [run.location(did, name, 'validation', j)/'record.json' for j in range(3)]
            rs = [run.read(p) for p in paths]
            row = prior.summarize(paths, quality)
            row.update(evidence_group='author_or_original_mechanism_adaptation', reused=did in run.PREVIOUS,
                message_policy='same64bit image-payload seed scheme, phases separated; methods share message per data/repeat',
                parameters=rs[0]['parameters'],
                paper_detection_pass=sum(r.get('paper_validation', r['validation'])['detection_checks_pass'] for r in rs),
                paper_full_message_recovered=sum(r['positive'].get('paper_payload_match', r['positive']['payload_match']) for r in rs),
                paper_bit_accuracy=[r['positive'].get('paper_score', r['positive']['score']) for r in rs],
                no_modified_cells=[r['changed_cells'] == 0 for r in rs],
                joint_detection_and_full_message=sum(r['validation']['detection_checks_pass'] and r['positive']['payload_match'] for r in rs),
                unverified_conditions='D15 attack supplement available; new independent-data and training-use evidence not added for these methods',
                task_baseline_limitations=quality[did]['limitations'])
            if did in ('D12', 'D22'):
                row['supplemental_model'] = rs[0]['task']['supplemental_task']['model']
                row['supplemental_task_scopes'] = [r['task']['supplemental_task']['scopes'] for r in rs]
                for r in rs:
                    s = r['task']['supplemental_task']
                    supplemental.append(dict(dataset=did, method=name, repeat=r['repeat'], model=s['model'],
                        model_sha256=s['model_sha256'], **s['scopes']))
            rows.append(row)
        rows.append(prior.summarize(prior.ref_paths(did), quality, reused=True))
    csvwrite(run.REPORT/'grouped_comparison.csv', rows)
    run.write(run.REPORT/'grouped_comparison.json', rows)
    csvwrite(run.REPORT/'supplemental_task_comparison.csv', supplemental)
    return rows


def group_attacks():
    rows = []; details = []
    for name in run.NAMES:
        for a in attack.ATTACKS:
            for level in attack.LEVELS:
                paths = [attack.OUT/'execution'/name/a/str(level)/f'r{j}'/'record.json' for j in range(3)]
                rs = [run.read(p) for p in paths]
                row = dict(dataset='D15', method=name, attack=a, nominal_percent=level,
                    detection_pass=sum(r['validation']['detection_checks_pass'] for r in rs),
                    paper_detection_pass=sum(r['paper_validation']['detection_checks_pass'] for r in rs),
                    full_message_recovered=sum(r['positive']['payload_match'] for r in rs),
                    paper_full_message_recovered=sum(r['positive']['paper_payload_match'] for r in rs),
                    bit_accuracy=[r['positive']['score'] for r in rs], erased_bits=[r['positive']['erased_bits'] for r in rs],
                    thresholds=[r['validation']['threshold'] for r in rs],
                    conditional_upper95=[r['validation']['conditional_upper95'] for r in rs],
                    selected_units=[r['selected_units'] for r in rs], denominator=rs[0]['rate_denominator'],
                    realized_selected_percent=[100*r['selected_units']/r['rate_denominator'] for r in rs],
                    retained_cycles=[r['retained_cycles'] for r in rs],
                    control_macro_f1=[r['task_control']['macro_f1'] for r in rs],
                    marked_macro_f1=[r['task_marked']['macro_f1'] for r in rs],
                    watermark_macro_f1_degradation=[r['task_control']['macro_f1']-r['task_marked']['macro_f1'] for r in rs],
                    class_flips=[r['class_flips'] for r in rs],
                    watermark_nrmse=[r['watermark_nrmse'] for r in rs], processing_nrmse=[r['processing_nrmse'] for r in rs],
                    field_constraint_violations=[r['stats_marked']['below_lower']+r['stats_marked']['above_upper'] for r in rs],
                    records=[str(p.relative_to(ROOT)) for p in paths],
                    new_embedding=False, interpretation='conditional on frozen64-cycle input; no monotonicity assumption or population inference')
                rows.append(row)
                for p, r in zip(paths, rs):
                    details.append(dict(dataset='D15', method=name, attack=a, level=level, repeat=r['repeat'],
                        detection=r['validation']['detection_checks_pass'], native_detection=r['paper_validation']['detection_checks_pass'],
                        full_message=r['positive']['payload_match'], score=r['positive']['score'],
                        control_task=r['task_control'], marked_task=r['task_marked'], stats_marked=r['stats_marked'],
                        class_flips=r['class_flips'], record=str(p.relative_to(ROOT))))
    csvwrite(run.REPORT/'robustness_main_table.csv', rows)
    csvwrite(run.REPORT/'robustness_validation_details.csv', details)
    run.write(run.REPORT/'robustness_main_table.json', rows)
    return rows


def publish():
    assert run.read(run.OUT/'coverage_verification.json')['status'] == 'verified'
    assert run.read(run.OUT/'robustness_verification.json')['status'] == 'verified'
    rows = group_coverage(); attacks = group_attacks()
    indexed = {(r['dataset'], r['method']):r for r in rows if r['method'] in run.NAMES}
    previous = csvread(ROOT/'reports/rp1_image_payload_v2/current_formal_index.csv'); assert len(previous) == 714
    current = []; replacements = 0
    for old in previous:
        key = old['dataset'], old['method']; r = dict(old)
        if old['status'] == 'not_evaluated' and key in indexed:
            r = dict(indexed[key], group='direct_numeric_embedding', new_evidence_report='reports/rp1_image_payload_v3/report.md')
            replacements += 1
        if key[0] == 'D15' and key[1] in run.NAMES:
            rs = [a for a in attacks if a['method'] == key[1]]
            r.update(image_payload_robustness_report='reports/rp1_image_payload_v3/report.md',
                image_payload_attack_profiles=20,
                image_payload_attack_detection_all3=sum(a['detection_pass'] == 3 for a in rs),
                image_payload_attack_full_recovery_all3=sum(a['full_message_recovered'] == 3 for a in rs))
        current.append(r)
    assert replacements == 39
    csvwrite(run.REPORT/'current_formal_index.csv', current)
    roundtrip = csvread(run.REPORT/'current_formal_index.csv')
    for old, new in zip(previous, roundtrip):
        if old['status'] != 'not_evaluated':
            for k, v in old.items(): assert new[k] == v, (old['dataset'], old['method'], k)
    scope = run.read(ROOT/'configs/rp1/numerical_scope_v6/method_scope.json')
    scope.update(schema_version='numerical-scope-v7', previous_scope='configs/rp1/numerical_scope_v6/method_scope.json',
        current_evidence='reports/rp1_image_payload_v3/report.md', current_formal_index='reports/rp1_image_payload_v3/current_formal_index.csv',
        image_payload_robustness_evidence='reports/rp1_image_payload_v3/robustness_main_table.csv')
    scope['current_counts'].update(direct_evaluated=485, direct_not_evaluated=0)
    for method in scope['methods']:
        if method['method'] in run.NAMES:
            method['implementation_status'] = 'adapted_evaluated21_hydraulic_robustness_complete'
    run.write(ROOT/'configs/rp1/numerical_scope_v7/method_scope.json', scope)
    panel = [r for r in rows if r['method'] in run.NAMES]
    summary = dict(new_configurations=39, new_records=273, new_validation_records=117,
        panel_configurations=63, reused_panel_configurations=24, reused_Li_reference_configurations=21,
        grouped_rows=84, current_index_rows=714, unchanged_previous_rows=675,
        direct_methods=29, zero_methods=5, datasets=21, direct_evaluated=485, direct_incompatible=124, direct_pending=0,
        robustness_dataset='D15', robustness_configurations=60, robustness_records=180, robustness_shared_controls=60,
        robustness_new_embeddings=0, supplemental_task_records=18,
        by_method={name:dict(evaluated_datasets=21,
            detection_all3=sum(r['detection_pass'] == 3 for r in panel if r['method'] == name),
            native_detection_all3=sum(r['paper_detection_pass'] == 3 for r in panel if r['method'] == name),
            full_message_all3=sum(r['full_message_recovered'] == 3 for r in panel if r['method'] == name),
            joint_detection_and_full_all3=sum(r['joint_detection_and_full_message'] == 3 for r in panel if r['method'] == name),
            attack_detection_all3=sum(r['detection_pass'] == 3 for r in attacks if r['method'] == name),
            attack_full_message_all3=sum(r['full_message_recovered'] == 3 for r in attacks if r['method'] == name)) for name in run.NAMES})
    run.write(run.OUT/'summary.json', summary); print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['verify-coverage', 'verify-attacks', 'publish']); args = p.parse_args()
    if args.action == 'verify-coverage': verify_coverage()
    elif args.action == 'verify-attacks': verify_attacks()
    else: publish()
