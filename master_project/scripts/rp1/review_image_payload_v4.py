"""Audit saved artifacts and append five declared adaptations without old reruns."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v4 as run, image_payload_attacks_v4 as attack
from scripts.rp1 import review_image_payload_v3 as previous
prior = previous.prior
csvread, csvwrite = prior.csvread, prior.csvwrite


def verify_coverage():
    protocol = run.lock(); counts = Counter(); localization = []
    paths = sorted((run.OUT/'execution').rglob('record.json'))
    assert len(paths) == 735, len(paths)
    for path in paths:
        r = run.read(path)
        assert r['protocol_sha256'] == run.sha(run.CFG/'protocol.json')
        for f, h in r['artifacts'].items(): assert run.sha(path.parent/f) == h
        counts['records_hashed'] += 1
        if r['phase'] != 'validation': continue
        did, name, repeat = r['dataset'], r['method'], r['repeat']
        c = run.context(did, 'validation')
        z = np.load(path.parent/'candidate.npz', allow_pickle=False)
        np.testing.assert_array_equal(z['indices'], c['idx'])
        expected = np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']), np.uint8))
        for field in ('positive', 'unmarked', 'other_data'):
            d = r[field]
            for bits, score, full in [('bits','score','payload_match'), ('paper_bits','paper_score','paper_payload_match')]:
                assert float(np.mean(np.asarray(d[bits]) == expected)) == d[score]
                assert bool(np.array_equal(d[bits], expected)) == d[full]
        cal = [run.read(run.location(did, name, 'calibration', j)/'record.json') for j in range(3)]
        previous.verify_decision(r, cal)
        counts['validation_scores_and_thresholds'] += 1
        diag = r['diagnostics']; pos = r['positive']
        detail = dict(dataset=did, method=name, repeat=repeat,
            numerical_rows=len(c['x']), selected_cells=diag['selected_cells'], committed_cells=diag['committed_cells'],
            changed_cells=r['changed_cells'], projected_cells=r['projection_changed_cells'],
            rejections=diag.get('rejected_by_constraints'), information_bits=64,
            coded_bits=diag.get('coded_bits',64), uncovered_embedding_positions=diag.get('uncovered_message_positions'),
            missing_bits=pos['missing_bits'], tied_bits=pos['tied_observed_bits'],
            published_score=pos['score'], published_full=pos['payload_match'],
            native_score=pos['paper_score'], native_full=pos['paper_payload_match'],
            inferred_missing_bits=pos['inferred_missing_bits'], native_changed_observed_pixels=pos['native_changed_observed_pixels'],
            detection_pass=r['validation']['detection_checks_pass'],
            cluster_assignment_changed=diag.get('assignments_sha256') != pos.get('assignments_sha256'),
            cluster_allocation_changed=diag.get('cluster_message_lengths') != pos.get('cluster_message_lengths'),
            embedding_cluster_counts=diag.get('cluster_counts'), received_cluster_counts=pos.get('cluster_counts'),
            embedding_cluster_allocation=diag.get('cluster_message_lengths'), received_cluster_allocation=pos.get('cluster_message_lengths'),
            decoder_extra={k:pos[k] for k in ('ambiguous_codewords','group_count','covered_groups','coded_bits') if k in pos},
            source_record=str(path.relative_to(ROOT)))
        # Recompute one credential per configuration, not the full negative sweep.
        if repeat == 0:
            method = run.instance(name, c); key = bytes.fromhex(r['key_hex']); payload = bytes.fromhex(r['payload_hex'])
            proposal, side, diagnostic = method.embed(c['x'], key, payload)
            assert side == run.read(path.parent/'side.json')
            assert diagnostic == diag
            values = c['rep'].decode(c['rep'].project(proposal.reshape(c['ticks'].shape), c['ticks'], 10)).astype(c['raw'].dtype)
            np.testing.assert_array_equal(values, z['values'])
            decoded = run.detect_case(method, c['x'], c['rep'].encode(values).reshape(c['x'].shape), side, key, payload)
            assert decoded == pos
            for k, v in run.base.existing.checks(c, values, proposal).items(): assert r[k] == v, (path,k)
            before = run.detect_case(method, c['x'], proposal, side, key, payload)
            detail.update(before_projection_score=before['score'], before_projection_full=before['payload_match'])
            task, prediction = run.evaluate(did, 'validation', values)
            np.testing.assert_array_equal(prediction, prior.load_prediction(path))
            assert task['metrics'] == r['task']['metrics']
            assert task.get('supplemental_task') == r['task'].get('supplemental_task')
            counts['configuration_embedding_receiver_task_replays'] += 1
        localization.append(detail)
    csvwrite(run.REPORT/'failure_localization.csv', localization)
    run.write(run.REPORT/'failure_localization.json', localization)
    run.write(run.OUT/'coverage_verification.json', dict(status='verified', counts=dict(counts),
        frozen_sources=len(protocol['frozen_files']),
        scope='all735 artifact hashes; all315 validation score/threshold arithmetic; one full replay per105 configurations',
        tests='10 mechanism tests passed before protocol freeze; no validation tuning'))
    print('COVERAGE_VERIFIED', dict(counts), flush=True)


def verify_attacks():
    attack.lock(); counts = Counter(); old = attack.old; c = old.context()
    for a in attack.ATTACKS:
        for level in attack.LEVELS:
            for j in range(3):
                cp = old.control_path(a,level,j); r = run.read(cp/'record.json')
                assert run.sha(cp/'arrays.npz') == r['arrays_sha256']
                counts['reused_controls_hashed'] += 1
    paths = sorted((attack.OUT/'execution').rglob('record.json')); assert len(paths) == 300, len(paths)
    classes = np.load(run.base.prior.directory('D15')/'model.npz',allow_pickle=False)['classes']
    for path in paths:
        r = run.read(path); assert r['protocol_sha256'] == run.sha(attack.CFG)
        for f,h in r['artifacts'].items(): assert run.sha(path.parent/f) == h
        source = ROOT/r['source_record']; cp = ROOT/r['control_record']
        assert run.sha(source) == r['source_sha256']
        assert run.sha(source.parent/'side.json') == r['source_side_sha256']
        assert run.sha(cp) == r['control_sha256']
        sr = run.read(source); side = run.read(source.parent/'side.json')
        for v in ('validation','paper_validation'): assert r[v]['threshold'] == sr[v]['threshold']
        previous.verify_decision(r)
        z = dict(np.load(cp.parent/'arrays.npz',allow_pickle=False))
        marked = np.load(source.parent/'candidate.npz',allow_pickle=False)['values']
        saved = np.load(path.parent/'candidate.npz',allow_pickle=False)
        values = saved['values']; np.testing.assert_array_equal(saved['indices'],c['idx'][z['positions']])
        np.testing.assert_array_equal(values,old.transform(marked,r['attack'],z))
        pred = np.load(path.parent/'prediction.npz',allow_pickle=False)['prediction']
        assert r['task_marked'] == old.class_metrics(z['target'],pred,classes)
        assert r['task_control'] == old.class_metrics(z['target'],z['prediction'],classes)
        assert r['class_flips'] == int(np.count_nonzero(pred != z['prediction']))
        assert r['stats_marked'] == old.stats(values)
        counts['processed_records_hashed_reconstructed_and_scored'] += 1
        if r['repeat'] == 0 and r['level'] in (10,90):
            ids = c['ids'].reshape(len(c['idx']),-1)[z['positions']].ravel()
            method = run.instance(r['method'],c,ids=ids)
            positive = run.detect_case(method,None,c['rep'].encode(values).reshape(-1,4),side,
                bytes.fromhex(sr['key_hex']),bytes.fromhex(sr['payload_hex']))
            assert positive == r['positive']
            np.testing.assert_array_equal(old.prediction(values,z['positions']),pred)
            counts['receiver_and_task_replays_at_extreme_levels'] += 1
    run.write(run.OUT/'robustness_verification.json',dict(status='verified',counts=dict(counts)))
    print('ATTACKS_VERIFIED',dict(counts),flush=True)


def prediction_changes(did, path, record):
    r = previous.prediction_changes(did,path,record)
    if did in ('D15','D24'):
        pred = prior.load_prediction(path)
        if pred.ndim == 1:
            for k in ('prediction_change_rmse','affected_prediction_change_rmse','prediction_change_max'): r.pop(k,None)
            r['note'] = 'Class IDs have no metric distance; label flips retained.'
    return r


def group_coverage():
    prior.prediction_changes = prediction_changes
    quality = {k:dict(v) for k,v in run.previous.QUALITY.items()}; quality['D16']['primary_metric'] = 'rmse_Wh'
    rows = []; supplemental = []
    for did in run.DATASETS:
        for name in run.NAMES:
            paths = [run.location(did,name,'validation',j)/'record.json' for j in range(3)]
            rs = [run.read(p) for p in paths]; first = rs[0]
            row = prior.summarize(paths,quality)
            row.update(evidence_group='full_original_declared_adaptation',
                comparison_group=f'{did}/same-support/64-information-bits/public-ID/10tick-1pctSD/39cal-59val/auxiliary-stratified',
                method_contract='reports/rp1_image_payload_v4/mechanism_crosswalk.md',
                message_policy='same64bit pseudorandom message per data/repeat across8 image-payload adaptations; Li historical buyer message differs',
                coded_bits=112 if name==run.methods.ZHOU else 64, parameters=first['parameters'], capability=first['capability'],
                partial_original_values_in_auxiliary=name==run.methods.HUANG,
                original_required=name==run.methods.HUANG,
                original_requirement_scope='four initial center vectors only; full original data not read' if name==run.methods.HUANG else 'no original data values',
                decoder_access_group='private-original-center-auxiliary' if name==run.methods.HUANG else 'no-original-values',
                public_configuration='training-frozen representation, schema, public IDs and parameters; private center/header requirements listed separately',
                private_header_bytes=86 if name==run.methods.ZHOU else 0,
                paper_detection_pass=sum(r['paper_validation']['detection_checks_pass'] for r in rs),
                paper_full_message_recovered=sum(r['positive']['paper_payload_match'] for r in rs),
                paper_bit_accuracy=[r['positive']['paper_score'] for r in rs],
                native_view='declared adaptation of original tie/image-postprocessing; not a complete source system',
                inferred_missing_bits=[r['positive']['inferred_missing_bits'] for r in rs],
                native_changed_observed_pixels=[r['positive']['native_changed_observed_pixels'] for r in rs],
                joint_detection_and_full_message=sum(r['validation']['detection_checks_pass'] and r['positive']['payload_match'] for r in rs),
                false_family_sources=[{field:sum(n.get(field,-1)>=r['validation']['threshold'] for n in r['null_trials'])
                    for field in ('unmarked_score','marked_score','wrong_message_score')} for r in rs],
                no_modified_cells=[r['changed_cells']==0 for r in rs],
                unverified_conditions='Hydraulic conventional attacks available; no new independent-input or training-use evidence; Zhou TTP/additive ownership excluded')
            if did in ('D12','D22'):
                row['supplemental_model'] = first['task']['supplemental_task']['model']
                row['supplemental_task_scopes'] = [r['task']['supplemental_task']['scopes'] for r in rs]
                for r in rs:
                    s = r['task']['supplemental_task']
                    supplemental.append(dict(dataset=did,method=name,repeat=r['repeat'],model=s['model'],model_sha256=s['model_sha256'],**s['scopes']))
            rows.append(row)
    old = run.read(ROOT/'reports/rp1_image_payload_v3/grouped_comparison.json')
    assert len(old)==84
    merged = old+rows; assert len({(r['dataset'],r['method']) for r in merged})==189
    csvwrite(run.REPORT/'new_methods_comparison.csv',rows)
    csvwrite(run.REPORT/'grouped_comparison.csv',merged)
    run.write(run.REPORT/'grouped_comparison.json',merged)
    csvwrite(run.REPORT/'supplemental_task_comparison.csv',supplemental)
    return rows,merged


def group_attacks():
    # This function's input aliases are module globals, set only in this reporting process.
    previous.run = run; previous.attack = attack
    rows = previous.group_attacks()
    old = run.read(ROOT/'reports/rp1_image_payload_v3/robustness_main_table.json')
    csvwrite(run.REPORT/'robustness_all8_methods.csv',old+rows)
    run.write(run.REPORT/'robustness_all8_methods.json',old+rows)
    return rows


def publish():
    assert run.read(run.OUT/'coverage_verification.json')['status']=='verified'
    assert run.read(run.OUT/'robustness_verification.json')['status']=='verified'
    rows,merged = group_coverage(); attacks = group_attacks()
    old = csvread(ROOT/'reports/rp1_image_payload_v3/current_formal_index.csv'); assert len(old)==714
    extra = []
    for row in rows:
        r = dict(row,group='direct_numeric_embedding',new_evidence_report='reports/rp1_image_payload_v4/report.md')
        if r['dataset']=='D15':
            rr = [a for a in attacks if a['method']==r['method']]
            r.update(image_payload_robustness_report='reports/rp1_image_payload_v4/report.md',image_payload_attack_profiles=20,
                image_payload_attack_detection_all3=sum(a['detection_pass']==3 for a in rr),
                image_payload_attack_full_recovery_all3=sum(a['full_message_recovered']==3 for a in rr))
        extra.append(r)
    csvwrite(run.REPORT/'current_formal_index.csv',old+extra)
    current = csvread(run.REPORT/'current_formal_index.csv')
    assert len(current)==819 and len({(r['dataset'],r['method']) for r in current})==819
    for a,b in zip(old,current):
        for k,v in a.items(): assert b[k]==v,(a['dataset'],a['method'],k)
    scope = run.read(ROOT/'configs/rp1/numerical_scope_v7/method_scope.json')
    scope.update(schema_version='numerical-scope-v8',previous_scope='configs/rp1/numerical_scope_v7/method_scope.json',
        authority='User supplied five full originals and requested continuing adaptations and centralized literature archive.',
        current_evidence='reports/rp1_image_payload_v4/report.md',current_formal_index='reports/rp1_image_payload_v4/current_formal_index.csv',
        image_payload_robustness_evidence='reports/rp1_image_payload_v4/robustness_all8_methods.csv',
        candidate_mechanism_audit='reports/rp1_image_payload_v4/candidate_mechanism_audit.csv',
        remaining_candidate_originals=None, literature_catalog='baselines_paper/catalog.json',
        method_count_policy='34 direct adapted method identities +5 zero; Huang has original-center auxiliary; Zhou is embedding/extraction core, not TTP system; not39 exact reproductions')
    scope['current_counts'].update(direct_methods=34,direct_combinations=714,direct_evaluated=590,direct_incompatible=124,direct_not_evaluated=0)
    scope['new_batch_implementation_allowlist'] += list(run.NAMES)
    scope['methods'] += [dict(method=name,decision='include',scope_group='direct_numeric_embedding',
        implementation_status='declared_adaptation_evaluated21_hydraulic_attacks_complete',
        mechanism_evidence='reports/rp1_image_payload_v4/mechanism_crosswalk.md',
        original_value_auxiliary=name==run.methods.HUANG,
        implementation_boundary='embedding_and_extraction_core_no_TTP' if name==run.methods.ZHOU else 'declared_numerical_and_subroutine_adaptation') for name in run.NAMES]
    run.write(ROOT/'configs/rp1/numerical_scope_v8/method_scope.json',scope)
    summary = dict(new_methods=list(run.NAMES),new_configurations=105,new_records=735,new_validation_records=315,
        reused_grouped_rows=84,grouped_rows=189,current_index_rows=819,unchanged_previous_rows=714,
        direct_methods=34,zero_methods=5,datasets=21,direct_evaluated=590,direct_incompatible=124,direct_pending=0,
        robustness_profiles=100,robustness_records=300,reused_controls=60,new_attack_embeddings=0,
        all8_robustness_profiles=160,all8_robustness_records=480,supplemental_task_records=30,
        by_method={name:dict(evaluated_datasets=21,
            detection_all3=sum(r['detection_pass']==3 for r in rows if r['method']==name),
            native_detection_all3=sum(r['paper_detection_pass']==3 for r in rows if r['method']==name),
            full_message_all3=sum(r['full_message_recovered']==3 for r in rows if r['method']==name),
            native_full_message_all3=sum(r['paper_full_message_recovered']==3 for r in rows if r['method']==name),
            joint_detection_and_full_all3=sum(r['joint_detection_and_full_message']==3 for r in rows if r['method']==name),
            attack_detection_all3=sum(r['detection_pass']==3 for r in attacks if r['method']==name),
            attack_full_message_all3=sum(r['full_message_recovered']==3 for r in attacks if r['method']==name)) for name in run.NAMES})
    run.write(run.OUT/'summary.json',summary); print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify-coverage','verify-attacks','publish']);args=p.parse_args()
    if args.action=='verify-coverage':verify_coverage()
    elif args.action=='verify-attacks':verify_attacks()
    else:publish()
