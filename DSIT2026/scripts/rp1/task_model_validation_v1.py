"""Frozen small task-model comparison; re-score saved numeric watermark artifacts.

Stages are separate: prepare -> fit -> evaluate. No embedding/detection calls.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import argparse
import hashlib
import json
import platform
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'artifacts/task_model_validation_v1_deps'), str(ROOT), str(ROOT / 'src')]
import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scripts.rp1 import use_impact_v1 as u

CFG = ROOT / 'configs/rp1/task_model_validation_v1/protocol.json'
OUT = ROOT / 'results/rp1_task_model_validation_v1'
REPORT = ROOT / 'reports/rp1_task_model_validation_v1'
read, write, sha = u.read, u.write, u.sha
csvread, csvwrite = u.csvread, u.csvwrite


def now():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def source_records():
    cfg = read(CFG)
    return [r for r in read(ROOT / cfg['artifact_source']) if r['dataset'] in cfg['datasets']]


@lru_cache(None)
def dataset(did):
    with np.load(u.cover.directory(did) / 'prepared.npz', allow_pickle=False) as z:
        a = dict(z)
    a['classes'] = np.unique(a['target'][a['split'] == 0])
    return a


def features(did, idx, values=None):
    a = dataset(did)
    x = a['values'][idx] if values is None else values
    if did == 'D12':
        x = np.column_stack([x, a['protected_encoded'][idx]])
    return np.asarray(x, dtype=np.float64)


def metrics(y, p, classes):
    cm = np.array([[int(np.sum((y == a) & (p == b))) for b in classes] for a in classes])
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    return dict(n=len(y), accuracy=float(np.mean(y == p)), macro_f1=float(f1.mean()),
                classes=classes.tolist(), support=support.tolist(), predicted_counts=predicted.tolist(),
                correct_counts=tp.tolist(), f1_per_class=f1.tolist(),
                recall=[float(v / n) if n else None for v, n in zip(tp, support)],
                missing_classes=classes[support == 0].tolist(),
                zero_recall_classes=classes[(support > 0) & (tp == 0)].tolist(), confusion_matrix=cm.tolist())


def compare(y, before, after, before_m, after_m):
    drop = float(before_m['macro_f1'] - after_m['macro_f1'])
    n = int(np.sum(before != after))
    return dict(label_changes=n, label_change_fraction=n / len(y), labels_identical=n == 0,
                harmed_correct_predictions=int(np.sum((before == y) & (after != y))),
                repaired_wrong_predictions=int(np.sum((before != y) & (after == y))),
                macro_f1_degradation=drop, accuracy_degradation=float(before_m['accuracy'] - after_m['accuracy']),
                no_primary_degradation=drop <= 1e-12,
                sensitivity={str(t): drop * 100 <= t + 1e-10 for t in read(CFG)['sensitivity_allowed_macro_f1_drop_pp']})


def prepare():
    assert not (OUT / 'input_receipt.json').exists(), 'Existing run is immutable; use its next stage.'
    cfg = read(CFG)
    assert sklearn.__version__ == cfg['dependencies']['scikit-learn']
    paths = {CFG, Path(__file__), ROOT / cfg['artifact_source'], ROOT / cfg['main_table_source'],
             ROOT / 'results/rp1_task_quality_audit_v1/verification.json',
             ROOT / 'scripts/rp1/use_impact_v1.py'}
    counts, splits = Counter(), {}
    for did in cfg['datasets']:
        directory = u.cover.directory(did)
        paths.update([directory / 'prepared.npz', directory / 'model.npz'])
        a = dataset(did)
        for i in range(4):
            for j in range(i):
                assert not set(a['group_ids'][a['split'] == i]) & set(a['group_ids'][a['split'] == j])
        # Read train/development class support only before fitting, not new validation scores.
        splits[did] = {str(k): dict(rows=int(np.sum(a['split'] == k)),
                                   row_ids_sha256=digest(a['row_ids'][a['split'] == k])) for k in range(4)}
        for k in (0, 1):
            splits[did][str(k)]['class_counts'] = {str(c): int(np.sum(a['target'][a['split'] == k] == c)) for c in a['classes']}
    for r in source_records():
        counts[r['dataset']] += 1
        rp = ROOT / r['record']
        assert sha(rp) == r['record_sha256']
        cp = rp.parent / 'candidate.npz'
        u.artifact_check(read(rp), cp)
        crp = ROOT / r['control_record']
        ca = crp.parent / ('controls.npz' if (crp.parent / 'controls.npz').exists() else 'arrays.npz')
        paths.update([rp, cp, crp, ca])
    assert dict(counts) == cfg['expected_artifacts']
    write(OUT / 'input_receipt.json', dict(created=now(), protocol_sha256=sha(CFG),
        sources={rel(p): sha(p) for p in sorted(paths)}, splits=splits,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         sklearn=sklearn.__version__, joblib=joblib.__version__),
        counts=dict(counts), expected_pairs=37, plan_frozen_before_fits=True))
    print(json.dumps(dict(stage='prepared', counts=dict(counts))), flush=True)


def check_inputs():
    receipt = read(OUT / 'input_receipt.json')
    for p, h in receipt['sources'].items():
        assert sha(ROOT / p) == h, p
    return receipt


def make_model(spec):
    seed = read(CFG)['seed']
    if spec['family'] == 'ExtraTreesClassifier':
        return ExtraTreesClassifier(**spec['parameters'], random_state=seed)
    return make_pipeline(StandardScaler(), SVC(**spec['parameters'], random_state=seed))


def fit():
    check_inputs()
    assert not (OUT / 'selection.json').exists()
    cfg, selected, candidates = read(CFG), {}, []
    for did in cfg['datasets']:
        a = dataset(did)
        tr, dev = [np.flatnonzero(a['split'] == k) for k in (0, 1)]
        xx, dx = features(did, tr), features(did, dev)
        records = []
        for rank, spec in enumerate(cfg['candidates_in_tie_order']):
            folder = OUT / 'models' / did / spec['id']
            rp = folder / 'record.json'
            if rp.exists():
                r = read(rp)
                assert r['protocol_sha256'] == sha(CFG)
                if r['status'] == 'complete':
                    assert sha(ROOT / r['model']) == r['model_sha256']
                records.append(r)
                candidates.append(r)
                continue
            print(json.dumps(dict(stage='fit', dataset=did, candidate=spec['id'])), flush=True)
            start = time.perf_counter()
            r = dict(dataset=did, candidate=spec['id'], tie_order=rank, protocol_sha256=sha(CFG),
                     train_rows=len(tr), development_rows=len(dev), started=now())
            try:
                model = make_model(spec)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model.fit(xx, a['target'][tr])
                    fit_seconds = time.perf_counter() - start
                    tick = time.perf_counter()
                    pred = model.predict(dx)
                folder.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, folder / 'model.joblib', compress=3)
                np.savez_compressed(folder / 'development.npz', indices=dev, truth=a['target'][dev], prediction=pred)
                r.update(status='complete', development=metrics(a['target'][dev], pred, a['classes']),
                         fit_seconds=fit_seconds, development_inference_seconds=time.perf_counter()-tick,
                         model=rel(folder / 'model.joblib'), model_sha256=sha(folder / 'model.joblib'),
                         development_predictions_sha256=sha(folder / 'development.npz'),
                         warnings=[str(w.message) for w in caught])
            except Exception as exc:
                r.update(status='failed', error=repr(exc))
            r['completed'] = now()
            write(rp, r)
            records.append(r)
            candidates.append(r)
            print(json.dumps(r), flush=True)
        good = [r for r in records if r['status'] == 'complete']
        assert good, did
        winner = sorted(good, key=lambda r: (-r['development']['macro_f1'], r['tie_order']))[0]
        selected[did] = dict(candidate=winner['candidate'], model=winner['model'], model_sha256=winner['model_sha256'],
                             development_macro_f1=winner['development']['macro_f1'], record=rel(OUT/'models'/did/winner['candidate']/'record.json'))
    # This receipt is written before evaluate is allowed to compute validation predictions.
    write(OUT / 'selection.json', dict(frozen=now(), protocol_sha256=sha(CFG),
         input_receipt_sha256=sha(OUT/'input_receipt.json'), selection_data='split=1 only; fit split=0', selected=selected))
    csvwrite(REPORT/'development_candidates.csv', [{k: v for k, v in r.items() if k != 'development'} |
             {f'development_{k}': v for k, v in r.get('development', {}).items()} for r in candidates])


def evaluate():
    check_inputs()
    assert not (OUT / 'summary.json').exists()
    sel = read(OUT / 'selection.json')
    assert sel['protocol_sha256'] == sha(CFG)
    old = source_records()
    main = {(r['dataset'], r['method']): r for r in csvread(ROOT/read(CFG)['main_table_source'])}
    details, baseline_rows, class_rows, long = [], [], [], []
    for did in read(CFG)['datasets']:
        selected = sel['selected'][did]
        modelpath = ROOT / selected['model']
        assert sha(modelpath) == selected['model_sha256']
        model = joblib.load(modelpath)
        a = dataset(did)
        rows = np.flatnonzero((a['split'] == 3) & a.get('eligible', np.ones(len(a['split']), bool)))
        yy = a['target'][rows]
        start = time.perf_counter()
        raw = model.predict(features(did, rows))
        raw_seconds = time.perf_counter() - start
        oldraw = u.labels(did, u.full_raw(did))
        assert len(oldraw) == len(raw)
        newm, oldm = metrics(yy, raw, a['classes']), metrics(yy, oldraw, a['classes'])
        folder = OUT / 'baselines' / did
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'prediction.npz', indices=rows, truth=yy, prediction=raw, old_prediction=oldraw)
        base = dict(dataset=did, dataset_name=u.NAMES[did], selected_model=selected['candidate'],
                    model_sha256=selected['model_sha256'], old=oldm, new=newm, raw_inference_seconds=raw_seconds,
                    prediction_sha256=sha(folder/'prediction.npz'), selection_sha256=sha(OUT/'selection.json'))
        write(folder/'record.json', base)
        baseline_rows.append(dict(dataset=did, dataset_name=u.NAMES[did], selected_model=selected['candidate'],
            development_macro_f1=selected['development_macro_f1'], old_accuracy=oldm['accuracy'], new_accuracy=newm['accuracy'],
            old_macro_f1=oldm['macro_f1'], new_macro_f1=newm['macro_f1'],
            old_zero_recall_classes=oldm['zero_recall_classes'], new_zero_recall_classes=newm['zero_recall_classes'],
            validation_rows=len(rows), raw_inference_seconds=raw_seconds, model_sha256=selected['model_sha256']))
        for j, c in enumerate(a['classes']):
            class_rows.append(dict(dataset=did, label=int(c), train_count=int(np.sum(a['target'][a['split']==0]==c)),
                development_count=int(np.sum(a['target'][a['split']==1]==c)), validation_count=newm['support'][j],
                old_recall=oldm['recall'][j], new_recall=newm['recall'][j], old_f1=oldm['f1_per_class'][j], new_f1=newm['f1_per_class'][j]))
        controls = {}
        for oldr in [r for r in old if r['dataset'] == did]:
            cp = ROOT/oldr['record']
            with np.load(cp.parent/'candidate.npz', allow_pickle=False) as z:
                idx, values = z['indices'], z['values']
            assert np.all(a['split'][idx] == 3) and len(np.unique(idx)) == len(idx)
            loc = np.searchsorted(rows, idx)
            np.testing.assert_array_equal(rows[loc], idx)
            crp = ROOT/oldr['control_record']
            arrp = crp.parent/('controls.npz' if (crp.parent/'controls.npz').exists() else 'arrays.npz')
            key = str(arrp)
            control_reused = key in controls
            if not control_reused:
                with np.load(arrp, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['indices'], idx)
                    represented = z['represented']
                tick = time.perf_counter()
                rp = model.predict(features(did, idx, represented))
                controls[key] = (idx.copy(), rp, time.perf_counter()-tick)
            controlidx, rp, repseconds = controls[key]
            np.testing.assert_array_equal(idx, controlidx)
            tick = time.perf_counter()
            wp = model.predict(features(did, idx, values))
            wmseconds = time.perf_counter()-tick
            fullrep, fullwm = raw.copy(), raw.copy()
            fullrep[loc], fullwm[loc] = rp, wp
            outdir = OUT/'execution'/did/oldr['method']/f"r{oldr['repeat']}"
            outdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(outdir/'prediction.npz', indices=idx, raw=raw[loc], represented=rp, watermarked=wp)
            scopes = {}
            for scope, where in [('full', np.arange(len(rows))), ('affected', loc)]:
                truth = yy[where]
                preds = dict(raw=raw[where], represented=fullrep[where], watermarked=fullwm[where])
                ms = {k: metrics(truth, p, a['classes']) for k, p in preds.items()}
                changes = {label: compare(truth, preds[b], preds[w], ms[b], ms[w]) for label, b, w in
                           [('representation', 'raw', 'represented'), ('watermark', 'represented', 'watermarked'), ('total', 'raw', 'watermarked')]}
                oldsc = oldr['scopes'][scope]
                newch = changes['watermark']
                oldch = oldsc['paired_changes']['watermark']
                diff = dict(old_label_changes=oldch['label_changes'], new_label_changes=newch['label_changes'],
                            label_preservation_conclusion_changed=oldch['labels_identical'] != newch['labels_identical'],
                            old_macro_f1_degradation=oldsc['watermark_primary_degradation'], new_macro_f1_degradation=newch['macro_f1_degradation'],
                            no_degradation_conclusion_changed=(oldsc['watermark_primary_degradation'] <= 1e-12) != newch['no_primary_degradation'])
                scopes[scope] = dict(metrics=ms, changes=changes, old_new_comparison=diff)
                long.append(dict(dataset=did, method=oldr['method'], repeat=oldr['repeat'], scope=scope,
                    selected_model=selected['candidate'], scored_records=len(where), **diff,
                    new_raw_macro_f1=ms['raw']['macro_f1'], new_represented_macro_f1=ms['represented']['macro_f1'], new_watermarked_macro_f1=ms['watermarked']['macro_f1'],
                    missing_true_classes=ms['raw']['missing_classes'], raw_zero_recall_classes=ms['raw']['zero_recall_classes'],
                    new_watermarked_zero_recall_classes=ms['watermarked']['zero_recall_classes'],
                    representation=changes['representation'], watermark=newch, total=changes['total']))
            row = main[(did, oldr['method'])]
            condition = json.loads(row['condition_key'])
            condition['embedding_task_model'] = condition['task_model']
            condition['task_model'] = selected['model_sha256']
            group = did+'-newtask-'+hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()[:12]
            r = dict(dataset=did, method=oldr['method'], repeat=oldr['repeat'], selected_model=selected['candidate'],
                     model_sha256=selected['model_sha256'], source_record=oldr['record'], source_record_sha256=sha(cp),
                     candidate_sha256=sha(cp.parent/'candidate.npz'), control_record=oldr['control_record'],
                     prediction_file=rel(outdir/'prediction.npz'), prediction_sha256=sha(outdir/'prediction.npz'),
                     selection_sha256=sha(OUT/'selection.json'), scopes=scopes, scored_samples=len(rows), support_samples=len(idx),
                     historical_conditions={k: oldr[k] for k in ['detection', 'detection_pass', 'information_bits', 'original_required', 'side_bytes',
                        'full_message_recovered', 'declared_field_check', 'declared_embedding_budget_check', 'watermark_nrmse']},
                     condition_key=condition, comparison_group_id=group,
                     watermark_inference_seconds=wmseconds, represented_inference_seconds=repseconds,
                     represented_prediction_cache_hit=control_reused, completed=now(),
                     limitations='Existing validation split; original embedding and task-informed optimization retained; one selected new model, one training seed; no probability-preservation conclusion.')
            write(outdir/'record.json', r)
            details.append(r)
            print(json.dumps(dict(stage='evaluated', dataset=did, method=r['method'], repeat=r['repeat'],
                                 label_changes=scopes['full']['changes']['watermark']['label_changes'])), flush=True)
    write(OUT/'details.json', details)
    csvwrite(REPORT/'task_baseline_comparison.csv', baseline_rows)
    csvwrite(REPORT/'class_recall_comparison.csv', class_rows)
    csvwrite(REPORT/'repeat_scope_comparison.csv', long)
    grouped = defaultdict(list)
    for r in details:
        grouped[(r['dataset'], r['method'])].append(r)
    methodrows = []
    for (did, method), rs in sorted(grouped.items()):
        rs.sort(key=lambda r: r['repeat'])
        first = rs[0]
        row = main[(did, method)]
        mr = dict(dataset=did, dataset_name=u.NAMES[did], method=method, repeats=len(rs),
                  selected_model=first['selected_model'], comparison_group_id=first['comparison_group_id'],
                  historical_comparison_group_id=row['comparison_group_id'], condition_key=first['condition_key'],
                  detection_pass=sum(r['historical_conditions']['detection_pass'] for r in rs),
                  information_bits=[r['historical_conditions']['information_bits'] for r in rs],
                  side_bytes=[r['historical_conditions']['side_bytes'] for r in rs], original_required=first['historical_conditions']['original_required'],
                  support_samples=[r['support_samples'] for r in rs], full_scored_samples=first['scored_samples'],
                  field_check_pass=sum(r['historical_conditions']['declared_field_check']=='pass' for r in rs),
                  budget_check_pass=sum(r['historical_conditions']['declared_embedding_budget_check']=='pass' for r in rs),
                  records=[rel(OUT/'execution'/did/method/f"r{r['repeat']}"/'record.json') for r in rs])
        for scope in ('full', 'affected'):
            scs = [r['scopes'][scope] for r in rs]
            for field in ('raw', 'represented', 'watermarked'):
                mr[f'{scope}_{field}_macro_f1'] = [s['metrics'][field]['macro_f1'] for s in scs]
            for field in ('old_label_changes', 'new_label_changes', 'old_macro_f1_degradation', 'new_macro_f1_degradation'):
                mr[f'{scope}_{field}'] = [s['old_new_comparison'][field] for s in scs]
            mr[f'{scope}_label_condition_switches'] = sum(s['old_new_comparison']['label_preservation_conclusion_changed'] for s in scs)
            mr[f'{scope}_performance_condition_switches'] = sum(s['old_new_comparison']['no_degradation_conclusion_changed'] for s in scs)
            mr[f'{scope}_new_labels_preserved'] = sum(s['changes']['watermark']['labels_identical'] for s in scs)
            mr[f'{scope}_new_no_degradation'] = sum(s['changes']['watermark']['no_primary_degradation'] for s in scs)
            mr[f'{scope}_joint_detection_and_labels_preserved'] = sum(r['historical_conditions']['detection_pass'] and r['scopes'][scope]['changes']['watermark']['labels_identical'] for r in rs)
            mr[f'{scope}_sensitivity_passes'] = {str(t): sum(s['changes']['watermark']['sensitivity'][str(t)] for s in scs) for t in read(CFG)['sensitivity_allowed_macro_f1_drop_pp']}
            mr[f'{scope}_raw_zero_recall_classes'] = scs[0]['metrics']['raw']['zero_recall_classes']
            mr[f'{scope}_missing_true_classes'] = scs[0]['metrics']['raw']['missing_classes']
        methodrows.append(mr)
    csvwrite(REPORT/'method_task_comparison.csv', methodrows)
    summary = dict(completed=now(), baseline_comparison=baseline_rows, datasets=2, method_dataset_pairs=len(methodrows),
                   artifact_evaluations=len(details), scope_views=len(long), candidate_fits=6,
                   new_embeddings=0, new_detection_runs=0, independent_validation_splits=0,
                   labels_condition_switched_pairs=sum(r['full_label_condition_switches']>0 for r in methodrows),
                   performance_condition_switched_pairs=sum(r['full_performance_condition_switches']>0 for r in methodrows),
                   new_labels_preserved_all3_pairs=sum(r['full_new_labels_preserved']==3 for r in methodrows),
                   joint_detection_labels_preserved_all3_pairs=sum(r['full_joint_detection_and_labels_preserved']==3 for r in methodrows),
                   selection_sha256=sha(OUT/'selection.json'))
    write(OUT/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'fit', 'evaluate'])
    globals()[parser.parse_args().stage]()
