"""Verify frozen selection, replay predictions and independently check task scores."""
from pathlib import Path
from collections import Counter
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'artifacts/task_model_validation_v1_deps')]
from scripts.rp1 import task_model_validation_v1 as run
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def check_metrics(y, p, classes, expected):
    assert len(y) == expected['n']
    np.testing.assert_allclose(accuracy_score(y, p), expected['accuracy'], rtol=0, atol=1e-14)
    np.testing.assert_allclose(f1_score(y, p, labels=classes, average='macro', zero_division=0), expected['macro_f1'], rtol=0, atol=1e-14)
    cm = confusion_matrix(y, p, labels=classes)
    np.testing.assert_array_equal(cm, expected['confusion_matrix'])
    for j, n in enumerate(cm.sum(1)):
        assert expected['recall'][j] == (float(cm[j,j]/n) if n else None)
    assert expected['zero_recall_classes'] == classes[(cm.sum(1)>0) & (cm.diagonal()==0)].tolist()
    assert expected['missing_classes'] == classes[cm.sum(1)==0].tolist()


def main():
    receipt = run.check_inputs()
    cfg = run.read(run.CFG)
    selection = run.read(run.OUT/'selection.json')
    assert selection['input_receipt_sha256'] == run.sha(run.OUT/'input_receipt.json')
    assert selection['protocol_sha256'] == run.sha(run.CFG)
    details = run.read(run.OUT/'details.json')
    original = {(r['dataset'],r['method'],r['repeat']):r for r in run.source_records()}
    assert len(details) == len(original) == 111
    counter = Counter()
    out_hashes = {}
    for did in cfg['datasets']:
        a = run.dataset(did)
        rows = np.flatnonzero((a['split']==3) & a.get('eligible',np.ones(len(a['split']),bool)))
        dev = np.flatnonzero(a['split']==1)
        tr = np.flatnonzero(a['split']==0)
        for k in range(4):
            assert run.digest(a['row_ids'][a['split']==k]) == receipt['splits'][did][str(k)]['row_ids_sha256']
        candidates = []
        for spec in cfg['candidates_in_tie_order']:
            folder = run.OUT/'models'/did/spec['id']
            r = run.read(folder/'record.json')
            assert r['completed'] <= selection['frozen']
            assert r['protocol_sha256'] == run.sha(run.CFG)
            if r['status'] != 'complete':
                continue
            assert r['train_rows'] == len(tr) and r['development_rows'] == len(dev)
            assert run.sha(ROOT/r['model']) == r['model_sha256']
            assert run.sha(folder/'development.npz') == r['development_predictions_sha256']
            model = joblib.load(ROOT/r['model'])
            saved = dict(np.load(folder/'development.npz',allow_pickle=False))
            np.testing.assert_array_equal(dev, saved['indices'])
            np.testing.assert_array_equal(a['target'][dev], saved['truth'])
            np.testing.assert_array_equal(model.predict(run.features(did,dev)), saved['prediction'])
            check_metrics(saved['truth'],saved['prediction'],a['classes'],r['development'])
            if hasattr(model,'named_steps'):
                np.testing.assert_allclose(model.named_steps['standardscaler'].mean_,run.features(did,tr).mean(0),rtol=1e-12,atol=1e-12)
            else:
                assert all(tree.tree_.n_node_samples[0] == len(tr) for tree in model.estimators_)
            candidates.append(r)
            counter['development_model_replays'] += 1
        winner = sorted(candidates,key=lambda r:(-r['development']['macro_f1'],r['tie_order']))[0]
        selected = selection['selected'][did]
        assert selected['candidate'] == winner['candidate']
        assert selected['model_sha256'] == winner['model_sha256']
        model = joblib.load(ROOT/selected['model'])
        baseline = dict(np.load(run.OUT/'baselines'/did/'prediction.npz',allow_pickle=False))
        baserec = run.read(run.OUT/'baselines'/did/'record.json')
        assert run.sha(run.OUT/'baselines'/did/'prediction.npz') == baserec['prediction_sha256']
        np.testing.assert_array_equal(baseline['indices'],rows)
        np.testing.assert_array_equal(baseline['truth'],a['target'][rows])
        np.testing.assert_array_equal(model.predict(run.features(did,rows)),baseline['prediction'])
        check_metrics(baseline['truth'],baseline['prediction'],a['classes'],baserec['new'])
        check_metrics(baseline['truth'],baseline['old_prediction'],a['classes'],baserec['old'])
        oldpred = run.u.labels(did,run.u.full_raw(did))
        np.testing.assert_array_equal(oldpred,baseline['old_prediction'])
        counter['validation_original_model_replays'] += 1
        checked_controls = {}
        didrecords = [r for r in details if r['dataset']==did]
        for i,r in enumerate(didrecords):
            counter['artifacts'] += 1
            source = original[(did,r['method'],r['repeat'])]
            assert r == run.read(run.OUT/'execution'/did/r['method']/f"r{r['repeat']}"/'record.json')
            assert r['completed'] >= selection['frozen']
            assert r['selection_sha256'] == run.sha(run.OUT/'selection.json')
            assert r['model_sha256'] == selected['model_sha256']
            assert run.sha(ROOT/r['prediction_file']) == r['prediction_sha256']
            sourcepath = ROOT/r['source_record']
            assert run.sha(sourcepath) == r['source_record_sha256']
            assert run.sha(sourcepath.parent/'candidate.npz') == r['candidate_sha256']
            for k,v in r['historical_conditions'].items():
                assert v == source[k], (did,r['method'],k)
            saved = dict(np.load(ROOT/r['prediction_file'],allow_pickle=False))
            candidate = dict(np.load(sourcepath.parent/'candidate.npz',allow_pickle=False))
            idx = saved['indices']
            np.testing.assert_array_equal(idx,candidate['indices'])
            assert np.all(a['split'][idx]==3)
            loc = np.searchsorted(rows,idx)
            np.testing.assert_array_equal(rows[loc],idx)
            np.testing.assert_array_equal(baseline['prediction'][loc],saved['raw'])
            replay = model.predict(run.features(did,idx,candidate['values']))
            np.testing.assert_array_equal(replay,saved['watermarked'])
            control = ROOT/r['control_record']
            arrp = control.parent/('controls.npz' if (control.parent/'controls.npz').exists() else 'arrays.npz')
            if str(arrp) not in checked_controls:
                ca = dict(np.load(arrp,allow_pickle=False))
                np.testing.assert_array_equal(ca['indices'],idx)
                checked_controls[str(arrp)] = (idx,model.predict(run.features(did,idx,ca['represented'])))
                counter['represented_model_replays'] += 1
            ci,cp = checked_controls[str(arrp)]
            np.testing.assert_array_equal(ci,idx)
            np.testing.assert_array_equal(cp,saved['represented'])
            full = {k:baseline['prediction'].copy() for k in ('raw','represented','watermarked')}
            for k in ('represented','watermarked'):
                full[k][loc]=saved[k]
            if i==0:
                # Direct full-input inference cross-checks the support-splicing implementation.
                fullx = run.features(did,rows)
                fullx[loc,:candidate['values'].shape[1]] = candidate['values']
                np.testing.assert_array_equal(model.predict(fullx),full['watermarked'])
                counter['full_input_splice_checks'] += 1
            for scope,where in [('full',np.arange(len(rows))),('affected',loc)]:
                y = baseline['truth'][where]
                sc = r['scopes'][scope]
                for k,p in full.items():
                    check_metrics(y,p[where],a['classes'],sc['metrics'][k])
                    counter['independent_metric_checks'] += 1
                for name,b,w in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                    before,after = full[b][where],full[w][where]
                    ch = sc['changes'][name]
                    n = int(np.count_nonzero(before!=after))
                    assert n == ch['label_changes'] and (n==0) == ch['labels_identical']
                    assert ch['label_change_fraction'] == n/len(y)
                    harm = int(np.sum((before==y)&(after!=y)))
                    repair = int(np.sum((before!=y)&(after==y)))
                    assert harm == ch['harmed_correct_predictions'] and repair == ch['repaired_wrong_predictions']
                    drop = f1_score(y,before,labels=a['classes'],average='macro',zero_division=0)-f1_score(y,after,labels=a['classes'],average='macro',zero_division=0)
                    np.testing.assert_allclose(drop,ch['macro_f1_degradation'],rtol=0,atol=1e-14)
                    assert ch['no_primary_degradation'] == (drop<=1e-12)
                    for t in cfg['sensitivity_allowed_macro_f1_drop_pp']:
                        assert ch['sensitivity'][str(t)] == (drop*100<=t+1e-10)
                    counter['paired_change_checks'] += 1
                oldsc = source['scopes'][scope]
                diff = sc['old_new_comparison']
                assert diff['old_label_changes'] == oldsc['paired_changes']['watermark']['label_changes']
                assert diff['old_macro_f1_degradation'] == oldsc['watermark_primary_degradation']
                assert diff['label_preservation_conclusion_changed'] == ((diff['old_label_changes']==0) != (diff['new_label_changes']==0))
                assert diff['no_degradation_conclusion_changed'] == ((diff['old_macro_f1_degradation']<=1e-12) != (diff['new_macro_f1_degradation']<=1e-12))
        print(json.dumps(dict(dataset=did,replayed=len(didrecords))),flush=True)
    # Table aggregates are independently reconstructed from detail records.
    methodrows = run.csvread(run.REPORT/'method_task_comparison.csv')
    assert len(methodrows)==37
    for row in methodrows:
        rs=sorted([r for r in details if (r['dataset'],r['method'])==(row['dataset'],row['method'])],key=lambda r:r['repeat'])
        assert [r['repeat'] for r in rs]==[0,1,2]
        assert int(row['detection_pass'])==sum(r['historical_conditions']['detection_pass'] for r in rs)
        for scope in ('full','affected'):
            assert json.loads(row[f'{scope}_new_label_changes'])==[r['scopes'][scope]['changes']['watermark']['label_changes'] for r in rs]
            for kind,key in [('label','label_preservation_conclusion_changed'),('performance','no_degradation_conclusion_changed')]:
                assert int(row[f'{scope}_{kind}_condition_switches'])==sum(r['scopes'][scope]['old_new_comparison'][key] for r in rs)
    run.check_inputs()
    for p in sorted(run.OUT.rglob('*')):
        if p.is_file() and p.name not in ('verification.json','delivery_check.json'):
            out_hashes[run.rel(p)] = run.sha(p)
    for p in sorted(run.REPORT.glob('*.csv')):
        out_hashes[run.rel(p)] = run.sha(p)
    out_hashes[run.rel(Path(__file__))] = run.sha(Path(__file__))
    verdict=dict(passed=True,checked=run.now(),sources_unchanged=len(receipt['sources']),counts=dict(counter),
                 output_sha256=out_hashes,selection_on_development_only=True,embedding_and_detection_reused=True,
                 new_validation_split=False,verification_scope='Predictions replayed and scores independently recomputed; no training-seed stability claim.')
    run.write(run.OUT/'verification.json',verdict)
    print(json.dumps({k:v for k,v in verdict.items() if k!='output_sha256'}),flush=True)


if __name__=='__main__':
    main()
