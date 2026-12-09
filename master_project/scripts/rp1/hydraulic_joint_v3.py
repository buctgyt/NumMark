"""Control-led low-strength supplement; immutable v2 inputs and receivers."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, sys, multiprocessing as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.rp1 import hydraulic_attacks_v2 as v2
from watermark.benchmark.numerical_timeseries_v1 import sequence_features, predict, class_metrics

h = v2.h
read, write, sha = h.read, h.write, h.sha
OUT = ROOT / 'results/rp1_hydraulic_joint_v3'
CFG = ROOT / 'configs/rp1/hydraulic_joint_v3/protocol.json'
METHODS = ('AK', 'QIM', 'Dataset-DWT', 'Energy-frequency-NN', 'Li2005-adapted')
CANDIDATES = (0, .01, .05, .1, .5, 1, 3, 5, 10)

def rel(p):
    return str(p.relative_to(ROOT))

def independent_features(x):
    # Separate expression of the frozen 66-feature definition, for auditing.
    mu = np.mean(x, axis=1)
    centered = x - mu[:, None, :]
    diff = x[:, 1:, :] - x[:, :-1, :]
    var = np.mean(centered * centered, axis=1)
    ac = np.mean(centered[:, 1:] * centered[:, :-1], axis=1) / np.maximum(var, 1e-16)
    parts = [mu, np.sqrt(var), np.min(x, axis=1), np.max(x, axis=1),
             np.median(x, axis=1), np.quantile(x, .25, axis=1), np.quantile(x, .75, axis=1),
             np.sqrt(np.mean(x*x, axis=1)), np.mean(np.abs(diff), axis=1), np.std(diff, axis=1), ac]
    spectrum = np.square(np.abs(np.fft.rfft(centered, axis=1))) / (x.shape[1] * x.shape[1])
    parts.extend(np.sum(spectrum[:, part, :], axis=1) for part in np.array_split(np.arange(1, spectrum.shape[1]), 4))
    parts.extend(np.mean(centered[:, :, i] * centered[:, :, j], axis=1)[:, None]
                 for i in range(4) for j in range(i+1, 4))
    return np.concatenate(parts, axis=1)

def histogram(x):
    a, n = np.unique(x, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(a, n)}

def audit():
    v2.lock()
    model_path = h.prior.v3.entry('D15') / 'model.npz'
    model = h.readnp(model_path)
    rows, endpoints, receipts = [], [], Counter()
    for name in ('AK', 'Li2005-adapted'):
        c = h.context(name)
        idx = c['idx']; target = c['a']['target'][idx]
        locations = np.searchsorted(c['fullidx'], idx)
        base = sequence_features(c['represented'])
        base_pred = predict(base, model)
        np.testing.assert_array_equal(base_pred, c['control_prediction'][locations])
        assert set(idx).isdisjoint(c['neg'])
        for attack in ('update', 'zero'):
            for level in CANDIDATES:
                for r in range(3):
                    _, _, _, pos, y, mv, cv, ov, mask, donors = v2.attacked(name, attack, level, r)
                    np.testing.assert_array_equal(target, y)
                    assert len(mask) == int(cv.size * level / 100)
                    f = sequence_features(cv)
                    independent = independent_features(cv)
                    np.testing.assert_allclose(f, independent, rtol=1e-12, atol=1e-12)
                    z = (f - model['mean']) / model['scale']
                    logits = np.column_stack((np.ones(len(f)), z)) @ model['weights']
                    pred = model['classes'][np.argmax(logits, axis=1)]
                    np.testing.assert_array_equal(pred, predict(f, model))
                    receipts['feature_and_prediction_recomputations'] += 1
                    # Diagnostic feature substitution only. Not a deployable model,
                    # not a corrected score: uses the clean record's spectral features.
                    restored = f.copy(); restored[:, 44:60] = base[:, 44:60]
                    restored_pred = predict(restored, model)
                    spectral = z[:, 44:60] @ model['weights'][45:61]
                    changed = np.any(cv != c['represented'], axis=(1, 2))
                    row = dict(support=len(idx),support_method=name,attack=attack,level=level,repeat=r,
                        selected_cells=len(mask),changed_cells=int(np.count_nonzero(cv != c['represented'])),
                        changed_cycles=int(changed.sum()),target_histogram=histogram(y),prediction_histogram=histogram(pred),
                        accuracy=float(np.mean(pred == y)),macro_f1=class_metrics(y,pred,model['classes'])['macro_f1'],
                        accuracy_loss=float(np.mean(base_pred == y)-np.mean(pred == y)),
                        prediction_changes=int(np.count_nonzero(pred != base_pred)),
                        max_abs_standardized_feature=float(abs(z).max()),
                        mean_spectral_logit_range=float(np.ptp(spectral,axis=1).mean()),
                        mean_remaining_logit_range=float(np.ptp(logits-spectral,axis=1).mean()),
                        diagnostic_clean_spectrum_accuracy=float(np.mean(restored_pred == y)),
                        finite_features=bool(np.isfinite(f).all()))
                    rows.append(row)
                    if level == 10:
                        p = v2.OUT/'execution'/name/attack/'10'/f'r{r}'/'record.json'
                        old=read(p); arr=h.readnp(p.parent/'arrays.npz'); pp=h.readnp(p.parent/'prediction.npz')
                        np.testing.assert_array_equal(arr['unmarked'],cv)
                        np.testing.assert_array_equal(pp['target'],y)
                        np.testing.assert_array_equal(pp['unmarked'],pred)
                        assert old['task_control']['accuracy']==row['accuracy']
                        full = c['a']['values'].copy(); full[idx]=cv
                        actual=h.prior.v3.evaluate('D15',full,'validation')['prediction'][locations]
                        np.testing.assert_array_equal(actual,pred)
                        receipts['historical_endpoint_and_full_model_replays']+=1
                        endpoints.append(dict(record=rel(p),sha256=sha(p)))
    # Shared method-independent grid selected solely using mean control losses.
    selected={.01}; selection=[]
    for n in (64,169):
        for attack in ('update','zero'):
            for loss in (.05,.20):
                eligible=[lev for lev in CANDIDATES if lev>0 and np.mean([x['accuracy_loss'] for x in rows
                    if x['support']==n and x['attack']==attack and x['level']==lev])>=loss]
                first=min(eligible) if eligible else None
                if first is not None and first<10:selected.add(first)
                selection.append(dict(support=n,attack=attack,diagnostic_loss=loss,first_grid_crossing=first))
    write(OUT/'control_audit.json',dict(rows=rows,checks=dict(receipts),historical_endpoints=endpoints,
        selected_levels=sorted(selected),selection=selection,model_path=rel(model_path),model_sha256=sha(model_path),
        interpretation='5/20 percentage-point losses choose diagnostic points only; not application acceptance thresholds. Same validation data, exploratory supplement.',
        code_sha256=sha(Path(__file__))))
    print('AUDIT',dict(receipts),'SELECTED',sorted(selected),flush=True)

def prepare():
    if CFG.exists():return lock()
    a=read(OUT/'control_audit.json')
    files={rel(Path(__file__)):sha(Path(__file__)),rel(v2.CFG):sha(v2.CFG),
        rel(Path(v2.__file__)):sha(Path(v2.__file__)),rel(OUT/'control_audit.json'):sha(OUT/'control_audit.json')}
    write(CFG,dict(dataset='D15',methods=METHODS,attacks=['update','zero'],levels=a['selected_levels'],repeats=3,
        selection='Unmarked-control mean loss crossings at 5/20 percentage points, union across two supports and two attacks, plus0.01%; selection is diagnostic, not an application tolerance.',
        candidate_grid=CANDIDATES,source_files=files,parent_protocol=rel(v2.CFG),
        inherited='v2 same-cell masks, same-field training draws, frozen thresholds,59 wrongcredential families, fixed original model, old candidates; no changed algorithm or retraining.',
        groups='169 cycles AK/QIM/DWT/Energy and64 cycles Li; not a matched-support ranking.64cycle subset lacks class100.',
        scope='Exploratory within-data supplement,3 paired repeats; no independent-dataset or population robustness claim.',
        new_embeddings=0,zero_robustness=False))
    print('FROZEN',flush=True)

def lock():
    cfg=read(CFG);v2.lock()
    for p,d in cfg['source_files'].items():assert sha(ROOT/p)==d,p
    return cfg

def job(name,attack):
    cfg=read(CFG)
    v2.OUT=OUT;v2.CFG=CFG
    for level in cfg['levels']:
        for r in range(3):v2.one(name,attack,level,r)
    return name,attack

def run():
    cfg=lock()
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(job,n,a) for n in cfg['methods'] for a in cfg['attacks']]
        for f in as_completed(fs):print('DONE',f.result(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','prepare','run']);args=p.parse_args()
    globals()[args.action]()
