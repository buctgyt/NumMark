"""Complete the existing three-method panel without rerunning its first8 datasets."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v2 as base, image_payload_v1 as old
from scripts.rp1 import domain_expansion_v5 as domain
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.runner import detect_case as original_detect

OUT = ROOT/'results/rp1_image_payload_v3'
CFG = ROOT/'configs/rp1/image_payload_v3'
REPORT = ROOT/'reports/rp1_image_payload_v3'
NAMES = (*base.methods.NAMES, old.methods.GORT)
QUALITY = {r['dataset']:r for r in csv.DictReader((ROOT/'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv').open(encoding='utf-8-sig'))}
ALL_DATASETS = tuple(sorted(QUALITY))
PREVIOUS = base.DATASETS
DATASETS = tuple(d for d in ALL_DATASETS if d not in PREVIOUS)
ORIGINAL_CFG = base.CFG
read, write, sha, context, seed = base.read, base.write, base.sha, base.context, base.seed
evaluate_base = base.evaluate


def instance(name, c, ids=None):
    ids = c['ids'] if ids is None else ids
    if name == old.methods.GORT:
        rep = c['rep']
        return CachedGort(ids, fixed_column=c['fixed_column'], budget=c['budget'],
            lower=getattr(rep, 'tick_lower', np.ceil(c['lo']/rep.quantum)),
            upper=getattr(rep, 'tick_upper', np.floor(c['hi']/rep.quantum)))
    return base.methods.ImageMessage(name, ids, fixed_column=c['fixed_column'])


def detect_case(method, original, candidate, side, key, payload):
    d = original_detect(method, original, candidate, side, key, payload)
    d.setdefault('paper_bits', d['bits'])
    d.setdefault('missing_bits', sum(v == 0 for v in d['votes_per_bit']))
    d.setdefault('tied_observed_bits', d['tie_or_missing_bits']-d['missing_bits'])
    expected = np.unpackbits(np.frombuffer(payload, np.uint8)); native = np.asarray(d['paper_bits'])
    d['paper_score'] = float(np.mean(native == expected))
    d['paper_payload_match'] = bool(np.array_equal(native, expected))
    return d


@lru_cache(None)
def supplemental_control(did):
    from scripts.rp1 import task_model_validation_v1 as task
    sel = read(task.OUT/'selection.json')['selected'][did]
    path = ROOT/sel['model']; assert sha(path) == sel['model_sha256']
    model = task.joblib.load(path); a = task.dataset(did)
    source = task.OUT/'baselines'/did
    assert sha(source/'prediction.npz') == read(source/'record.json')['prediction_sha256']
    arrays = dict(np.load(source/'prediction.npz', allow_pickle=False))
    c = context(did, 'validation'); loc = np.searchsorted(arrays['indices'], c['idx'])
    np.testing.assert_array_equal(arrays['indices'][loc], c['idx'])
    represented = arrays['prediction'].copy()
    represented[loc] = model.predict(task.features(did, c['idx'], c['represented']))
    return task, sel, model, a, arrays, loc, represented


def evaluate(did, phase, candidate):
    r, prediction = evaluate_base(did, phase, candidate)
    baseline = base.control(did, phase)[1]['represented_prediction']
    if did in domain.CLASSES:
        before = baseline.argmax(1) if baseline.ndim == 2 else baseline >= .5 if did == 'D01' else baseline
        after = prediction.argmax(1) if prediction.ndim == 2 else prediction >= .5 if did == 'D01' else prediction
        r['class_flips'] = int(np.count_nonzero(before != after))
        r['task_output_kind'] = 'class_probability' if prediction.ndim == 2 or did == 'D01' else 'class_label_ordinal_RMSE_not_interpreted'
    if did in ('D12', 'D22') and phase == 'validation':
        task, sel, model, a, arrays, loc, represented = supplemental_control(did)
        updated = arrays['prediction'].copy()
        updated[loc] = model.predict(task.features(did, context(did, phase)['idx'], candidate))
        scopes = {}
        for label, where in [('full', np.arange(len(updated))), ('affected', loc)]:
            yy = arrays['truth'][where]
            bm = task.metrics(yy, represented[where], a['classes'])
            wm = task.metrics(yy, updated[where], a['classes'])
            scopes[label] = dict(represented=bm, watermarked=wm,
                comparison=task.compare(yy, represented[where], updated[where], bm, wm))
        r['supplemental_task'] = dict(model=sel['candidate'], model_sha256=sel['model_sha256'],
            source_selection='results/rp1_task_model_validation_v1/selection.json', scopes=scopes,
            represented_support_labels=represented[loc].tolist(), watermarked_support_labels=updated[loc].tolist(),
            limitation='frozen supplementary model reused; no new model selection or training')
    return r, prediction


def location(did, name, phase, repeat):
    if did in PREVIOUS:
        root = old.OUT if name == old.methods.GORT else ROOT/'results/rp1_image_payload_v2'
    else: root = OUT
    return root/'execution'/did/name/phase/f'r{repeat}'


def lock():
    p = read(CFG/'protocol.json')
    for f, digest in p['frozen_files'].items(): assert sha(ROOT/f) == digest, f
    return p


def install():
    base.OUT, base.CFG, base.REPORT = OUT, CFG, REPORT
    base.instance, base.detect_case, base.evaluate = instance, detect_case, evaluate


def prepare():
    if (CFG/'protocol.json').exists(): return lock()
    oldp = read(ORIGINAL_CFG/'protocol.json')
    for p, digest in oldp['frozen_files'].items(): assert sha(ROOT/p) == digest, p
    files = set(ROOT/p for p in oldp['frozen_files'])
    files.update([Path(__file__), ROOT/'src/watermark/benchmark/image_payload_v3.py',
        ROOT/'tests/test_image_payload_v3.py', ORIGINAL_CFG/'protocol.json',
        ROOT/'scripts/rp1/task_model_validation_v1.py', ROOT/'configs/rp1/task_model_validation_v1/protocol.json',
        ROOT/'results/rp1_task_model_validation_v1/selection.json'])
    selection = read(ROOT/'results/rp1_task_model_validation_v1/selection.json')
    for did in ('D12', 'D22'):
        files.add(ROOT/selection['selected'][did]['model'])
        files.update((ROOT/'results/rp1_task_model_validation_v1/baselines'/did).glob('*'))
    mapping = {}
    for did in DATASETS:
        files.update(p for p in base.prior.directory(did).iterdir() if p.suffix in ('.json', '.npz', '.pkl', '.joblib'))
        mapping[did] = {}
        for phase in base.PHASES:
            c = context(did, phase); base.control(did, phase)
            mapping[did][phase] = dict(indices=c['idx'].tolist(), negative_indices=c['neg'].tolist(),
                input_shape=list(c['raw'].shape), numerical_shape=list(c['x'].shape),
                row_ids_sha256=hashlib.sha256('\n'.join(c['ids']).encode()).hexdigest(),
                representation=c['rep'].to_dict(), field_budget_ticks=c['budget'].tolist(), fixed_column=c['fixed_column'])
            files.update(base.control_directory(did, phase)/n for n in ('arrays.npz', 'record.json'))
    write(CFG/'mapping.json', mapping); files.add(CFG/'mapping.json')
    write(CFG/'protocol.json', dict(version='image-payload-v3-coverage', date='2026-10-25',
        datasets=DATASETS, methods=NAMES, previous_datasets_reused=PREVIOUS,
        repeats=base.REPEATS, null_families=base.NULLS, information_bits=64,
        source_protocol='configs/rp1/image_payload_v2/protocol.json',
        algorithm='Zhang/ATBaM v2 parameters unchanged; Gort v1 mechanism with exactly equivalent repeated-hash cache',
        keys='same image-payload-v1 seed scheme, new dataset IDs; phase-separated credentials',
        budget='same min(10 ticks, floor(.01 training SD/quantum)); all original constraints retained',
        task='existing base models; frozen selected supplementary models also scored for D12 Shuttle/D22 Gas',
        claims='failed capacity or detection counts as evaluated; no validation tuning or new training',
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}))
    print('FROZEN_COVERAGE', len(files), 'datasets', len(DATASETS), flush=True)


def run_pair(did, name, development=False):
    install()
    for phase in (('development',) if development else ('calibration', 'validation')):
        for repeat in range(base.REPEATS[phase]): base.run_one(did, name, phase, repeat)
    return did, name


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'development', 'run'])
    parser.add_argument('--workers', type=int, default=4); args = parser.parse_args()
    if args.action == 'prepare': prepare()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_pair, d, n, args.action == 'development') for d in DATASETS for n in NAMES]
            for f in as_completed(futures): print('DONE', f.result(), flush=True)
