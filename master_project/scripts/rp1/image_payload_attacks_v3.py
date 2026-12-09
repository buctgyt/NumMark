"""Reuse D15 publications; conventional attacks with paired processed controls."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v3 as panel, hydraulic_attacks_v2 as previous
from watermark.benchmark.numerical_timeseries_v1 import class_metrics
OUT = ROOT/'results/rp1_image_payload_v3/robustness'
CFG = ROOT/'configs/rp1/image_payload_v3/robustness_protocol.json'
read, write, sha = panel.read, panel.write, panel.sha
ATTACKS, LEVELS = previous.ATTACKS, previous.LEVELS


@lru_cache(None)
def context():
    return panel.context('D15', 'validation')


def plan(attack, level, repeat):
    c = context(); a = c['a']; n = len(c['idx']); size = c['raw'].size
    pos = np.arange(n); mask = np.array([], int); donors = np.array([], int); values = np.array([], float)
    target = a['target'][c['idx']].copy()
    if attack == 'delete': pos = previous.h.positions(c, 'keep'+str(100-level)); target = target[pos]
    elif attack == 'replace':
        mask = np.sort(previous.rng(n, repeat, 'records').permutation(n)[:int(n*level/100)])
        pool = np.flatnonzero((a['split'] == 1) & a['eligible'])
        donors = previous.rng(n, repeat, 'donors').permutation(pool)[:len(mask)]
        assert len(donors) == len(mask) and not set(donors)&set(c['idx']) and not set(donors)&set(c['neg'])
        values = c['rep'].decode(c['rep'].encode(a['values'][donors])).astype(c['raw'].dtype)
        target[mask] = a['target'][donors]
    else:
        mask = previous.rng(n, repeat, 'cells').permutation(size)[:int(size*level/100)]
        if attack == 'zero': values = np.zeros(len(mask), dtype=c['raw'].dtype)
        else:
            pool = np.flatnonzero((a['split'] == 0) & a['eligible'])
            train = c['rep'].decode(c['rep'].encode(a['values'][pool])).reshape(-1, 4)
            draw = previous.rng(n, repeat, 'cell-values').integers(len(train), size=size)
            values = train[draw[mask], mask % 4]
    return dict(positions=pos, mask=mask, donors=donors, replacement_values=values, target=target)


def transform(values, attack, p):
    if attack == 'delete': return values[p['positions']].copy()
    result = values.copy()
    if attack == 'replace': result[p['mask']] = p['replacement_values']
    else: result.reshape(-1)[p['mask']] = p['replacement_values']
    return result


def prediction(values, positions):
    c = context(); all_values = c['a']['values'].copy()
    # Each Hydraulic cycle is evaluated independently by the fixed classifier.
    all_values[c['idx'][positions]] = values
    result = panel.domain.evaluate('D15', all_values, 'validation')['prediction']
    scored = np.flatnonzero((c['a']['split'] == 3) & c['a']['eligible'])
    return result[np.searchsorted(scored, c['idx'][positions])]


def stats(values):
    c = context(); x = values.reshape(-1, 4)
    return dict(mean=x.mean(0).tolist(), variance=x.var(0).tolist(),
        below_lower=int((x < c['lo']).sum()), above_upper=int((x > c['hi']).sum()),
        nonfinite=int((~np.isfinite(x)).sum()))


def control_path(attack, level, repeat): return OUT/'controls'/attack/str(level)/f'r{repeat}'


def prepare():
    if CFG.exists(): return lock()
    c = context(); files = dict(read(panel.ORIGINAL_CFG/'protocol.json')['frozen_files'])
    for path in [Path(__file__), Path(panel.__file__), ROOT/'src/watermark/benchmark/image_payload_v3.py',
                 Path(previous.__file__), Path(previous.h.__file__), previous.CFG]:
        files[str(path.relative_to(ROOT))] = sha(path)
    for name in panel.NAMES:
        for repeat in range(3):
            source = panel.location('D15', name, 'validation', repeat)/'record.json'; r = read(source)
            for path in source.parent.iterdir():
                if path.is_file(): files[str(path.relative_to(ROOT))] = sha(path)
            candidate = np.load(source.parent/'candidate.npz', allow_pickle=False)
            np.testing.assert_array_equal(candidate['indices'], c['idx'])
            decoded = panel.detect_case(panel.instance(name, c), c['x'], c['rep'].encode(candidate['values']).reshape(c['x'].shape),
                {}, bytes.fromhex(r['key_hex']), bytes.fromhex(r['payload_hex']))
            assert decoded['bits'] == r['positive']['bits']
    write(CFG, dict(version='image-payload-v3-hydraulic', dataset='D15', methods=panel.NAMES,
        attacks=ATTACKS, levels=LEVELS, repeats=3, new_embeddings=0, new_training=0,
        attack_definitions='Exact hydraulic_attacks_v2 masks, donors and complete-cycle deletion order; no constraint repair',
        identity='retained public IDs for deletion; destination IDs retained for replacement; donor targets used only in evaluation',
        controls='same transforms applied to marked, unmarked and different-content inputs; processed controls stored once per attack/level/repeat',
        thresholds='reuse each original method/dataset calibration threshold; ATBaM native threshold separately frozen',
        negative='same59 wrong-key/wrong-message families as original image-payload validation, paired across levels; max of three scores',
        comparison='attack mechanics match old23-method experiment; credential protocol differs and is not pooled into a single ranking',
        scoring='source0 reference reused; conditional detection and complete recovery separate; native ATBaM view retained',
        files=files))
    print('FROZEN_ATTACKS', len(files), flush=True)


def lock():
    p = read(CFG)
    for path, digest in p['files'].items(): assert sha(ROOT/path) == digest, path
    return p


def prepare_controls():
    lock(); c = context()
    other = c['rep'].decode(c['rep'].encode(c['a']['values'][c['neg']])).astype(c['raw'].dtype)
    for attack in ATTACKS:
        for level in LEVELS:
            for repeat in range(3):
                path = control_path(attack, level, repeat)
                if (path/'record.json').exists():
                    r = read(path/'record.json'); assert r['protocol_sha256'] == sha(CFG)
                    assert sha(path/'arrays.npz') == r['arrays_sha256']; continue
                p = plan(attack, level, repeat); clean = transform(c['represented'], attack, p)
                diff = transform(other, attack, p); pred = prediction(clean, p['positions'])
                path.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path/'arrays.npz', unmarked=clean, other=diff, prediction=pred, **p)
                write(path/'record.json', dict(protocol_sha256=sha(CFG), arrays_sha256=sha(path/'arrays.npz'),
                    stats=stats(clean), input_scope='retained64-cycle validation support',
                    selected_units=len(c['idx'])-len(p['positions']) if attack == 'delete' else len(p['mask']),
                    rate_denominator=len(c['idx']) if attack in ('delete', 'replace') else c['raw'].size))
    print('PROCESSED_CONTROLS_READY', flush=True)


def one(name, attack, level, repeat):
    path = OUT/'execution'/name/attack/str(level)/f'r{repeat}'
    if (path/'record.json').exists():
        r = read(path/'record.json'); assert r['protocol_sha256'] == sha(CFG)
        for f, h in r['artifacts'].items(): assert sha(path/f) == h
        return r
    t = time.monotonic(); c = context(); cp = control_path(attack, level, repeat)
    cr = read(cp/'record.json'); assert sha(cp/'arrays.npz') == cr['arrays_sha256']
    arrays = dict(np.load(cp/'arrays.npz', allow_pickle=False))
    source = panel.location('D15', name, 'validation', repeat)/'record.json'; original = read(source)
    marked = np.load(source.parent/'candidate.npz', allow_pickle=False)['values']
    marked = transform(marked, attack, arrays); pos = arrays['positions']; clean = arrays['unmarked']
    path.mkdir(parents=True, exist_ok=True); np.savez_compressed(path/'candidate.npz', values=marked, indices=c['idx'][pos])
    marked = np.load(path/'candidate.npz', allow_pickle=False)['values']
    ids = c['ids'].reshape(len(c['idx']), -1)[pos].ravel()
    method = panel.instance(name, c, ids=ids)
    matrices = [c['rep'].encode(v).reshape(-1, 4) for v in (marked, clean, arrays['other'])]
    key, payload = bytes.fromhex(original['key_hex']), bytes.fromhex(original['payload_hex'])
    positive, unmarked, other = [panel.detect_case(method, matrices[1], v, {}, key, payload) for v in matrices]
    trials = []
    for k in range(59):
        bad = panel.seed('D15', 'validation', repeat, 'wrong-key', k)
        bad_decoded = [panel.detect_case(method, matrices[1], v, {}, bad, payload) for v in (matrices[1], matrices[0])]
        wrong = np.unpackbits(np.frombuffer(panel.seed('D15', 'validation', repeat, 'wrong-message', k)[:8], np.uint8))
        scores = [d['score'] for d in bad_decoded]+[float(np.mean(np.asarray(positive['bits']) == wrong))]
        native = [d['paper_score'] for d in bad_decoded]+[float(np.mean(np.asarray(positive['paper_bits']) == wrong))]
        trials.append(dict(family=k, score=max(scores), paper_score=max(native),
            wrong_key_clean=scores[0], wrong_key_marked=scores[1], wrong_message=scores[2]))
    threshold = original['validation']['threshold']; nt = original.get('paper_validation', original['validation'])['threshold']
    decision = panel.base.existing.decisions(positive, unmarked, other, trials, threshold)
    native_decision = panel.base.existing.decisions(
        dict(positive, score=positive['paper_score'], payload_match=positive['paper_payload_match']),
        dict(unmarked, score=unmarked['paper_score'], payload_match=unmarked['paper_payload_match']),
        dict(other, score=other['paper_score'], payload_match=other['paper_payload_match']),
        [dict(n, score=n['paper_score']) for n in trials], nt)
    pred = prediction(marked, pos); np.savez_compressed(path/'prediction.npz', prediction=pred)
    classes = np.load(panel.base.prior.directory('D15')/'model.npz', allow_pickle=False)['classes']
    baseline = c['represented'][pos]; sd = np.where(c['rep'].std > 0, c['rep'].std, 1)
    r = dict(dataset='D15', method=name, attack=attack, level=level, repeat=repeat, status='evaluated_including_failures',
        source_record=str(source.relative_to(ROOT)), source_sha256=sha(source), protocol_sha256=sha(CFG),
        control_record=str((cp/'record.json').relative_to(ROOT)), control_sha256=sha(cp/'record.json'),
        source_validation=original['validation'], information_bits=64, new_embedding=False,
        positive=positive, unmarked=unmarked, other_data=other, null_trials=trials,
        validation=decision, paper_validation=native_decision,
        task_marked=class_metrics(arrays['target'], pred, classes),
        task_control=class_metrics(arrays['target'], arrays['prediction'], classes),
        class_flips=int(np.count_nonzero(pred != arrays['prediction'])), stats_marked=stats(marked),
        selected_units=cr['selected_units'], rate_denominator=cr['rate_denominator'], retained_cycles=len(pos),
        watermark_nrmse=float(np.sqrt(np.mean(((marked-clean)/sd)**2))),
        processing_nrmse=float(np.sqrt(np.mean(((clean-baseline)/sd)**2))),
        actually_changed_control_cells=int(np.count_nonzero(clean != baseline)),
        seconds=time.monotonic()-t,
        artifacts={f.name:sha(f) for f in path.glob('*.npz')})
    write(path/'record.json', r)
    print(name, attack, level, repeat, 'detect', decision['detection_checks_pass'], 'full', positive['payload_match'], flush=True)
    return r


def job(name, attack):
    for level in LEVELS:
        for repeat in range(3): one(name, attack, level, repeat)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'controls', 'run']); p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if args.action == 'prepare': prepare()
    elif args.action == 'controls': prepare_controls()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(job, n, a) for n in panel.NAMES for a in ATTACKS]): f.result()
