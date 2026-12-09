"""Original-paper audit update; frozen controls and prior results are read-only."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import coverage_scale_v1 as existing, covertype_expansion_v1 as prior
from scripts.rp1 import literature_comparison_v9 as v9
from watermark.benchmark import image_payload_v2 as methods
from watermark.benchmark.runner import detect_case as base_detect_case

OUT = ROOT/'results/rp1_image_payload_v2'
CFG = ROOT/'configs/rp1/image_payload_v2'
REPORT = ROOT/'reports/rp1_image_payload_v2'
DATASETS = ('D04', 'D07', 'D08', 'D15', 'D17', 'D18', 'D19', 'D24')
PHASES, REPEATS, NULLS = prior.PHASES, prior.REPEATS, prior.NULLS
read, write, sha = existing.read, existing.write, existing.sha


def seed(*parts):
    return hashlib.sha256(json.dumps(('image-payload-v1', *parts), separators=(',', ':')).encode()).digest()


@lru_cache(None)
def context(did, phase):
    if did == 'D24':
        c = dict(prior.context(did, phase)); c['ticks'] = c['x']
    else:
        c = existing.context(did, phase)
    c = dict(c)
    c['budget'] = np.minimum(10, np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
    c['fixed_column'] = int(np.flatnonzero(c['budget'] >= 1)[0]) if np.any(c['budget'] >= 1) else 0
    return c


def control_directory(did, phase):
    return (prior.OUT if did in ('D08', 'D17', 'D24') else v9.OUT)/'controls'/did/phase


@lru_cache(None)
def control(did, phase):
    folder = control_directory(did, phase)
    record = read(folder/'record.json')
    assert sha(folder/'arrays.npz') == record['arrays_sha256']
    arrays = dict(np.load(folder/'arrays.npz', allow_pickle=False))
    c = context(did, phase)
    np.testing.assert_array_equal(arrays['indices'], c['idx'])
    np.testing.assert_array_equal(arrays['represented'], c['represented'])
    return record, arrays


def instance(name, c):
    return methods.ImageMessage(name, c['ids'], fixed_column=c['fixed_column'])


def detect_case(method, original, candidate, side, key, payload):
    r = base_detect_case(method, original, candidate, side, key, payload)
    expected = np.unpackbits(np.frombuffer(payload, np.uint8))
    native = np.asarray(r['paper_bits'])
    r['paper_score'] = float(np.mean(native == expected))
    r['paper_payload_match'] = bool(np.array_equal(native, expected))
    return r


def location(did, name, phase, repeat):
    return OUT/'execution'/did/name/phase/f'r{repeat}'


def check_frozen():
    p = read(CFG/'protocol.json')
    for path, digest in p['frozen_files'].items():
        if sha(ROOT/path) != digest:
            raise ValueError('Frozen source changed: '+path)
    return p


def prepare():
    if (CFG/'protocol.json').exists():
        check_frozen(); return
    old = read(ROOT/'configs/rp1/image_payload_v1/protocol.json')
    for path, digest in old['frozen_files'].items():
        assert sha(ROOT/path) == digest, path
    files = [ROOT/p for p in old['frozen_files']]
    files += [Path(__file__), Path(methods.__file__), ROOT/'tests/test_image_payload_v2.py',
        ROOT/'configs/rp1/image_payload_v1/protocol.json',
        ROOT/'reports/rp1_image_payload_v2/mechanism_crosswalk.md',
        ROOT/'ATBam An Arnold Transform Based Method on Watermarking Relational Data.pdf',
        ROOT/'Relational databases watermarking for textual and numerical data.pdf']
    for did in DATASETS:
        for phase in PHASES: control(did, phase)
    mapping = read(ROOT/'configs/rp1/image_payload_v1/mapping.json')
    write(CFG/'mapping.json', mapping); files.append(CFG/'mapping.json')
    write(CFG/'protocol.json', dict(version='image-payload-numeric-v2', date='2026-10-25',
        datasets=DATASETS, methods=methods.NAMES, repeats=REPEATS, null_families=NULLS,
        information_bits=64, message_shape=[8, 8],
        parameter_selection='fixed from original mechanism and prior common encoding; no validation-based tuning',
        prior_validation_seen=True,
        inference_scope='paired reevaluation on existing inputs; not independent data confirmation',
        randomization='same v1 keys and payloads for paired old/new comparison; phase-separated keys',
        fixed_attribute='first training-schema field permitting one budget tick; no score-based selection',
        parameters={'Zhang2011':dict(N=2, epsilon=1, minimum_decimal_tick_digits=4),
                    'ATBaM':dict(gamma=1, epsilon=3, arnold_rounds=5, image_order=8)},
        engineering_budget='min(10 ticks, floor(.01 training SD / quantum)); not actual-use tolerance',
        scoring='shared evidence score erases tied/missing positions; ATBaM native >= rule separately scored and calibrated',
        threshold='nextafter(max of calibration clean, other-content and wrong-key/message-family scores), separately per scoring view',
        negative_family='max wrong-key clean, wrong-key marked, wrong-message marked; 39cal/59validation per repeat',
        uncertainty='conditional credential test on fixed input; 3 embeddings share data; no population FPR guarantee',
        purpose='correct two original-algorithm adaptations; reuse Gort/Li; no new robustness or model training',
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}))
    print('FROZEN', len(set(files)), flush=True)


def evaluate(did, phase, candidate):
    c = context(did, phase); cr, arrays = control(did, phase)
    if did in ('D08', 'D17', 'D24'):
        r = prior.evaluate(did, phase, candidate)
        prediction = np.asarray(r.pop('prediction')); affected = np.ones(len(prediction), bool)
        raw_metrics, represented_metrics = cr['original_task']['metrics'], cr['represented_task']['metrics']
        scope = 'affected support predictions; full phase task metrics'
    else:
        r = existing.evaluate(did, phase, candidate)
        prediction = np.asarray(r.pop('prediction')); affected = r.pop('affected')
        raw_metrics, represented_metrics = cr['original_metrics'], cr['represented_metrics']
        scope = 'full scored phase; input support recorded separately'
    baseline = arrays['represented_prediction']; delta = prediction-baseline
    assert prediction.shape == baseline.shape
    r.update(original_metrics=raw_metrics, represented_metrics=represented_metrics,
             metric_deltas={k:float(v-represented_metrics[k]) for k,v in r['metrics'].items()
                            if isinstance(v, (int, float)) and isinstance(represented_metrics.get(k), (int, float))},
             prediction_scope=scope, affected_scored_samples=int(affected.sum()),
             finite_outputs=bool(np.isfinite(prediction).all()))
    if did == 'D04':
        # No aggregation of mixed scientific units; index2 is DHW in degree-C weeks.
        r['scientific_watermark_increment'] = dict(
            mhw_membership_changed=int(np.count_nonzero(delta[...,0])),
            mhw_category_changed=int(np.count_nonzero(delta[...,1])),
            dhw_rmse_C_weeks=float(np.sqrt(np.mean(delta[...,2]**2))),
            dhw_max_abs_C_weeks=float(abs(delta[...,2]).max()),
            heat_stress_level_changed=int(np.count_nonzero(delta[...,3])),
            trailing7_level_changed=int(np.count_nonzero(delta[...,4])))
    else:
        r.update(prediction_change_rmse=float(np.sqrt(np.mean(delta**2))),
                 prediction_change_max=float(abs(delta).max()),
                 affected_prediction_change_rmse=float(np.sqrt(np.mean(delta[affected]**2))) if affected.any() else None)
        if did in ('D15', 'D24'):
            before = baseline.argmax(1) if baseline.ndim == 2 else baseline
            after = prediction.argmax(1) if prediction.ndim == 2 else prediction
            r['class_flips'] = int(np.count_nonzero(before != after))
    r['output_exactly_preserved'] = bool(np.array_equal(prediction, baseline))
    return r, prediction


def run_one(did, name, phase, repeat):
    path = location(did, name, phase, repeat); dest = path/'record.json'
    if dest.exists():
        r = read(dest); assert r['protocol_sha256'] == sha(CFG/'protocol.json')
        for f,h in r['artifacts'].items(): assert sha(path/f) == h
        return r
    start=time.monotonic(); c=context(did, phase); rep=c['rep']; x=c['x']
    method=instance(name,c); key=seed(did,phase,repeat,'key'); payload=seed(did,phase,repeat,'payload')[:8]
    t=time.monotonic(); proposal,side,diag=method.embed(x,key,payload); embed_seconds=time.monotonic()-t
    projected=rep.project(proposal.reshape(c['ticks'].shape),c['ticks'],10)
    candidate=rep.decode(projected).astype(c['raw'].dtype)
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'candidate.npz',indices=c['idx'],values=candidate)
    write(path/'side.json',side)
    candidate=np.load(path/'candidate.npz',allow_pickle=False)['values'];side=read(path/'side.json')
    y=rep.encode(candidate).reshape(x.shape); other=rep.encode(c['a']['values'][c['neg']]).reshape(x.shape)
    t=time.monotonic()
    positive=detect_case(method,x,y,side,key,payload); clean=detect_case(method,x,x,side,key,payload)
    different=detect_case(method,x,other,side,key,payload); detection_seconds=time.monotonic()-t
    null=[];t=time.monotonic()
    for k in range(NULLS[phase]):
        bad=seed(did,phase,repeat,'wrong-key',k)
        decoded=[detect_case(method,x,xx,side,bad,payload) for xx in (x,y)]
        scores=[r['score'] for r in decoded]
        wrong=np.unpackbits(np.frombuffer(seed(did,phase,repeat,'wrong-message',k)[:8],np.uint8))
        wrongscore=float(np.mean(np.asarray(positive['bits'])==wrong))
        null.append(dict(family=k,unmarked_score=scores[0],marked_score=scores[1],wrong_message_score=wrongscore,
                         score=max(*scores,wrongscore),
                         paper_score=max(*(r['paper_score'] for r in decoded),float(np.mean(np.asarray(positive['paper_bits'])==wrong)))))
    null_seconds=time.monotonic()-t;t=time.monotonic()
    task,prediction=evaluate(did,phase,candidate)
    np.savez_compressed(path/'prediction.npz',prediction=prediction)
    r=dict(dataset=did,method=name,phase=phase,repeat=repeat,status='evaluated_including_failures',
        key_hex=key.hex(),payload_hex=payload.hex(),information_bits=64,
        capability=method.capability,parameters=method.p,positive=positive,unmarked=clean,other_data=different,
        null_trials=null,diagnostics=diag,task=task,task_seconds=time.monotonic()-t,
        embed_seconds=embed_seconds,detection_three_inputs_seconds=detection_seconds,null_seconds=null_seconds,
        side_bytes=(path/'side.json').stat().st_size,support_samples=len(c['idx']),numerical_rows=len(x),
        support_shape=list(c['raw'].shape),protocol_sha256=sha(CFG/'protocol.json'),
        **existing.checks(c,candidate,proposal))
    if phase=='validation':
        calibration=[read(location(did,name,'calibration',j)/'record.json') for j in range(3)]
        threshold=existing.threshold_from(calibration)
        r['validation']=existing.decisions(positive,clean,different,null,threshold)
        native_threshold=float(np.nextafter(max(v for rr in calibration for v in
            [rr['unmarked']['paper_score'],rr['other_data']['paper_score']]+
            [n['paper_score'] for n in rr['null_trials']]),np.inf))
        r['paper_validation']=existing.decisions(
            dict(positive,score=positive['paper_score']),dict(clean,score=clean['paper_score']),
            dict(different,score=different['paper_score']),
            [dict(n,score=n['paper_score']) for n in null],native_threshold)
    r['seconds']=time.monotonic()-start
    r['artifacts']={f.name:sha(f) for f in path.iterdir() if f.name!='record.json'}
    write(dest,r)
    print(did,name,phase,repeat,'score',positive['score'],'seconds',round(r['seconds'],1),flush=True)
    return r


def run_pair(pair, development=False):
    did,name=pair
    for phase in (('development',) if development else ('calibration','validation')):
        for repeat in range(REPEATS[phase]):
            run_one(did,name,phase,repeat)
    return pair


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','development','run'])
    p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare': prepare();return
    check_frozen()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_pair,(d,n),args.action=='development') for d in DATASETS for n in methods.NAMES]
        for f in as_completed(fs): f.result()


if __name__=='__main__': main()
