#!/usr/bin/env python3
"""Fresh fixed-host HGW/QIM validation; old sources and results remain read-only."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import hmac
import platform
import shutil
import traceback
from pathlib import Path
import numpy as np
import run_presence_validation_v4 as base
import run_targeted_validation_v2 as prev
import daily_remaining_v2 as remaining

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT/'configs/rp1/message_boundary_v6/protocol.json'
OUT = ROOT/'results/rp1_message_boundary_v6'
HOST = ROOT/'results/rp1_presence_validation_v4'
read, dump, sha, write_csv = base.read, base.dump, base.sha, base.write_csv


def utc():
    return datetime.now(timezone.utc).isoformat()


def derive(root, domain, i):
    return hmac.new(root, f'RP1-message-boundary-v6/{domain}/{i:03d}'.encode(), hashlib.sha256).digest()


def hostkey(root, domain, i, p):
    key = derive(root, domain, i)
    return remaining.yearkey(key, 2022) if p['method'] == 'HGW-OISST-adapted' else base.water.derived_key(key, 'RP1-daily-v1/year/2022')


def check_sources():
    for rel, expected in read(CFG)['source_sha256'].items():
        base.core.require_equal(sha(ROOT/rel), expected, rel)
    if (OUT/'protocol.json').exists():
        base.core.require_equal(sha(CFG), sha(OUT/'protocol.json'), 'frozen protocol')


def init_worker():
    global STATE
    base.init_worker(HOST)
    STATE = base.STATE.copy()
    STATE.update(out=OUT, cfg=read(CFG))


def embed(p, i):
    s = STATE; orig = s['packed'][s['ev']]; d = s['dates'][s['ev']]
    key = hostkey(s['root'], 'embed', i, p)
    payload = derive(s['root'], 'message', i)[:8]
    mat = np.ascontiguousarray(orig.T); side = {}; diagnostics = {}
    if p['method'] == 'HGW-OISST-adapted':
        y, side, diagnostics = remaining.hgw.embed(mat.ravel(), remaining.pk_for(s['coords'], d), payload*2, key, profile=p['profile'])
        y = y.reshape(mat.shape).T
    else:
        floating = base.water.ScalarMethod('QIM').prepare(orig.size, key).embed(mat.astype(float)*s['scale'], payload, key, p)
        y = np.rint(floating.T/s['scale']).astype(np.int64)
    if y.min() < -32768 or y.max() > 32766:
        raise ValueError('Native overflow; never clip/repair')
    return y.astype(np.int16), side, diagnostics, key, payload


def detection(p, i, saved, side, key, payload):
    s = STATE; d = s['dates'][s['ev']]; orig = s['packed'][s['ev']]
    decoder = prev.Detector(p, key, d, s['coords'], orig.shape)
    decoded = decoder.decode(saved, s['scale'], side)
    def score(result, expected=payload):
        return prev.score_decoded(p['method'], result, expected, p['detection_threshold'])
    rows = [dict(stage='correct_key', host='marked', **score(decoded)),
            dict(stage='correct_key', host='Original', **score(decoder.decode(orig, s['scale'], side)))]
    wrong_claim = bytes([payload[0] ^ 1])+payload[1:]
    rows.append(dict(stage='wrong_claim_single_bit', host='marked', **score(decoded, wrong_claim)))
    decoder = prev.Detector(p, hostkey(s['root'], 'paired_wrong', i, p), d, s['coords'], orig.shape)
    for label, a in [('Original', orig), ('marked', saved)]:
        rows.append(dict(stage='paired_wrong_key', host=label, **score(decoder.decode(a, s['scale'], side))))
    return [dict(point=p['id'], repeat=i, **r) for r in rows]


def join_requirements(metrics):
    rows = []
    for req in read(CFG)['requirements']:
        status, failure, missing = base.use.judge(metrics, req, metrics['observed_input_detection_gate'])
        scientific, sfail, smissing = base.use.judge(metrics, req, True)
        reasons = []
        if not metrics['input_constraints_met']: reasons.append('input_constraint_failed')
        if not metrics['detected']: reasons.append('message_verification_failed')
        if metrics['null_family_accepts']: reasons.append('observed_null_acceptance')
        if scientific == 'not_met': reasons.append('scientific_result_changed')
        rows.append(dict(point=metrics['point'], repeat=metrics['repeat'], purpose=req['id'], verdict=status,
                         science_only=scientific, failure=failure, missing=missing, reasons=';'.join(reasons),
                         information_bits=64, coded_bits=metrics['coded_bits'], detector_reads_Original=False,
                         side_bytes=metrics['side_bytes'], actual_use_status='not_evaluated_no_sourced_requirement'))
    return rows


def run_one(arg):
    p, i = arg; s = STATE
    folder = OUT/'repetitions'/p['id']/f'r{i:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    marked, side, diagnostics, key, payload = embed(p, i)
    d = s['dates'][s['ev']]; orig = s['packed'][s['ev']]
    saved = prev.save_host(folder/'host.nc', marked, d, s['coords'], s['scale'])
    side_bytes = 0
    restoration = None
    if p['method'] == 'HGW-OISST-adapted':
        raw_side = remaining.hgw.serialize(side)
        (folder/'side.json').write_bytes(raw_side); side_bytes = len(raw_side)
        restored = remaining.hgw.restore(np.ascontiguousarray(saved.T).ravel(), remaining.pk_for(s['coords'], d), side, key)
        restoration = bool(np.array_equal(restored, np.ascontiguousarray(orig.T).ravel()))
        if not restoration: raise AssertionError('HGW restoration failed')
    checks = detection(p, i, saved, side, key, payload)
    con = base.constraints(orig, saved, s['err'][s['ev']])
    pos = checks[0]['accepted']; false_family = any(r['accepted'] for r in checks[1:])
    delta = saved.astype(np.int64)-orig.astype(np.int64)
    r = dict(point=p['id'], method=p['method'], repeat=i, year=2022, information_bits=64,
             coded_bits=128 if p['method'] == 'HGW-OISST-adapted' else 240,
             detection_function='message_verification', detector_reads_Original=False, side_bytes=side_bytes,
             **con, detected=pos, original_accepts=checks[1]['accepted'], null_family_accepts=false_family,
             observed_input_detection_gate=bool(con['input_constraints_met'] and pos and not false_family),
             input_RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*s['scale']),
             max_abs_C=float(abs(delta).max()*s['scale']), changed_values=int(np.count_nonzero(delta)),
             **base.evaluate_science(s, saved, folder))
    verdicts = join_requirements(r)
    dump(folder/'metadata.json', dict(parameters=p, repeat=i, key_sha256=hashlib.sha256(key).hexdigest(),
         payload_hex=payload.hex(), host_sha256=sha(folder/'host.nc'), side=side, side_bytes=side_bytes,
         diagnostics=diagnostics, restoration_exact=restoration, native_roundtrip_exact=True,
         context='2022 marked; full 2021 and 2023 Original; same host as v4'))
    dump(folder/'detection.json', checks); dump(folder/'metrics.json', r); dump(folder/'verdicts.json', verdicts)
    return r


def initialize():
    check_sources()
    if OUT.exists(): raise FileExistsError(OUT)
    OUT.mkdir(); shutil.copy2(CFG, OUT/'protocol.json')
    root = base.water.read_hex_root(ROOT/'keys/watermark_v1.key')
    plans = [dict(repeat=i, payload_hex=derive(root, 'message', i)[:8].hex(),
                  keys=[dict(point=p['id'], domain=domain, sha256=hashlib.sha256(hostkey(root, domain, i, p)).hexdigest())
                        for p in read(CFG)['configurations'] for domain in ('embed', 'paired_wrong')]) for i in range(30)]
    assert len({r['payload_hex'] for r in plans}) == 30
    assert len({k['sha256'] for r in plans for k in r['keys']}) == 120
    dump(OUT/'plan_before_scoring.json', dict(created_utc=utc(), root_key_sha256=hashlib.sha256(root).hexdigest(),
         paired_messages=True, secret_disclosed=False, trials=plans))
    dump(OUT/'environment.json', dict(created_utc=utc(), python=platform.python_version(), numpy=np.__version__,
         netCDF4=base.netCDF4.__version__, inference='No neural inference or model training in v6'))
    # Capture all previous five batches, including cached coefficients and stage receipts.
    olddirs = ['rp1_core_evaluation_v1','rp1_targeted_validation_v2','rp1_use_case_evaluation_v3',
               'rp1_presence_validation_v4','rp1_reconstruction_validation_v5']
    old = {str(f.relative_to(ROOT)):sha(f) for name in olddirs for f in sorted((ROOT/'results'/name).rglob('*')) if f.is_file()}
    dump(OUT/'prior_preservation.json', old)
    init_worker()
    identity = base.evaluate_science(STATE, STATE['packed'][STATE['ev']])
    for req in read(CFG)['requirements']:
        assert base.use.judge(identity, req, True)[0] == 'met', req
    dump(OUT/'identity_reference.json', dict(status='PASS', metrics=identity))
    print('Initialized source/key/message freeze; Original identity passed', len(old), 'legacy files', flush=True)


def verify():
    check_sources(); init_worker(); checks = []; count = 0
    for p in read(CFG)['configurations']:
        for i in range(30):
            folder = OUT/'repetitions'/p['id']/f'r{i:03d}'
            m = read(folder/'metadata.json'); r = read(folder/'metrics.json')
            saved, scale = base.core.read_host(folder/'host.nc', STATE['dates'][STATE['ev']], STATE['coords']['indices'])
            assert sha(folder/'host.nc') == m['host_sha256']
            assert scale == STATE['scale']
            con = base.constraints(STATE['packed'][STATE['ev']], saved, STATE['err'][STATE['ev']])
            for k, value in con.items(): assert value == r[k], k
            assert join_requirements(r) == read(folder/'verdicts.json')
            det = read(folder/'detection.json')
            assert len(det) == 5 and r['detected'] == det[0]['accepted']
            assert r['null_family_accepts'] == any(a['accepted'] for a in det[1:])
            changes = np.load(folder/'changed_decisions.npz')
            for name, field in [('MHW','MHW_changes'),('DHW4','DHW_ge4_changes'),('DHW8','DHW_ge8_changes')]:
                assert len(changes[name+'_time']) == r[field]
                assert np.all(changes[name+'_original'] != changes[name+'_candidate'])
            if p['method'] == 'HGW-OISST-adapted':
                assert len((folder/'side.json').read_bytes()) == r['side_bytes']
                assert read(folder/'side.json') == m['side']
            if i in (0, 29):
                y, side, diag, key, payload = embed(p, i)
                np.testing.assert_array_equal(y, saved)
                assert side == m['side'] and diag == m['diagnostics']
                assert detection(p, i, saved, side, key, payload) == det
                for k, value in base.evaluate_science(STATE, saved).items(): assert value == r[k], k
                checks.append(dict(point=p['id'], repeat=i, embedding=True, detector=True, science=True))
            count += 1
    for rel, expected in read(OUT/'prior_preservation.json').items(): assert sha(ROOT/rel) == expected, rel
    dump(OUT/'verification.json', dict(status='PASS', checked_utc=utc(), hosts=count, joined_verdicts=count*len(read(CFG)['requirements']),
         exact_replays=checks, legacy_files_unchanged=len(read(OUT/'prior_preservation.json')),
         source_hashes_checked=len(read(CFG)['source_sha256'])))
    print('PASS', count, 'host readbacks, four exact scientific/detection replays, legacy preservation', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['initialize','repetitions','verify'])
    ap.add_argument('--workers', type=int, default=4); args = ap.parse_args()
    if not 1 <= args.workers <= 4: raise ValueError('1..4 workers')
    if args.stage == 'initialize': initialize(); return
    check_sources(); receipt = OUT/'execution'/f'{args.stage}.json'
    if receipt.exists(): raise FileExistsError(receipt)
    dump(receipt, dict(status='RUNNING', started_utc=utc(), workers=args.workers))
    try:
        if args.stage == 'verify': verify()
        else:
            todo = [(p, i) for i in range(30) for p in read(CFG)['configurations']]
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
                for j, r in enumerate(pool.map(run_one, todo)):
                    print(f"{j+1}/60 {r['point']} r{r['repeat']:03d} detected={r['detected']} MHW={r['MHW_changes']} DHW4={r['DHW_ge4_changes']} DHW8={r['DHW_ge8_changes']}", flush=True)
        check_sources()
        dump(receipt, dict(status='COMPLETE', completed_utc=utc(), workers=args.workers))
    except Exception:
        dump(receipt, dict(status='FAILED', failed_utc=utc(), traceback=traceback.format_exc())); raise


if __name__ == '__main__': main()
