"""Complete existing QIM midpoint products under the frozen common attack protocol.

No new embedding, model fitting, or representation-only evaluation. All utility
contrasts compare original values with the final saved watermarked values.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.rp1 import common_attacks_v1 as common

u, m, A = common.msg.u, common.msg.m, common.msg.A
OUT = ROOT / 'results/rp1_qim_midpoint_joint_v1'
CFG = ROOT / 'configs/rp1/qim_midpoint_joint_v1/protocol.json'
OLD_CFG = common.CFG
OLD_TASK_OUT = u.OUT
DIDS = ['D01', 'D08', 'D14', 'D18', 'D19', 'D20', 'D21']
NATIVE_BUILD = common.msg.build


def rel(p):
    return str(Path(p).relative_to(ROOT))


def build(job):
    if not job.get('midpoint'):
        return NATIVE_BUILD(job)
    c, o, policy, _ = NATIVE_BUILD(job['parent_job'])
    m.set_value(o, 'QIM', job['parameter_value'])
    assert A.fingerprint(c['raw']) == job['input_sha256']
    assert A.fingerprint(c['idx']) == job['indices_sha256']
    assert m.parameters(o) == job['parameters']
    return c, o, policy, job['records']


def prepare():
    assert not CFG.exists(), 'Protocol already frozen; use run to resume'
    prior = A.read(OLD_CFG)
    with (ROOT / 'reports/rp1_protection_utility_master_v2/results_master.csv').open(encoding='utf-8-sig') as f:
        master = list(csv.DictReader(f))
    jobs, sources, checks = [], {}, []
    for did in DIDS:
        ends = {float(j['parameter_value']): j for j in prior['jobs']
                if j['kind'] == 'message' and j['dataset'] == did and j['method'] == 'QIM'}
        low, high = ends[1.], ends[10.]
        c, o, policy, recs = NATIVE_BUILD(low)
        assert A.fingerprint(c['raw']) == low['input_sha256'] == high['input_sha256']
        assert A.fingerprint(c['idx']) == low['indices_sha256'] == high['indices_sha256']
        assert low['shape'] == high['shape'] == list(c['raw'].shape)
        source = ROOT / f'results/rp1_minimum_budget_v1/pairs/{did}/QIM/search.json'
        search = A.read(source)
        sources[rel(source)] = A.sha(source)
        for value in (2., 5.):
            trial = next(t for t in search['trials'] if t['value'] == value)
            assert trial['passed'] and len(trial['checks']) == 3
            row = next(r for r in master if r['dataset'] == did and r['method'] == 'QIM'
                       and float(r['parameter_value']) == value)
            m.set_value(o, 'QIM', value)
            products = []
            for i, r in enumerate(trial['checks']):
                digest = common.msg.old.digest([r['key_hex'], r['payload_hex']])
                assert digest == low['products'][i]['credentials_sha256'] == high['products'][i]['credentials_sha256']
                assert r['key_hex'] == recs[i]['key_hex'] and r['payload_hex'] == recs[i]['payload_hex']
                assert len(bytes.fromhex(r['payload_hex'])) * 8 == 64
                for field in ('saved_product', 'side_file'):
                    p = ROOT / r[field]
                    assert A.sha(p) == r['artifact_sha256'][p.name]
                    sources[r[field]] = A.sha(p)
                w = u.load(ROOT / r['saved_product'])['values']
                assert w.shape == c['raw'].shape and A.fingerprint(w) == r['output_sha256']
                clean = m.decode(common.forest.clone_receiver(o), c, m.restored(c, w),
                                 A.read(ROOT / r['side_file']), bytes.fromhex(r['key_hex']), bytes.fromhex(r['payload_hex']))
                assert clean['ber'] == 0 and clean.get('crc') is not False
                products.append(dict(path=r['saved_product'], side=r['side_file'],
                                     sha256=sources[r['saved_product']], side_sha256=sources[r['side_file']],
                                     credentials_sha256=digest))
            j = dict(low, config_id=row['config_id'], midpoint=True, parent_job=low,
                     origin='既有中间参数补齐', parameter_value=value, parameters=m.parameters(o),
                     products=products, records=trial['checks'], source=rel(source),
                     policy=policy, dataset_name=row['dataset_name'])
            jobs.append(j)
            checks.append(dict(config_id=j['config_id'], input_and_indices_match=True,
                               endpoint_credentials_match=True, artifact_hashes_match=True,
                               clean_checks=3, clean_BER=0, reused_watermarked_data=True))
            print('PREFLIGHT', did, value, 'input/credentials/products/clean OK', flush=True)
    for p in [OLD_CFG, ROOT / 'reports/rp1_protection_utility_master_v2/results_master.csv']:
        sources[rel(p)] = A.sha(p)
    # Capture existing derived input/model artifacts and currently imported source.
    for name in prior['sources']:
        if name.startswith('data/derived/') and any('/' + d + '/' in name for d in DIDS):
            sources[name] = A.sha(ROOT / name)
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file:
            p = Path(file).resolve()
            if p.is_relative_to(ROOT) and p.suffix == '.py' and '.venv' not in p.parts:
                sources[rel(p)] = A.sha(p)
    sources[rel(Path(__file__))] = A.sha(Path(__file__))
    u.write(CFG, dict(version='qim-midpoint-joint-v1', status='frozen_before_attacks', jobs=jobs,
                     attacks=prior['attacks'], levels=prior['levels'], seeds=prior['seeds'], mix=prior['mix'],
                     parent_protocol=rel(OLD_CFG), parent_protocol_sha256=A.sha(OLD_CFG),
                     preflight=checks, sources=sources, expected_observations=14*3*5*5*30,
                     new_embeddings=0, new_training=0, reused_products=42,
                     utility='Original to saved watermarked data, fixed existing model/science tasks and validation scope only.',
                     parameter_selection='All seven previously two-point series; strengths 2 and 5 fixed before attacks. Retain all outcomes.'))


def task(did, c, values):
    sig = hashlib.sha256((did + A.fingerprint(values) + A.fingerprint(np.asarray(c['idx']))).encode()).hexdigest()
    old = OLD_TASK_OUT / 'task_cache' / did / (sig + '.json')
    if old.exists() and old.with_suffix('.npz').exists():
        r = A.read(old)
        assert r['input_values_sha256'] == A.fingerprint(values)
        assert r['indices_sha256'] == A.fingerprint(c['idx'])
        return r, u.load(old.with_suffix('.npz'))['prediction'], rel(old)
    r, pred, _ = u.task(did, c, values)
    return r, pred, rel(u.OUT / 'task_cache' / did / (sig + '.json'))


def work(job):
    start = time.monotonic()
    common.CFG, common.OUT = CFG, OUT / 'attacks'
    common.msg.build = build
    u.OUT = OUT / 'utility'
    u.PAIRS = [('total', 0, 1)]
    dest = OUT / 'configurations' / job['config_id']
    final = dest / 'complete.json'
    ph = A.sha(CFG)
    if final.exists():
        r = A.read(final)
        assert r['protocol_sha256'] == ph
        return r
    attacks = common.work(job)
    assert sum(len(r['observations']) for r in attacks['records']) == 2250
    c, o, policy, records = build(job)
    c['did'] = job['dataset']
    original = task(job['dataset'], c, c['raw'])
    utilities = []
    for i, rec in enumerate(records):
        checkpoint = dest / f'utility{i}.json'
        if checkpoint.exists():
            uu = A.read(checkpoint)
            assert uu['protocol_sha256'] == ph
        else:
            w = u.load(ROOT / rec['saved_product'])['values']
            marked = task(job['dataset'], c, w)
            # views uses its middle argument only for the unused representation
            # view; pass raw and retain only raw/final for every calculation.
            ids, views = u.views(c, c['raw'], w)
            total_views = [views[0], views[2]]
            uu = dict(repeat=i, product=rec['saved_product'], product_sha256=A.sha(ROOT / rec['saved_product']),
                      input_sha256=A.fingerprint(c['raw']), output_sha256=A.fingerprint(w),
                      protocol_sha256=ph, task_sources=[original[2], marked[2]],
                      task=u.contrasts(job['dataset'], [original[0], marked[0]], [original[1], marked[1]])['total'],
                      distortion=m.b.distortion(c['_metric_context'], w, reference=c['raw']),
                      input_statistics=u.statistics([c['raw'], w], c['names']),
                      validation_statistics=u.statistics(total_views, c['names']),
                      science_total=u.science(job['dataset'], c, ids, total_views).get('total', {}),
                      clean=attacks['records'][i]['clean'])
            u.write(checkpoint, uu)
        utilities.append(uu)
        print('UTILITY', job['config_id'], i, flush=True)
    result = dict(status='complete', config_id=job['config_id'], dataset=job['dataset'],
                  strength=job['parameter_value'], protocol_sha256=ph, utilities=utilities,
                  attack_source=rel(common.path(job) / 'complete.json'), seconds=time.monotonic()-start)
    u.write(final, result)
    return result


def run(workers):
    protocol = A.read(CFG)
    for name, h in protocol['sources'].items():
        assert A.sha(ROOT / name) == h, name
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(work, j) for j in protocol['jobs']]):
            r = future.result()
            print('DONE', r['config_id'], round(r['seconds'], 2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['prepare', 'run'])
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    prepare() if args.action == 'prepare' else run(args.workers)
