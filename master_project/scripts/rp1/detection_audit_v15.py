"""Frozen, source-disclosed detection audit of four v14 generation adaptations.

No neural training, embedding, generator, or prior result is changed. Detection
uses native data only; pre-generation noise is a separate diagnostic oracle.
"""
import argparse
import hashlib
import hmac
import math
import os
import platform
import tempfile
import time
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from scipy.stats import beta
import generation_adapters_v14 as a

g = a.g
OUT = g.ROOT / 'results/rp1_detection_audit_v15'
CFG = g.ROOT / 'configs/rp1/detection_audit_v15/protocol.json'
CAL_N, TEST_N, WRONG_N = 99, 300, 4
ALPHA = .01


def secret(label):
    root = g.base.read_hex_root(g.ROOT / 'keys/watermark_v1.key')
    return hmac.new(root, ('RP1-v15/detection/' + label).encode(), hashlib.sha256).digest()


def rng(label):
    return np.random.default_rng(a.seed(secret('rng/' + label)))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def strata(method):
    if method == 'TimeWak':
        return [(-1, f'h{h}') for h in (8, 16)]
    settings = {'MUSE': ['m2', 'm4'], 'TableMark': ['gap1', 'gap2'], 'TabWak': ['clone2']}[method]
    return [(site, setting) for site in range(4) for setting in settings]


def tab_labels(key):
    return np.tile(np.arange(8), 2)[np.random.default_rng(a.seed(key)).permutation(16)]


def tab_overlap(key, wrong):
    labels = tab_labels(key)[np.argsort(np.random.default_rng(a.seed(wrong)).permutation(16))]
    return float(np.mean(labels[:8] == labels[8:]))


def time_labels(key, interval):
    import timewak_adapter_v14 as t
    feature, temporal = t.permutations(key)
    labels = np.empty((480, 4), int)
    for j in range(480):
        labels[j] = np.arange(4) + 4 * (j // interval) if j % interval == 0 else labels[j-1, feature[j]]
    return np.stack([labels[temporal[j], j] for j in range(4)], 1)


def time_overlap(key, wrong, interval):
    import timewak_adapter_v14 as t
    labels = time_labels(key, interval)
    feature, temporal = t.permutations(wrong)
    undo = np.stack([labels[np.argsort(temporal[j]), j] for j in range(4)], 1)
    return float(np.concatenate([undo[j] == undo[j-1, feature[j]] for j in range(1, 480) if j % interval]).mean())


def threshold(scores, alpha=ALPHA):
    """Strict order-statistic cutoff; do not tune using positives or holdout."""
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError('Not enough calibration tables for the registered rank')
    return float(np.nextafter(np.sort(scores)[rank-1], np.inf)), rank


def binomial(k, n):
    return dict(k=int(k), n=int(n), rate=k/n,
                CP95_low=0. if k == 0 else float(beta.ppf(.025, k, n-k+1)),
                CP95_high=1. if k == n else float(beta.ppf(.975, k+1, n-k)),
                upper95_one_sided=1. if k == n else float(beta.ppf(.95, k+1, n-k)))


def freeze():
    if CFG.exists():
        raise FileExistsError(CFG)
    prior = g.read(a.OUT.parent / 'delivery_manifest.json')
    mismatches = [name for name, rec in prior['files'].items() if g.sha(g.ROOT/name) != rec['sha256']]
    if mismatches:
        raise AssertionError(mismatches)
    g.dump(OUT/'prior_delivery_before_update.json', dict(file_count=prior['file_count'], mismatches=mismatches,
           manifest_sha256=g.sha(a.OUT.parent/'delivery_manifest.json'), checked_utc=g.base.now()))
    sources = [Path(__file__), Path(a.__file__), Path(__file__).with_name('latent_diffusion_v14.py'),
               Path(__file__).with_name('timewak_adapter_v14.py'), a.OUT/'protocol.json',
               a.OUT/'timewak/protocol.json', a.OUT/'diffusion/checkpoint.pt', a.OUT/'timewak/checkpoint.pt',
               a.OUT/'timewak/normalization.npz']
    sources += list((a.OUT/'models').glob('site*/model.npz'))
    sources += list((a.OUT/'calibration').glob('*/*.json')) + [a.OUT/'timewak/calibration.json']
    g.dump(CFG, dict(created_utc=g.base.now(), version=15, methods=['MUSE', 'TableMark', 'TabWak', 'TimeWak'],
        scope='Detection-only confirmation on fresh generated data and fresh keys, conditional on frozen v14 models; not new real years, model seeds, attacks, or observational main23.',
        unchanged='v14 generators, embedding rules, native int16 precision, 480 days, 2025 score year, four locations,512 rows per single-site table /128 joint sequences forTimeWak.',
        calibration=dict(tables_per_stratum=CAL_N, wrong_keys_per_table=WRONG_N, alpha=ALPHA,
            rule='Order rank ceil((n+1)*(1-alpha)) of per-table max(unmarked under correct key,marked under each of4 independent wrong keys);strict greater via nextafter. No positive scores used.',
            interpretation='1% marginal research screening target for this five-query negative family under exchangeability;not conditional guarantee,security standard,or simultaneous14-stratum guarantee.'),
        validation=dict(tables_per_score_stratum=TEST_N, strata={m:strata(m) for m in ['MUSE','TabWak','TimeWak']},
            wrong_keys_per_table=WRONG_N, rules='Freeze per-stratum calibration file before fresh test generation. Same fresh tables scored with old and new thresholds. Four wrong keys form one family outcome;not four independent observations.',
            uncertainty='Clopper-Pearson two-sided95% and one-sided95% upper;300zero errors gives0.994%upper perstratum,not simultaneous assurance. No optional stopping or post-test changes.'),
        tablemark=dict(tables_per_stratum=64, identities='0..15 each4times;fresh template key per table;all4sites and gaps1/2.',
            variants=['original16 identity registry', 'restricted registry: reserve identity0,issue only1..15;identity0 positive is ineligible'],
            controls='Fixed-histogram unmarked;additional free-mixture unmarked;all other identities;four independently keyed wrong templates with their OWN matching codebooks,not just the true codebook.',
            limits='Restricted registry is a new local capability restriction,not paper reproduction or guaranteed remedy. Both variants and every failure retained. No formal attack optimizer.'),
        diagnostic='Compare oracle signs vs native-data inversion;derive shared clone pairs/chain-origin collisions analytically. Floating output inverse audited on retained test0..2 only. Oracle never feeds detector.',
        retention='All per-table statistics,independent seed/key domains,hashes,and replay recipes saved;native paired arrays retained for calibration0,test0,1,2,last;TableMark first16identities. Every table written/read int16 before detection. Other native arrays regenerated from frozen code/models/domain;no redundant full pools.',
        science='No new science-acceptance claim. v14 scientific distributions remain conditional evidence for unchanged embedding;new detection outcomes are not falsely joined to old artifacts. Restricted TableMark changes allowable identity set.',
        random_domain='HMAC(root,RP1-v15/detection/{method}/site{site}/{setting}/{cal|test}/{index}/{key|wrong/j});rng domain separate;no v14 seeds reused.',
        environment=dict(python=platform.python_version(), numpy=np.__version__, cuda_required=True, neural_model_training='none'),
        source_sha256={str(p.relative_to(g.ROOT)):g.sha(p) for p in sources}))
    print('FROZEN', CFG, flush=True)


def check_frozen():
    cfg = g.read(CFG)
    for name, sha in cfg['source_sha256'].items():
        if g.sha(g.ROOT/name) != sha:
            raise AssertionError('Frozen source changed: '+name)
    return cfg


def native_readback(unmarked, marked, folder, retain):
    with tempfile.TemporaryDirectory(prefix='rp1-v15-') as temp:
        p = Path(temp)/'native.npz'
        np.savez(p, unmarked=unmarked, marked=marked)
        with np.load(p) as saved:
            uq, mq = saved['unmarked'].copy(), saved['marked'].copy()
        assert uq.dtype == mq.dtype == np.int16
        np.testing.assert_array_equal(uq, unmarked)
        np.testing.assert_array_equal(mq, marked)
    meta = {name+'_array_sha256':g.base.arrhash(x) for name, x in [('unmarked', uq), ('marked', mq)]}
    if retain:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'native.npz', unmarked=uq, marked=mq)
        meta['native_file_sha256'] = g.sha(folder/'native.npz')
    meta['native_retained'] = retain
    return uq, mq, meta


class Engine:
    def __init__(self, method, device):
        self.method = method
        self.models = [a.model(i) for i in range(4)]
        if method == 'TabWak':
            import latent_diffusion_v14 as d
            self.module = d
            self.net, self.alpha, self.device = d.load(device)
        elif method == 'TimeWak':
            import torch
            import timewak_adapter_v14 as t
            self.module = t
            self.device = t.cuda(device)
            self.net = t.Denoiser().to(self.device)
            self.net.load_state_dict(torch.load(t.OUT/'checkpoint.pt', map_location=self.device, weights_only=True))
            self.net.eval()
            self.alpha = t.schedule(self.device)
            self.norm = dict(np.load(t.OUT/'normalization.npz'))

    def time_generate(self, noise):
        z = self.module.transform(noise, self.net, self.alpha, self.device)
        n = self.norm
        return a.native(z*n['std']+n['mean']+n['target_seasonal'], float(n['scale'])), z

    def time_recover(self, q):
        n = self.norm
        return self.module.transform((q.astype(float)*float(n['scale'])-n['target_seasonal']-n['mean'])/n['std'], self.net, self.alpha, self.device, True)

    def trial(self, site, setting, phase, index, persist=True):
        method = self.method
        label = f'{method}/site{site}/{setting}/{phase}/{index}'
        folder = OUT/'runs'/method/f'site{site}'/setting/phase/f'r{index:04d}'
        key = secret(label+'/key')
        wrongs = [secret(label+f'/wrong/{j}') for j in range(WRONG_N)]
        retain = (index == 0 if phase == 'cal' else index in (0, 1, 2, TEST_N-1))
        if method == 'TableMark':
            retain = index < 16
        meta = dict(method=method, site=site, setting=setting, phase=phase, index=index, random_domain=label,
                    key_sha256=digest(key), wrong_key_sha256=[digest(w) for w in wrongs], source_protocol_sha256=g.sha(CFG))
        if method == 'MUSE':
            k = int(setting[1:])
            pool = a.draw(self.models[site], 512*k, rng(label+'/pool')).reshape(512, k, 480)
            mq, _ = a.muse(pool, key, rng(label+'/ties'))
            uq = pool[:, 0]
        elif method == 'TableMark':
            m = self.models[site]
            pairs, codebook = a.template(m, key)
            initial = a.histogram(m['counts'], 512)
            buyer = index % 16
            desired = a.marked_histogram(initial, pairs, codebook[buyer], int(setting[3:]))
            uq, _ = a.conditional_table(m, initial, rng(label+'/conditional'))
            mq, _ = a.conditional_table(m, desired, rng(label+'/conditional'))
        elif method == 'TabWak':
            d = self.module
            uq, unoise = d.generate(site, 512, rng(label+'/noise'), self.net, self.alpha, self.device)
            mq, mnoise = d.generate(site, 512, rng(label+'/noise'), self.net, self.alpha, self.device, key)
        else:
            d = self.module
            interval = int(setting[1:])
            unoise = rng(label+'/noise').standard_normal((128, 480, 4))
            mnoise = d.marked_noise(128, key, rng(label+'/noise'), interval)
            uq, ufloating = self.time_generate(unoise)
            mq, mfloating = self.time_generate(mnoise)
        uq, mq, native_meta = native_readback(uq, mq, folder, retain and persist)
        meta.update(native_meta)
        if method == 'TableMark':
            decoded, actual = a.table_decode(mq, m, pairs)
            original, initial_actual = a.table_decode(uq, m, pairs)
            np.testing.assert_array_equal(actual, desired)
            np.testing.assert_array_equal(initial_actual, initial)
            matches = lambda bits, cb:np.flatnonzero(np.all(cb == bits, axis=1)).tolist()
            free = a.draw(m, 512, rng(label+'/free_unmarked'))
            # Independently saved/reloaded free-mixture null as well.
            free, _, freemeta = native_readback(free, free, folder/'free', False)
            freebits, _ = a.table_decode(free, m, pairs)
            wrong_matches = []
            for w in wrongs:
                wp, wc = a.template(m, w)
                wb, _ = a.table_decode(mq, m, wp)
                wrong_matches.append(matches(wb, wc))
            mm, um, fm = matches(decoded, codebook), matches(original, codebook), matches(freebits, codebook)
            restricted = lambda ids:[i for i in ids if i != 0]
            meta.update(buyer=buyer, decoded_bits=decoded.tolist(), expected_bits=codebook[buyer].tolist(),
                unmarked_bits=original.tolist(), codebook=codebook.tolist(), pairs=pairs.tolist(),
                marked_matches=mm, unmarked_matches=um, free_unmarked_matches=fm, wrong_template_matches=wrong_matches,
                positive=buyer in mm, wrong_identity_any=any(i != buyer for i in mm),
                original_registry_negative_family=bool(um or fm or any(wrong_matches)),
                restricted_positive_eligible=buyer != 0, restricted_positive=buyer in restricted(mm),
                restricted_unmarked=bool(restricted(um)), restricted_free_unmarked=bool(restricted(fm)),
                restricted_wrong_template_any=any(restricted(x) for x in wrong_matches),
                restricted_negative_family=bool(restricted(um) or restricted(fm) or any(restricted(x) for x in wrong_matches)),
                free_unmarked_array_sha256=freemeta['unmarked_array_sha256'], fixed_histogram_verified=True)
        else:
            if method == 'MUSE':
                scorer = a.muse_scores
                ur, mr = uq, mq
            elif method == 'TabWak':
                scorer = d.tabwak_scores
                ur = d.recover(uq, site, self.net, self.alpha, self.device)
                mr = d.recover(mq, site, self.net, self.alpha, self.device)
            else:
                scorer = lambda z,k:d.scores(z,k,interval)
                ur, mr = self.time_recover(uq), self.time_recover(mq)
            pos, null = float(scorer(mr,key).mean()), float(scorer(ur,key).mean())
            wrong = [float(scorer(mr,w).mean()) for w in wrongs]
            meta.update(positive_score=pos, unmarked_score=null, wrong_key_scores=wrong,
                        negative_family_score=max([null]+wrong))
            if method == 'MUSE':
                meta['duplicate_hash_tuples'] = len(mq)-len(np.unique(mq[:,[84,266,448]],axis=0))
            else:
                oracle = [float(scorer(mnoise,w).mean()) for w in wrongs]
                shared = [tab_overlap(key,w) if method == 'TabWak' else time_overlap(key,w,interval) for w in wrongs]
                meta.update(oracle_positive=float(scorer(mnoise,key).mean()), oracle_wrong_scores=oracle,
                    shared_origin_fraction=shared, expected_oracle_wrong=[.5+.5*x for x in shared],
                    inversion_RMS_marked=float(np.sqrt(np.mean((mr-mnoise)**2))),
                    inversion_RMS_unmarked=float(np.sqrt(np.mean((ur-unoise)**2))))
                if phase == 'test' and index < 3:
                    if method == 'TabWak':
                        floating = d.transform(mnoise,site,self.net,self.alpha,self.device)
                        recovered = d.transform(floating,site,self.net,self.alpha,self.device,True)
                    else:
                        recovered = d.transform(mfloating,self.net,self.alpha,self.device,True)
                    meta.update(float_inversion_RMS=float(np.sqrt(np.mean((recovered-mnoise)**2))),
                        float_positive_score=float(scorer(recovered,key).mean()),
                        float_wrong_scores=[float(scorer(recovered,w).mean()) for w in wrongs])
        if persist:
            g.dump(folder/'result.json', meta)
        return meta


def old_threshold(method, site, setting):
    if method == 'TimeWak':
        return g.read(a.OUT/'timewak/calibration.json')['thresholds'][setting[1:]]
    return g.read(a.OUT/'calibration'/method/f'site{site}.json')['threshold']


def run(method, device, setting_filter=None):
    check_frozen()
    engine = Engine(method, device)
    started = time.monotonic()
    for site, setting in strata(method):
        if setting_filter and setting != setting_filter:
            continue
        base = OUT/'runs'/method/f'site{site}'/setting
        if method != 'TableMark':
            scores = []
            hashes = []
            for i in range(CAL_N):
                p = base/'cal'/f'r{i:04d}'/'result.json'
                row = g.read(p) if p.exists() else engine.trial(site,setting,'cal',i)
                scores.append(row['negative_family_score'])
                hashes.append(g.sha(p))
            cutoff, rank = threshold(scores)
            record = dict(method=method,site=site,setting=setting,alpha=ALPHA,n=CAL_N,rank=rank,
                threshold=cutoff,old_threshold=old_threshold(method,site,setting),calibration_result_sha256=hashes,
                protocol_sha256=g.sha(CFG),frozen_before_test=True)
            if (base/'calibration.json').exists():
                previous = g.read(base/'calibration.json')
                assert all(previous[k]==v for k,v in record.items())
            else:
                assert not (base/'test').exists(), 'No calibration after validation begins'
                g.dump(base/'calibration.json',dict(**record,frozen_utc=g.base.now()))
        count = 64 if method == 'TableMark' else TEST_N
        for i in range(count):
            p = base/'test'/f'r{i:04d}'/'result.json'
            if not p.exists():
                row = engine.trial(site,setting,'test',i)
                if method != 'TableMark':
                    row['calibration_sha256'] = g.sha(base/'calibration.json')
                    row['threshold'] = cutoff
                    g.dump(p,row)
            if i % 50 == 0:
                print(method,site,setting,'test',i,'seconds',round(time.monotonic()-started,1),flush=True)
        print('DONE',method,site,setting,'seconds',round(time.monotonic()-started,1),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze','run'])
    parser.add_argument('--method', choices=['MUSE','TableMark','TabWak','TimeWak'])
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--setting')
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze()
    else:
        run(args.method,args.device,args.setting)
