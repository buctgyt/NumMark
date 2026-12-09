"""Auditable numerical profiles, not claims of paper-exact reproductions.

Li T/M: Li, Swarup & Jajodia, CCS2003 sections 2.2 and 3.3.
BC: Bhattacharya & Cortesi, ICISS2009 algorithm 2, explicit signed-int64 MSB.
DCT: Sahin et al., PAJES2018 section 3, sign features of two-dimensional DCT.
"""
import hashlib
import math
import numpy as np
from scipy.fft import dctn
from .zero_numeric_v8 import hash_json

LI = 'Li-T-fingerprint'
BC = 'BC2009-int64-adapted'
DCT = 'DCT2018-adapted'


def h(key, value):
    return hashlib.sha256(key + value).digest()


class LiFingerprint:
    name = LI
    information_bits = 64
    capability = dict(function='message', original_access=False, secret_key=True,
                      identity='Li-T-core-CCS2003-section2-numeric-v1',
                      adaptation='SHA256; signed integer lattice; explicit public unique record IDs; 64-bit supplied recipient code; gamma1 xi1 tau0.5')

    def __init__(self, ids, variant='T', gamma=1, xi=1):
        self.ids = np.asarray(ids).astype(str)
        self.variant, self.gamma, self.xi = variant, gamma, xi
        self.p = dict(variant=variant, gamma=gamma, xi=xi, tau=.5, information_bits=64)
        self.capability = dict(type(self).capability, identity=f'Li-{variant}-core-CCS2003-numeric-v1',
                               row_identity='public stable IDs' if variant=='T' else 'two minimum hashes of high attribute bits; no primary key needed')

    def positions(self, x, key):
        a = np.rint(x).astype(np.int64)
        if len(a) != len(self.ids):
            raise ValueError('Public row IDs must follow the candidate rows')
        if self.variant == 'M' and a.shape[1] < 2:
            raise ValueError('Li M needs at least two numerical attributes')
        for row in range(len(a)):
            if self.variant == 'T':
                primary = self.ids[row].encode()
                columns = None
            elif self.variant == 'M':
                # Discard exactly the xi low bits; arithmetic shift defines negatives.
                tags = [h(key, str(int(v) >> self.xi).encode()) for v in a[row]]
                ordered = sorted(tags)
                primary = ordered[0] + ordered[1]
                columns = [j for j, tag in enumerate(tags) if tag == ordered[0]]
            else:
                raise ValueError(self.variant)
            first = h(key, primary)
            v1, v2 = int.from_bytes(first, 'big'), int.from_bytes(h(key, first), 'big')
            if v2 % self.gamma:
                continue
            for col in ([v2 % a.shape[1]] if columns is None else columns):
                yield row, col, v2 % self.xi, v1 % self.information_bits, v1 % 2

    def embed(self, x, key, payload):
        bits = np.unpackbits(np.frombuffer(payload, np.uint8))
        if len(bits) != self.information_bits:
            raise ValueError('64-bit recipient code required')
        y = np.rint(x).astype(np.int64).copy()
        counts = np.zeros(self.information_bits, int)
        for i, j, bit, k, mask in self.positions(x, key):
            y[i, j] = (int(y[i, j]) & ~(1 << bit)) | ((int(bits[k]) ^ mask) << bit)
            counts[k] += 1
        return y.astype(float), {}, dict(votes_per_bit=counts.tolist(), uncovered_bits=int((counts == 0).sum()))

    def detect(self, x, key, side, original=None):
        a = np.rint(x).astype(np.int64)
        votes = np.zeros((self.information_bits, 2), int)
        for i, j, bit, k, mask in self.positions(x, key):
            votes[k, ((int(a[i, j]) >> bit) & 1) ^ mask] += 1
        bits = np.where(votes[:, 0] > votes[:, 1], 0, np.where(votes[:, 1] > votes[:, 0], 1, -1))
        return dict(bits=bits.tolist(), valid=True, votes_per_bit=votes.sum(1).tolist())


def zero_features(name, x, ids, key, quantum):
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) != len(ids) or not np.isfinite(x).all():
        raise ValueError('Aligned finite numerical table required')
    n, p = x.shape
    groups = max(1, math.ceil(n/p)) if name == DCT else max(1, math.ceil(n/64))
    ordered = sorted(range(n), key=lambda i: str(ids[i]))
    buckets = [[] for _ in range(groups)]
    for i in ordered:
        tag = hashlib.sha256(key + str(ids[i]).encode() + key).digest()
        buckets[int.from_bytes(tag, 'big') % groups].append(i)
    result = {}
    for group, indices in enumerate(buckets):
        if name == DCT:
            size = max(1, p//2)
            for k in range(0, len(indices), size):
                block = indices[k:k+size]
                signs = (dctn(x[block], type=2, norm='ortho') >= 0).astype(np.uint8)
                result[f'{group}/{k//size}'] = signs.ravel().tolist()
        elif name == BC:
            # Fixed signed int64 representation is an explicit adaptation choice.
            # It may give constant MSBs and fail; do not substitute a data hash.
            ticks = np.rint(x/np.asarray(quantum)).astype(np.int64)
            for i in indices:
                remaining = list(range(p));bits = []
                for k in range(p):
                    tag = h(key, f'{ids[i]}/{k}'.encode())
                    col = remaining.pop(int.from_bytes(tag, 'big') % len(remaining))
                    bits.append(int(ticks[i, col] < 0))
                result[f'{group}/{ids[i]}'] = bits
        else:
            raise ValueError(name)
    return result


def register(name, x, ids, key, columns, quantum):
    body = dict(method=name, shape=list(x.shape), columns=list(map(str, columns)),
                row_id_set_hash=hash_json(sorted(map(str, ids))), quantum=list(map(float, quantum)),
                features=zero_features(name, x, ids, key, quantum),
                registry='external frozen certificate hash; no deployed trusted authority',
                adaptation=('SHA256 grouping, stable public-ID order, DCT-II ortho, sign>=0, final short block unpadded; no encryption/confidentiality claim'
                            if name == DCT else 'SHA256 partition/permutation, shrinking permutation modulus, signed int64 lattice MSB, exact feature comparison; not full original encoding reproduction'))
    return dict(body, certificate_sha256=hash_json(body))


def verify(x, ids, key, cert, expected, columns):
    body = {k:v for k,v in cert.items() if k != 'certificate_sha256'}
    intact = hash_json(body) == cert.get('certificate_sha256') == expected
    schema = list(map(str, columns)) == cert['columns']
    if not intact or not schema:
        return dict(accepted=False, score=0., certificate_valid=intact, schema_match=schema)
    current = zero_features(cert['method'], x, ids, key, cert['quantum'])
    count = total = 0
    for label in set(current) | set(cert['features']):
        a,b = current.get(label, []),cert['features'].get(label, [])
        count += sum(v == w for v,w in zip(a,b));total += max(len(a),len(b))
    same_ids = hash_json(sorted(map(str, ids))) == cert['row_id_set_hash']
    accepted = same_ids and list(x.shape) == cert['shape'] and current == cert['features']
    return dict(accepted=bool(accepted), score=count/max(total,1), certificate_valid=True,
                same_ids=same_ids, feature_bits=total)
