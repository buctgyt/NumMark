"""Execution optimizations with outputs checked against the frozen adapters.

Only one key's Li positions are cached; no new watermark algorithm or encoding.
"""
import math
import hashlib
import numpy as np
from .li2005_numeric_v1 import Li2005
from .classic_numeric_v1 import BC, zero_features as reference_zero_features


def zero_features(name, x, ids, key, quantum):
    """Move the identical whole-table int64 conversion outside the BC group loop."""
    if name != BC:
        return reference_zero_features(name, x, ids, key, quantum)
    x = np.asarray(x, float)
    if x.ndim != 2 or len(x) != len(ids) or not np.isfinite(x).all():
        raise ValueError('Aligned finite numerical table required')
    n, p = x.shape
    groups = max(1, math.ceil(n/64))
    buckets = [[] for _ in range(groups)]
    for i in sorted(range(n), key=lambda i: str(ids[i])):
        tag = hashlib.sha256(key + str(ids[i]).encode() + key).digest()
        buckets[int.from_bytes(tag, 'big') % groups].append(i)
    ticks = np.rint(x/np.asarray(quantum)).astype(np.int64)
    result = {}
    for group, indices in enumerate(buckets):
        for i in indices:
            remaining = list(range(p)); bits = []
            for k in range(p):
                tag = hashlib.sha256(key + f'{ids[i]}/{k}'.encode()).digest()
                col = remaining.pop(int.from_bytes(tag, 'big') % len(remaining))
                bits.append(int(ticks[i, col] < 0))
            result[f'{group}/{ids[i]}'] = bits
    return result


class CachedLi2005(Li2005):
    def indices(self, x, key):
        token = (key, x.shape)
        if getattr(self, '_token', None) != token:
            self._positions = np.asarray(list(super().positions(x, key)), dtype=np.int64).T
            self._token = token
        return self._positions

    def embed(self, x, key, payload):
        bits = np.unpackbits(np.frombuffer(payload, np.uint8))
        if len(bits) != self.information_bits:
            raise ValueError('64-bit fingerprint required')
        y = np.rint(x).astype(np.int64).copy()
        i, j, bit, k, mask = self.indices(x, key)
        y[i, j] = (y[i, j] & ~(1 << bit)) | ((bits[k] ^ mask) << bit)
        counts = np.bincount(k, minlength=self.information_bits)
        return y.astype(float), {}, dict(votes_per_bit=counts.tolist(), uncovered_bits=int((counts == 0).sum()))

    def detect(self, x, key, side, original=None):
        a = np.rint(x).astype(np.int64)
        i, j, bit, k, mask = self.indices(x, key)
        values = ((a[i, j] >> bit) & 1) ^ mask
        votes = np.bincount(k * 2 + values, minlength=self.information_bits * 2).reshape(-1, 2)
        bits = np.where(votes[:, 0] > votes[:, 1], 0, np.where(votes[:, 1] > votes[:, 0], 1, -1))
        return dict(bits=bits.tolist(), valid=True, votes_per_bit=votes.sum(1).tolist())
