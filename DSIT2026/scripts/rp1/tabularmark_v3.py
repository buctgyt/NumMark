"""TabularMark numerical Algorithms 1/2, with coordinate-aligned Original access.

Author synthetic implementation's copy-inside-loop bug is corrected. This is
not the paper's multi-attribute MSB matching algorithm, and not blind detection.
"""
import hashlib
import hmac
import numpy as np


def seed(key, context):
    return int.from_bytes(hmac.new(key, context.encode(), hashlib.sha256).digest()[:4], 'big')


def schedule(size, nw, key, context, k=500):
    if not (0 < nw <= size and k > 0 and k % 2 == 0):
        raise ValueError('Invalid key-cell count or partition count')
    rng = np.random.RandomState(seed(key, context))
    seeds = rng.randint(0, 2**32 - 1, size=nw)
    indices = rng.choice(size, size=nw, replace=False)
    return indices, seeds


def partition(s, p, k):
    rng = np.random.RandomState(int(s))
    order = rng.permutation(k)
    edges = np.linspace(-p, p, k+1)
    return rng, order[:k//2], edges


def embed(original, p, nw, key, context, k=500):
    if not np.isfinite(original).all() or not np.isfinite(p) or p <= 0:
        raise ValueError('Finite host and positive finite p required')
    result = np.array(original, dtype=np.float64, order='C', copy=True)
    indices, seeds = schedule(result.size, nw, key, context, k)
    flat = result.reshape(-1)
    for idx, s in zip(indices, seeds):
        rng, green, edges = partition(s, p, k)
        # Same sampling sequence as author watermark_synthetic.py.
        values = [rng.uniform(edges[j], np.nextafter(edges[j+1], edges[j])) for j in green]
        flat[idx] += rng.choice(values)
    return result


def detect(original, suspect, p, nw, key, context, k=500, threshold=4.0):
    if original.shape != suspect.shape or p <= 0:
        raise ValueError('Aligned, equal-size Original and suspect required')
    indices, seeds = schedule(original.size, nw, key, context, k)
    diffs = np.asarray(suspect).reshape(-1)[indices] - np.asarray(original).reshape(-1)[indices]
    ng = 0
    for delta, s in zip(diffs, seeds):
        _, green, edges = partition(s, p, k)
        # Half-open bins avoid counting a shared endpoint twice; include +p.
        j = min(int(np.searchsorted(edges, delta, side='right')-1), k-1)
        ng += bool(np.isfinite(delta) and -p <= delta <= p and j in green)
    z = float(2*(ng-.5*nw)/np.sqrt(nw))
    return dict(green_count=ng, key_cells=nw, z=z, threshold=threshold,
                accepted=bool(z >= threshold), native_1_96_accepted=bool(z >= 1.96))
