"""Exact geometry for the frozen dictionary on a new time support (no SST).

Sparse carriers permit CPU evaluation of D.T D without a dense N*M*480
dictionary. This computes geometry, not new task directions or fitted weights.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def exact_dictionary_gram(op, progress=False):
    n, p, bits = op.n_points, op.n_pairs, op.coded_signs.size
    q, k = op.Q_tau.shape[1], op.Q_s.shape[1]
    c = np.empty((n, q, bits), dtype=np.float64)
    s = np.empty((p, k, 2 * bits), dtype=np.float64)
    gram0 = np.zeros((2 * bits, 2 * bits), dtype=np.float64)
    sensor_mask = np.zeros(n, dtype=bool)
    sensor_mask[op.sensor_indices] = True
    for bit in range(bits):
        lo, hi = map(int, op.carrier_offsets[bit:bit + 2])
        ix = op.carrier_indices[lo:hi].astype(np.int64)
        weights = op.carrier_signs[lo:hi].astype(np.float64) * op.coded_signs[bit]
        raw = sparse.coo_matrix((weights, (ix // p, ix % p)), shape=(n, p)).tocsr()
        c[:, :, bit] = raw @ op.Q_tau
        s[:, :, bit] = raw.T @ op.Q_s
        s[:, :, bits + bit] = raw[op.sensor_indices].T @ op.Q_s[op.sensor_indices]
        count = int(sensor_mask[ix // p].sum())
        gram0[bit, bit] = hi - lo
        gram0[bits + bit, bits + bit] = count
        gram0[bit, bits + bit] = gram0[bits + bit, bit] = count
        if progress and (bit + 1) % 40 == 0:
            print(f"geometry coordinates {bit + 1}/{bits}", flush=True)
    cc = c.reshape(n * q, bits)
    cs = c[op.sensor_indices].reshape(-1, bits)
    ss = cs.T @ cs
    gt = np.block([[cc.T @ cc, ss], [ss, ss]])
    del c, cc, cs
    spatial = s.reshape(p * k, 2 * bits)
    gs = spatial.T @ spatial
    both = np.einsum("pkd,pq->qkd", s, op.Q_tau, optimize=True).reshape(q * k, 2 * bits)
    result = gram0 - gt - gs + both.T @ both
    return (result + result.T) / 2
