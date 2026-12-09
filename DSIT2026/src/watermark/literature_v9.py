"""Disclosed numerical adaptations of TAB-DRW and SDHSW.

TAB-DRW source: author commit 83411ffa5fdbde2a1be1ed071a2b722a5e20028a.
SDHSW source: DOI 10.1007/s10791-026-09981-3, section 3.
Neither is an exact replication of the papers' experimental pipelines.
Detectors accept candidates, keys and public metadata, never the expected claim.
"""
import hashlib
import math
import numpy as np
from scipy.stats import yeojohnson


def seed(key, label):
    return int.from_bytes(hashlib.sha256(key + label.encode()).digest()[:8], 'big')


def power_fit(x):
    z = np.empty_like(x, dtype=float)
    params = []
    for j in range(x.shape[1]):
        v = x[:, j]
        if np.ptp(v) == 0:
            z[:, j] = 0
            params.append((1., float(v[0]), 1.))
        else:
            a, lam = yeojohnson(v)
            mu, sd = float(a.mean()), float(a.std())
            z[:, j] = (a-mu)/sd
            params.append((float(lam), mu, sd))
    return z, params


def power_inverse(z, params):
    out = np.empty_like(z)
    for j, (lam, mu, sd) in enumerate(params):
        a = z[:, j]*sd+mu
        pos = a >= 0
        out[pos, j] = np.expm1(a[pos]) if lam == 0 else np.maximum(lam*a[pos]+1, 1e-12)**(1/lam)-1
        out[~pos, j] = -np.expm1(-a[~pos]) if lam == 2 else 1-np.maximum(1-(2-lam)*a[~pos], 1e-12)**(1/(2-lam))
    return out


def spectral_pattern(z, key):
    """Author rank/shift paired bits; numeric-only columns and effective key.

    Fixes the public helper's empty-category sampling error and ignored seed.
    Block length <=52 avoids its overflowing integer-shift implementation.
    No arbitrary payload is claimed; these are keyed presence signatures.
    """
    n, d = z.shape
    m = (d-1)//2
    rng = np.random.default_rng(seed(key, 'TABDRW/pattern'))
    cols = np.r_[0, rng.choice(np.arange(1, d), d//2, replace=False)]
    values = z[:, cols].sum(axis=1)
    # Stable tie handling is explicit; host identity/order must be retained.
    rank = np.argsort(np.argsort(values, kind='stable'), kind='stable') / max(n-1, 1)
    upper = math.ceil(m/2)
    shift = int(rng.integers(1, 2**upper+1))
    v = rank+shift/(2**upper)
    v = np.where(v > 1, v-1, v)
    out = np.empty((n, m), np.int8)
    for j in range(1, upper+1):
        a = (2**j)*v
        a = np.where((a == np.floor(a)) & (a != 0), a-1, a)
        first = np.isin(a.astype(np.int64) % 4, [0, 3]).astype(np.int8)
        out[:, 2*j-2] = first
        if 2*j-1 < m:
            out[:, 2*j-1] = 1-first
    return out


def spectral_transform(x, pattern, fraction, attenuation):
    """Rank small imaginary coefficients, flip sign, preserve conjugate pairs."""
    z, params = power_fit(x)
    f = np.fft.fft(z, axis=1)
    m = pattern.shape[1]
    v = f[:, 1:m+1].imag
    ranks = np.argsort(np.argsort(abs(v), axis=1), axis=1)
    scores = ranks/max(m-1, 1)
    change = ((v > 0) != pattern.astype(bool)) & (v != 0) & (scores < fraction)
    newimag = np.where(change, -attenuation*v, v)
    f[:, 1:m+1] = f[:, 1:m+1].real+1j*newimag
    for j in range(1, m+1):
        f[:, -j] = np.conjugate(f[:, j])
    out = power_inverse(np.fft.ifft(f, axis=1).real, params)
    # Original author method includes this clipping; not an evaluator repair.
    out = np.clip(out, x.min(axis=0), x.max(axis=0))
    return out, int(change.sum())


def tabdrw_embed(x, key, fraction=.1, attenuation=.1):
    out = x.copy()
    changed = 0
    for start in range(0, x.shape[1]-51, 52):
        a = x[:, start:start+52]
        k = hashlib.sha256(key+str(start).encode()).digest()
        pattern = spectral_pattern(power_fit(a)[0], k)
        out[:, start:start+52], n = spectral_transform(a, pattern, fraction, attenuation)
        changed += n
    return out, dict(block_length=52, unmodified_tail=x.shape[1] % 52,
                     selected_spectral_coefficients=changed, information_bits=0)


def tabdrw_prepare(x):
    prepared = []
    for start in range(0, x.shape[1]-51, 52):
        z = power_fit(x[:, start:start+52])[0]
        prepared.append((start, z, np.fft.fft(z, axis=1).imag))
    return prepared


def tabdrw_score(prepared, key):
    hits = total = 0
    for start, z, imag in prepared:
        k = hashlib.sha256(key+str(start).encode()).digest()
        pattern = spectral_pattern(z, k)
        v = imag[:, 1:pattern.shape[1]+1]
        hits += np.count_nonzero((v != 0) & ((v > 0) == pattern))
        total += v.size
    if not total:
        raise ValueError('TAB-DRW needs at least 52 ordered attributes')
    return dict(score=float(hits/total), samples=total)


def logistic_order(n, key):
    rng = np.random.default_rng(seed(key, 'SDHSW/logistic'))
    x = float(rng.uniform(.1, .9))
    mu = float(rng.uniform(3.99, 3.9999))
    a = np.empty(n)
    for i in range(n+128):
        x = mu*x*(1-x)
        if i >= 128:
            a[i-128] = x
    return np.argsort(a, kind='stable')


def square_errors(q, column, layer):
    # Main diagonal is layer 0; anti-diagonal layer 1. Both dimensions even.
    rows = np.arange(q.shape[0])
    rows = rows[(rows+column) % 2 == layer]
    other_rows = rows ^ 1
    pred = (q[other_rows, column]+q[rows, column ^ 1])//2
    return rows, q[rows, column]-pred


def sdhsw_embed(q, key, bits, groups=16, frequency=2):
    """Integer SST table, two-layer square prediction and gap-only bin shifts.

    Rows are cells, columns are consecutive times, pKey is persistent row+1.
    Select the column with most eligible bins per layer/group. Repeat the
    fixed message across carriers; do not count repeated bits as capacity.
    """
    if len(bits) % 2:
        raise ValueError('Even message length required')
    rows = q.shape[0]//2*2
    cols = q.shape[1]//2*2
    order = logistic_order(rows, key)
    z = q[order, :cols].astype(np.int64).copy()
    pk = order+1
    boundaries = np.linspace(0, rows//2, groups+1, dtype=int)*2
    layers = []
    cursor = 0
    covered = set()
    for layer in (0, 1):
        records = []
        for g in range(groups):
            a, b = map(int, boundaries[g:g+2])
            table = z[a:b]
            if b-a < 4:
                continue
            best = None
            for column in range(cols):
                r, e = square_errors(table, column, layer)
                v = abs(e)
                if not len(v):
                    continue
                counts = np.bincount(v, minlength=int(v.max())+2)
                peaks = np.flatnonzero((counts[:-1] >= frequency) & (counts[1:] == 0))
                peaks = [int(p) for p in peaks if len(np.unique(pk[a+r[v == p]] % 2)) == 2]
                if best is None or len(peaks) > len(best[1]):
                    best = (column, peaks)
            column, peaks = best
            if not peaks:
                continue
            r, e = square_errors(table, column, layer)
            for peak in peaks:
                ids = (cursor % len(bits), (cursor+1) % len(bits))
                cursor += 2
                for parity, bitid in zip((1, 0), ids):
                    use = (abs(e) == peak) & (pk[a+r] % 2 == parity)
                    move = use & (int(bits[bitid]) == (0 if parity else 1))
                    table[r[move], column] += np.where(e[move] >= 0, 1, -1)
                    covered.add(bitid)
                records.append(dict(start=a, stop=b, column=column, peak=peak, bits=list(ids)))
        layers.append(records)
    out = q.astype(np.int64).copy()
    out[order, :cols] = z
    side = dict(shape=list(q.shape), rows=rows, cols=cols, groups=groups,
                frequency=frequency, information_bits=len(bits), layers=layers)
    diag = dict(covered_bits=len(covered), repeated_bit_slots=cursor,
                changed_values=int(np.count_nonzero(out != q)),
                max_tick_change=int(abs(out-q).max()))
    return out, side, diag


def sdhsw_decode_restore(q, key, side):
    rows, cols = side['rows'], side['cols']
    order = logistic_order(rows, key)
    pk = order+1
    z = q[order, :cols].astype(np.int64).copy()
    votes = np.zeros((side['information_bits'], 2), int)
    for layer in (1, 0):
        # Restore each carrier against the same layer's unchanged predictors.
        for rec in side['layers'][layer]:
            a, b, col, peak = (rec[k] for k in ('start','stop','column','peak'))
            table = z[a:b]
            r, e = square_errors(table, col, layer)
            for parity, bitid in zip((1, 0), rec['bits']):
                eligible = (pk[a+r] % 2 == parity) & np.isin(abs(e), [peak, peak+1])
                shifted = abs(e) == peak+1
                decoded = np.where(shifted, 0 if parity else 1, 1 if parity else 0)
                for bit in (0, 1):
                    votes[bitid, bit] += np.count_nonzero(eligible & (decoded == bit))
                move = eligible & shifted
                table[r[move], col] -= np.where(e[move] >= 0, 1, -1)
    out = q.astype(np.int64).copy()
    out[order, :cols] = z
    bits = np.where(votes[:, 0] == votes[:, 1], -1, (votes[:, 1] > votes[:, 0]).astype(int))
    return bits, out, votes
