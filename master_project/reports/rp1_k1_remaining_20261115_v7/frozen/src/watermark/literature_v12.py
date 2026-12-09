"""NSHGW, ontology CH-QIM, medical CP, and bounded Sion development variants.

Source mechanisms and all OISST departures are documented in the v12 report.
Detectors have no expected-message argument. Medical eta/beta side information
is explicitly original-equivalent, not a blind or low-cost ownership proof.
"""
from __future__ import annotations
import numpy as np
from .literature_v11 import rng, votes_to_bits, selected_frames, sion_mark


def nshgw_parameters(values, predictor, lo, hi):
    e = values-predictor
    h = np.abs(e)
    counts = np.bincount(h)
    candidates = []
    for peak in np.flatnonzero(counts):
        # Do not merge positive/negative residuals at zero: reject that direction.
        for step in (-1, 1):
            gap = int(peak)+step
            if gap < 0 or (step == -1 and peak == 1):
                continue
            if gap < len(counts) and counts[gap]:
                continue
            marked = predictor+np.where(e < 0, -1, 1)*np.where(h == peak, gap, h)
            if np.any((marked < lo) | (marked > hi)):
                continue
            candidates.append((-int(counts[peak]), int(peak), step))
    if not candidates:
        return None
    _, peak, step = min(candidates)
    return dict(peak=peak, step=step)


def nshgw_embed(q, groups, bits):
    flat = q.ravel().astype(np.int64)
    lo, hi = int(flat.min()), int(flat.max())
    predictor = (lo+hi)//2
    out = flat.copy()
    params = {}
    for g, bit in enumerate(bits):
        ids = np.flatnonzero(groups == g)
        if not len(ids):
            continue
        param = nshgw_parameters(flat[ids], predictor, lo, hi)
        if param is None:
            continue
        e = flat[ids]-predictor
        h = np.abs(e)
        out[ids] = predictor+np.where(e < 0, -1, 1)*(h+(h == param['peak'])*param['step']*int(bit))
        params[str(g)] = param
    return out.reshape(q.shape), dict(predictor=predictor, params=params, original_range=[lo, hi]), dict(
        eligible_groups=len(params), rejected_groups=len(bits)-len(params),
        modified_values=int(np.count_nonzero(out != flat)),
        rule='one occupied bin adjacent to an empty nonnegative bin; no intermediate shifts',
        zero_collision='left peak=1 excluded before reading message; no original sign map required')


def nshgw_decode(q, groups, side, nbits, restore=False):
    x = q.ravel().astype(np.int64)
    votes = np.zeros((nbits, 2), int)
    out = x.copy()
    pred = side['predictor']
    for gs, par in side['params'].items():
        g = int(gs)
        ids = np.flatnonzero(groups == g)
        e = x[ids]-pred
        h = np.abs(e)
        peak, gap = par['peak'], par['peak']+par['step']
        votes[g] = [np.count_nonzero(h == peak), np.count_nonzero(h == gap)]
        out[ids] = pred+np.where(e < 0, -1, 1)*np.where(h == gap, peak, h)
    return out.reshape(q.shape) if restore else dict(bits=votes_to_bits(votes), votes=votes.tolist())


def intersect_intervals(a, b):
    """Intersection of unions of closed integer intervals, including empty sets."""
    intervals = sorted((max(l, u), min(r, v)) for l, r in a for u, v in b if max(l, u) <= min(r, v))
    merged = []
    for lo, hi in intervals:
        if merged and lo <= merged[-1][1]+1:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    return merged


def relation_bounds(q, references, budget_ticks, lo=-500, hi=4500):
    """Conjoin binary state relations with a bounded-value concept.

    Each reference is (real native-tick threshold, inclusive_high_state).
    For example MHW uses strict SST>threshold; hotspot uses SST>=MMM+1.
    This protects only those registered point states, not cumulative intensity.
    """
    lower = np.maximum(q-budget_ticks, lo)
    upper = np.minimum(q+budget_ticks, hi)
    for threshold, inclusive in references:
        first_high = np.ceil(threshold).astype(np.int64) if inclusive else np.floor(threshold).astype(np.int64)+1
        high = q >= first_high
        lower = np.where(high, np.maximum(lower, first_high), lower)
        upper = np.where(high, upper, np.minimum(upper, first_high-1))
    return lower, upper


def circular_mean(q, length=5001):
    z = np.exp(2j*np.pi*np.asarray(q)/length).mean()
    return float(np.angle(z)), float(abs(z))


def angle_difference(a, b):
    return np.angle(np.exp(1j*(a-b)))


def ontology_embed(q, groups, bits, lower, upper, p):
    flat = q.ravel().astype(np.int64)
    lower, upper = lower.ravel(), upper.ravel()
    out = flat.copy()
    length = p['circle_ticks']
    mu, magnitude = circular_mean(flat, length)
    alpha = 2*np.pi/length
    diagnostics = []
    for g, bit in enumerate(bits):
        ids = np.flatnonzero(groups == g)
        if not len(ids):
            diagnostics.append(dict(group=g, status='empty'))
            continue
        cur = flat[ids].copy()
        target = mu+(2*int(bit)-1)*p['rotation_ticks']*alpha
        epsilon = alpha/(2*len(ids))
        iterations = 0
        for iterations in range(p['max_iterations']):
            phase, module = circular_mean(cur, length)
            diff = float(angle_difference(target, phase))
            if abs(diff) < epsilon:
                break
            step = 1 if diff > 0 else -1
            # Source iterative +/- one native tick subject to semantic constraints.
            possible = np.flatnonzero((cur+step >= lower[ids]) & (cur+step <= upper[ids]))
            if not len(possible):
                break
            nmods = max(1, min(len(possible), int(round(abs(diff)/alpha*len(ids)))))
            trial = cur.copy()
            trial[possible[:nmods]] += step
            newdiff = abs(float(angle_difference(target, circular_mean(trial, length)[0])))
            if newdiff >= abs(diff):
                # Bounded line search handles circular curvature without violating constraints.
                accepted = False
                while nmods > 1:
                    nmods //= 2
                    trial = cur.copy(); trial[possible[:nmods]] += step
                    if abs(float(angle_difference(target, circular_mean(trial, length)[0]))) < abs(diff):
                        accepted = True; break
                if not accepted:
                    break
            cur = trial
        out[ids] = cur
        phase, _ = circular_mean(cur, length)
        diagnostics.append(dict(group=g, iterations=iterations+1,
            target_distance=float(abs(angle_difference(target, phase))),
            target_cell_met=bool((angle_difference(phase, mu) > 0) == bool(bit))))
    return out.reshape(q.shape), dict(mu=mu, circle_ticks=length), dict(
        groups=diagnostics, original_circular_magnitude=magnitude,
        empty_intersections=int(np.count_nonzero(lower > upper)),
        constraint_violations=int(np.count_nonzero((out < lower) | (out > upper))),
        relation_access='Original-derived states at embed only; detector receives global circular center, not labels')


def ontology_decode(q, groups, side, nbits):
    bits = []
    for g in range(nbits):
        values = q.ravel()[groups == g]
        if not len(values):
            bits.append(-1); continue
        phase, magnitude = circular_mean(values, side['circle_ticks'])
        delta = float(angle_difference(phase, side['mu']))
        bits.append(-1 if magnitude < 1e-12 or abs(delta) < 1e-12 else int(delta > 0))
    return dict(bits=bits)


def classification_potential(x, labels, edges):
    """Normalized empirical information gain, percent, with frozen discretization."""
    y = np.asarray(labels, int)
    probs = np.bincount(y, minlength=2)/len(y)
    entropy = -sum(v*np.log2(v) for v in probs if v > 0)
    gains = []
    for j in range(x.shape[1]):
        codes = np.searchsorted(edges[j], x[:, j], side='right')
        conditional = 0.
        for k in np.unique(codes):
            ids = codes == k
            pp = np.bincount(y[ids], minlength=2)/ids.sum()
            conditional += ids.mean()*(-sum(v*np.log2(v) for v in pp if v > 0))
        gains.append(max(0., entropy-conditional))
    gains = np.array(gains)
    return gains/gains.sum()*100 if gains.sum() > 1e-14 else np.zeros_like(gains)


def medical_maps(shape, key, p):
    rr, tt = selected_frames(shape, key, 30, p['max_frames'], 'MedicalCP/rows')
    bids = rng(key, 'MedicalCP/message-map').integers(0, p['information_bits'], len(rr))
    masks = rng(key, 'MedicalCP/whitening').integers(0, 2, len(rr))
    return rr, tt, bids, masks


def medical_embed(x, key, bits, p, fit, scale):
    rr, tt, bids, masks = medical_maps(x.shape, key, p)
    features = np.array(fit['selected_features'], int)
    beta = np.array(fit['beta'])[features]*p['beta_scale']
    rows = np.repeat(rr, len(features)); times = (tt[:, None]+features).ravel()
    bs = np.tile(beta, len(rr)); wanted = np.repeat(bits[bids]^masks, len(features))
    original = x[rows, times]
    # Affine map to strictly positive attributes; inverse disclosed and applied.
    eta = bs*(original+5.)
    marked = np.rint((original+(1-2*wanted)*eta)/scale)*scale
    lo = float(x.min()); hi = float(x.max())
    # Eligibility independent of requested bit, including both directions.
    eligible = (bs > 0) & (original-eta >= lo) & (original+eta <= hi) & (np.abs(marked-original) > 0)
    y = x.copy(); y[rows[eligible], times[eligible]] = marked[eligible]
    aux = dict(rows=rows[eligible], times=times[eligible], beta=bs[eligible], eta=eta[eligible],
        frame=np.repeat(np.arange(len(rr)), len(features))[eligible])
    return y, dict(offset_C=5., gamma=.9, original_equivalent=True), aux, dict(
        frames=len(rr), selected_features=features.tolist(), eligible_values=int(eligible.sum()),
        side_information='eta/beta-5 recovers original selected values; not blind',
        message_mapping='one masked message bit per temporal row; repeated across weak-CP features, not recursive whole-message insertion',
        beta_source='development-only PSO; test CP not used to retune')


def medical_decode(x, key, p, side, aux, restore=False, scale=.01):
    rows, times, beta, eta = [aux[n] for n in ('rows','times','beta','eta')]
    if restore:
        q = np.rint(x/scale).astype(np.int64)
        q[rows, times] = np.rint((eta/beta-side['offset_C'])/scale).astype(np.int64)
        return q
    _, _, bids, masks = medical_maps(x.shape, key, p)
    # The stored indices and eta are candidate-specific; key only controls the bit map.
    frame = aux['frame'].astype(int)
    difference = beta*(x[rows, times]+side['offset_C'])-eta
    tau = beta/side['gamma']
    decoded = np.where(difference <= 0, 1, np.where(difference <= tau, 0, -1))
    valid = decoded >= 0
    votes = np.zeros((p['information_bits'], 2), int)
    np.add.at(votes, (bids[frame[valid]], decoded[valid]^masks[frame[valid]]), 1)
    return dict(bits=votes_to_bits(votes), votes=votes.tolist(), erasure_values=int((~valid).sum()))


def sion_margin(candidates, bit, p):
    n = candidates.shape[-1]
    # A rank margin can improve even before the integer violator count changes.
    rank = int(np.floor(p['vtrue']*n)) if bit else max(0, int(np.ceil(p['vfalse']*n))-1)
    ordered = np.sort(candidates, axis=-1)[..., ::-1]
    threshold = candidates.mean(-1)+p['confidence']*candidates.std(-1)
    return ordered[..., rank]-threshold if bit else threshold-ordered[..., rank]


def sion_group_developed(group, bit, p, scale):
    original = np.rint(group/scale).astype(np.int64); cur = original.copy()
    bound = int(round(p['bound_C']/scale))
    lo = np.maximum(original-bound, int(np.ceil(p['valid_min_C']/scale)))
    hi = np.minimum(original+bound, int(np.floor(p['valid_max_C']/scale)))
    n = len(cur)
    for _ in range(p['search_iterations']):
        if int(sion_mark(cur, p)) == bit:
            return cur*scale, True
        candidates = np.repeat(cur[None], 4*n, axis=0)
        ids = np.arange(n)
        for k, target in enumerate((np.maximum(cur-1, lo), np.minimum(cur+1, hi), lo, hi)):
            candidates[k*n+ids, ids] = target
        score = sion_margin(candidates, bit, p)
        best = int(np.argmax(score))
        if score[best] <= sion_margin(cur, bit, p)+1e-12:
            break
        cur = candidates[best]
    return (cur*scale, True) if int(sion_mark(cur, p)) == bit else (group.copy(), False)


def sion_developed_embed(x, key, bits, p, scale):
    rr, tt = selected_frames(x.shape, key, p['group_length'], p['max_groups'], 'Sion/subsets')
    bids = rng(key, 'Sion/message-map').integers(0, len(bits), len(rr))
    masks = rng(key, 'Sion/development-whitening').integers(0, 2, len(rr))
    y = x.copy(); success = 0
    for row, start, bid, mask in zip(rr, tt, bids, masks):
        y[row, start:start+p['group_length']], ok = sion_group_developed(x[row, start:start+p['group_length']], int(bits[bid]^mask), p, scale)
        success += ok
    return y, {}, {}, dict(subsets=len(rr), successful_subsets=success, skipped_subsets=len(rr)-success,
        search='rank-margin coordinate search with 4*n candidates/iteration; rollback on failure',
        adaptation='key-whiten subset bits to avoid common Original-state bias; no success-location side map')


def sion_developed_decode(x, key, p):
    rr, tt = selected_frames(x.shape, key, p['group_length'], p['max_groups'], 'Sion/subsets')
    bids = rng(key, 'Sion/message-map').integers(0, p['information_bits'], len(rr))
    masks = rng(key, 'Sion/development-whitening').integers(0, 2, len(rr))
    marks = sion_mark(x[rr[:, None], tt[:, None]+np.arange(p['group_length'])], p)
    valid = marks >= 0
    votes = np.zeros((p['information_bits'], 2), int)
    np.add.at(votes, (bids[valid], marks[valid]^masks[valid]), 1)
    return dict(bits=votes_to_bits(votes), votes=votes.tolist(), invalid_subsets=int((~valid).sum()))
