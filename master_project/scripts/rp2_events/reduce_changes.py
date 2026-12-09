"""Shared integer edit selection with optional scientific constraints.

Maximizes useful detector gain per one-tick modification greedily until each
bit reaches a specified margin. It is deliberately shared by the simple local
constraint control and the coupled-window prototype, not reserved for the latter.
"""
import numpy as np


def select_edits(original_codes, bit_ids, original_scores, candidate_scores,
                 allowed, signs, target_scores, accept_edit=None, effects=None):
    """Small reusable optimization kernel, independent of scientific calculations.

Arrays are cell-major flattened. candidate_scores/allowed are [2,N] for -1,+1.
The callback checks/commits a task-feasible edit. Each coordinate changes once.
Returns integer codes and an explicit unmet-target list rather than silently
declaring an incomplete message feasible.
"""
    original_codes = np.asarray(original_codes)
    nbits = len(signs)
    if candidate_scores.shape != (2, len(original_codes)) or allowed.shape != candidate_scores.shape:
        raise ValueError("Expected two candidate edits per coordinate")
    if original_codes.dtype.kind not in "iu" or bit_ids.shape != original_codes.shape:
        raise ValueError("Invalid integer carrier or bit map")
    counts = np.bincount(bit_ids, minlength=nbits)
    if np.any(counts == 0) or not np.isfinite(target_scores).all():
        raise ValueError("Missing bit carriers or invalid target")
    signed = original_scores*signs[bit_ids]
    sums = np.bincount(bit_ids, weights=signed, minlength=nbits)
    targets = target_scores*counts + 1e-10  # tiny positive numeric guard, not a tuned margin
    gains = (candidate_scores-original_scores[None, :])*signs[bit_ids][None, :]
    directions, ids = np.nonzero(allowed & (gains > 1e-12))
    improvements = gains[directions, ids]
    order = np.lexsort((directions, ids, -improvements))
    out = original_codes.astype(np.int64).copy()
    used = np.zeros(len(out), bool)
    rejected = 0
    for k in order:
        i, d = int(ids[k]), int(directions[k])
        bit = bit_ids[i]
        if used[i] or sums[bit] >= targets[bit]:
            continue
        if accept_edit is not None and not accept_edit(i, d, effects[d, i]):
            rejected += 1
            continue
        out[i] += -1 if d == 0 else 1
        used[i] = True
        sums[bit] += improvements[k]
    if np.any((out < -32768) | (out > 32767)):
        raise ValueError("Integer overflow")
    return out.astype(np.int16), dict(changed=int(used.sum()), task_rejections=rejected,
         eligible_directed_choices=len(order), unmet_bits=np.flatnonzero(sums < targets).tolist(),
         achieved_signed_scores=(sums/counts).tolist(), target_signed_scores=target_scores.tolist(),
         optimality_claim=False)


def reduce(constraints, selected, maps, signs, target_scores, strength, mode, lattice_scores):
    if mode not in ("local", "window"):
        raise ValueError("Unknown strategy")
    selected = np.asarray(selected, bool)
    days = np.flatnonzero(selected)
    if not len(days) or not np.all(np.diff(days) == 1):
        raise ValueError("A continuous publication block is required")
    codes = np.ascontiguousarray(constraints.original[selected].T)
    bit_ids, aux = maps
    dither = 2*strength*aux
    original_scores = lattice_scores(codes.ravel().astype(float)*constraints.scale, strength, dither)
    scores, allowed, effects = [], [], []
    for delta in (-1, 1):
        proposal = constraints.original.copy()
        proposal[selected] = (proposal[selected].astype(np.int64)+delta).astype(np.int16)
        ok, effect = constraints.point_allowed(proposal)
        if mode == "local" and "dhw" in constraints.tasks:
            ok[:, constraints.tropical] &= (abs(effect) <= constraints.local_budget)[:, constraints.tropical]
        scores.append(lattice_scores((codes.ravel().astype(float)+delta)*constraints.scale, strength, dither))
        allowed.append(np.ascontiguousarray(ok[selected].T).ravel())
        effects.append(np.ascontiguousarray(effect[selected].T).ravel())
    current = constraints.sums.copy()

    def commit(i, direction, effect):
        cell, local_day = divmod(i, len(days))
        if mode != "window" or "dhw" not in constraints.tasks or not constraints.tropical[cell] or effect == 0:
            return True
        day = int(days[local_day])
        a, z = max(83, day), min(len(current), day+84)
        new = current[a:z, cell]+effect
        low = constraints.lower[a:z, cell]
        good = ((new >= low+np.where(low == 0, -constraints.guard, constraints.guard)) &
                (new < constraints.upper[a:z, cell]-constraints.guard)).all()
        if good:
            current[a:z, cell] = new
        return bool(good)

    output, log = select_edits(codes.ravel(), bit_ids, original_scores, np.array(scores), np.array(allowed),
                              signs, target_scores, commit, np.array(effects))
    return output.reshape(codes.shape).T, log
