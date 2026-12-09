"""Small exact reference solver and elementary repetition-decoder cost.

These are diagnostic/known-coding controls, not a proposed novel watermark.
"""
import itertools
import numpy as np


def majority_target(original_bits, frame_bits, repetition=3):
    """Closest parity word decoding to the given frame; stable group-index ties."""
    original_bits = np.asarray(original_bits, dtype=np.uint8)
    frame_bits = np.asarray(frame_bits, dtype=np.uint8)
    if repetition % 2 != 1 or original_bits.size != frame_bits.size * repetition:
        raise ValueError('An odd repetition and matching binary vectors are required')
    if not np.isin(original_bits, [0, 1]).all() or not np.isin(frame_bits, [0, 1]).all():
        raise ValueError('Not binary')
    target = original_bits.copy().reshape(-1, repetition)
    correct = (target == frame_bits[:, None]).sum(axis=1)
    required = np.maximum(repetition // 2 + 1 - correct, 0)
    for i, count in enumerate(required):
        ids = np.flatnonzero(target[i] != frame_bits[i])[:count]
        target[i, ids] = frame_bits[i]
    return target.ravel(), int(required.sum())


def assignments(size):
    return np.array(list(itertools.product((-1, 0, 1), repeat=size)), dtype=np.int8)


def syndromes(edits, groups):
    groups = np.asarray(groups)
    out = np.zeros(len(edits), dtype=np.int64)
    for bit in range(int(groups.max()) + 1):
        out |= ((np.count_nonzero(edits[:, groups == bit], axis=1) % 2) << bit)
    return out


def masks(edits, allowed, window_matrix, lower_ticks, upper_ticks):
    """Integer interval constraints, already converted from fixed float references."""
    point = np.all((edits == 0) | np.where(edits < 0, allowed[0], allowed[1]), axis=1)
    changes = edits.astype(np.int64) @ window_matrix.T
    window = np.all((changes >= lower_ticks) & (changes <= upper_ticks), axis=1)
    return point, point & window


def profiles(edits, groups, feasible):
    synd = syndromes(edits, groups)
    size = 1 << (int(np.max(groups)) + 1)
    costs = np.full(size, len(groups) + 1, dtype=np.int64)
    choices = np.full(size, -1, dtype=np.int64)
    counts = np.count_nonzero(edits, axis=1)
    for i in np.flatnonzero(feasible):
        s = synd[i]
        if counts[i] < costs[s]:
            costs[s], choices[s] = counts[i], i
    return costs, choices


def greedy(target, groups, allowed, window_matrix, lower, upper,
           reverse=False, plus_first=False, retry=True):
    """Try both signs; retry rejected positions, never undo accepted positions."""
    d = np.zeros(len(groups), np.int8)
    remaining = target
    current = np.zeros(len(lower), np.int64)
    order = range(len(groups)-1, -1, -1) if reverse else range(len(groups))
    directions = (1, -1) if plus_first else (-1, 1)
    passes = 0
    while remaining:
        progress = False
        passes += 1
        for i in order:
            bit = 1 << int(groups[i])
            if not remaining & bit or d[i]:
                continue
            for sign in directions:
                if not allowed[int(sign > 0), i]:
                    continue
                trial = current + sign * window_matrix[:, i]
                if np.all((trial >= lower) & (trial <= upper)):
                    d[i] = sign
                    current = trial
                    remaining ^= bit
                    progress = True
                    break
        if not retry or not progress:
            break
    return (None if remaining else d), passes


def xor_min_convolution(first, second):
    """Exact composition when science constraints factor across disjoint cells.

    Exponential in syndrome size; this is not a scalable 240-bit algorithm.
    """
    if len(first) != len(second) or len(first) & (len(first)-1):
        raise ValueError('Equal power-of-two syndrome tables required')
    return np.array([min(first[t] + second[s ^ t] for t in range(len(first)))
                     for s in range(len(first))])
