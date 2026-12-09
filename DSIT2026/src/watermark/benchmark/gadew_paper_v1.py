"""Jawad & Khan 2013, DOI 10.1016/j.jss.2013.06.023.

Native INTEGER relation, key/PK-generated bits, genetic attribute-pair search,
DE and reversible detection. No externally supplied repeated 64-bit message.
No hidden insertion-success bitmap: the source's chromosome-only receiver
uses its bounds check, including the possible ambiguity of unmarked tuples.
"""
from dataclasses import dataclass, asdict
import hashlib
import numpy as np
from .paper_ga_v1 import minimize


@dataclass(frozen=True)
class Config:
    population: int = 10
    generations: int = 10
    selection_divisor: int = 1
    seed: int = 20261115
    capacity_weight: float = .5
    tuple_weight: float = .25
    attribute_weight: float = .25

    def __post_init__(self):
        weights = [self.capacity_weight, self.tuple_weight, self.attribute_weight]
        if min(weights) < 0 or not np.isfinite(weights).all() or not np.isclose(sum(weights), 1.):
            raise ValueError('fitness weights must be nonnegative and sum to one')
        if self.selection_divisor < 1:
            raise ValueError('positive selection divisor required')


def de_embed(x, y, bit):
    if bit not in (0, 1):
        raise ValueError('binary bit required')
    x, y = int(x), int(y)
    average = (x + y) // 2
    expanded = 2 * (x - y) + int(bit)
    return average + (expanded + 1) // 2, average - expanded // 2


def de_extract(xw, yw):
    xw, yw = int(xw), int(yw)
    average = (xw + yw) // 2
    expanded = xw - yw
    bit = expanded % 2
    difference = expanded // 2
    # Eq. 6's printed d' is inconsistent with its own worked example.
    # Restore with d=floor(d'/2), as the worked example explicitly does.
    return bit, average + (difference + 1) // 2, average - difference // 2


def mac(key, primary_key):
    token = str(int(primary_key)).encode('ascii')
    return hashlib.sha256(key + hashlib.sha256(token + key).digest()).digest()


def expected_bits(primary_keys, key):
    """Owner-side Eq. 7 reference. Never used to manufacture receiver output."""
    return np.array([mac(key, pk)[-1] & 1 for pk in primary_keys], dtype=np.int8)


def _relation(data, primary_keys, columns):
    data = np.asarray(data)
    if data.ndim != 2 or data.shape != (len(primary_keys), len(columns)):
        raise ValueError('unaligned relation')
    if len(set(columns)) != len(columns) or not all(isinstance(c, str) for c in columns):
        raise ValueError('unique named attributes required')
    if len(set(primary_keys)) != len(primary_keys):
        raise ValueError('duplicate primary key')
    if any(isinstance(pk, (bool, np.bool_)) or int(pk) != pk for pk in primary_keys):
        raise ValueError('integer primary keys required')
    if data.dtype.kind not in 'iu' or np.any(data > 2**50) or np.any(data < -(2**50)):
        raise ValueError('native GADEW requires bounded integer cells, not float quantization')
    row_order = np.argsort(primary_keys)
    col_order = np.argsort(columns)
    return (data[np.ix_(row_order, col_order)].astype(np.int64),
            np.asarray(primary_keys, dtype=np.int64)[row_order],
            [columns[i] for i in col_order], row_order, col_order)


def neighbor_means(data):
    """Eq. 10 four original same-column neighbors; available ones at boundaries."""
    means = np.empty(data.shape, float)
    if len(data) < 2:
        raise ValueError('at least two tuples needed for attribute-neighbor fitness')
    for i in range(len(data)):
        neighbors = [j for j in (i-2, i-1, i+1, i+2) if 0 <= j < len(data)]
        means[i] = data[neighbors].mean(axis=0)
    return means


def evaluate_pairs(data, selected_rows, pairs, bits, bounds, config, neighbors=None):
    """Eqs. 8--11: signed AwD, raw distortion, failed rows only count in CrC."""
    data = np.asarray(data)
    pairs, bits = np.asarray(pairs, int), np.asarray(bits, int)
    if pairs.shape != (len(selected_rows), 2) or len(bits) != len(selected_rows):
        raise ValueError('unaligned chromosome')
    if not np.isin(bits, [0, 1]).all():
        raise ValueError('binary message required')
    if np.any(pairs < 0) or np.any(pairs >= data.shape[1]) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('two distinct valid attribute genes required')
    neighbors = neighbor_means(data) if neighbors is None else neighbors
    changed = data.copy()
    success = []
    capacity_cost, tuple_cost, attribute_cost = 0, 0., 0.
    for row, (a, b), bit in zip(selected_rows, pairs, bits):
        x, y = int(data[row, a]), int(data[row, b])
        xw, yw = de_embed(x, y, int(bit))
        valid = bounds[a, 0] <= xw <= bounds[a, 1] and bounds[b, 0] <= yw <= bounds[b, 1]
        success.append(bool(valid))
        if not valid:
            capacity_cost += 1
            continue
        changed[row, a], changed[row, b] = xw, yw
        tuple_cost += abs(xw-x) + abs(yw-y)
        attribute_cost += (abs(neighbors[row, a]-xw) - abs(neighbors[row, a]-x)
                           + abs(neighbors[row, b]-yw) - abs(neighbors[row, b]-y))
    total = (config.capacity_weight * capacity_cost + config.tuple_weight * tuple_cost
             + config.attribute_weight * attribute_cost)
    return changed, dict(CrC=capacity_cost, TwD=tuple_cost, AwD=attribute_cost, TC=float(total),
                         inserted=success)


def embed(data, primary_keys, columns, bounds, key, config=Config(), *, mutable_columns=None):
    original = np.asarray(data)
    data, pks, names, row_order, col_order = _relation(data, primary_keys, columns)
    mutable_columns = names if mutable_columns is None else list(mutable_columns)
    if len(set(mutable_columns)) != len(mutable_columns) or not set(mutable_columns) <= set(names):
        raise ValueError('invalid mutable-column list')
    available = np.asarray([i for i, name in enumerate(names) if name in mutable_columns])
    if len(available) < 2:
        raise ValueError('at least two modifiable attributes required')
    intervals = np.asarray([bounds[name] for name in names], float)
    if intervals.shape != (len(names), 2) or not np.isfinite(intervals).all() or np.any(intervals[:, 0] > intervals[:, 1]):
        raise ValueError('finite ordered absolute attribute bounds required')
    if not isinstance(key, bytes) or not key:
        raise ValueError('nonempty byte key required')
    selected = np.array([i for i, pk in enumerate(pks)
                         if int.from_bytes(mac(key, pk), 'big') % config.selection_divisor == 0])
    if not len(selected):
        raise ValueError('no selected tuples')
    bits = expected_bits(pks[selected], key)
    rng = np.random.default_rng(config.seed)
    width = 2 * len(selected)

    def repair(chromosome):
        pairs = chromosome.reshape(-1, 2)
        for pair in pairs:
            if pair[0] == pair[1]:
                index = int(np.flatnonzero(available == pair[1])[0])
                pair[1] = available[(index + 1) % len(available)]
        return chromosome

    initial = np.array([repair(rng.choice(available, size=width)) for _ in range(config.population)])
    neighbors = neighbor_means(data)

    def objective(chromosome):
        return evaluate_pairs(data, selected, chromosome.reshape(-1, 2), bits,
                              intervals, config, neighbors)[1]['TC']

    def mutate(child):
        mask = rng.random(width) < 1 / width
        child[mask] = rng.choice(available, int(mask.sum()))
        return child

    chromosome, ga = minimize(initial, objective, rng, config.generations, mutate, repair)
    pairs = chromosome.reshape(-1, 2)
    changed, diag = evaluate_pairs(data, selected, pairs, bits, intervals, config, neighbors)
    out = original.copy()
    out[np.ix_(row_order, col_order)] = changed
    # The receiver gets only the best chromosome and structural registration.
    # Insertion mask is diagnostic ONLY, and deliberately absent from side.
    side = dict(version='GADEW-paper-v1', columns=names, bounds=intervals.tolist(),
                primary_keys=pks[selected].tolist(), chromosome=pairs.tolist(),
                receiver_rule='DE inverse followed by original-value bounds check')
    diag.update(ga=ga, config=asdict(config), information_bits=len(bits),
                modified_cells=int(np.sum(out != original)))
    return out, side, diag


def extract(data, primary_keys, columns, side):
    """Native receiver: no key-derived reference bits or original values read."""
    original = np.asarray(data)
    data, pks, names, row_order, col_order = _relation(data, primary_keys, columns)
    if names != side['columns']:
        raise ValueError('registered attribute set changed')
    bounds = np.asarray(side['bounds'], float)
    restored = data.copy()
    positions = {int(pk): i for i, pk in enumerate(pks)}
    bits, accepted = [], []
    for pk, pair in zip(side['primary_keys'], side['chromosome']):
        row = positions.get(pk)
        if row is None:
            bits.append(-1)
            accepted.append(False)
            continue
        a, b = pair
        bit, x, y = de_extract(data[row, a], data[row, b])
        valid = bounds[a, 0] <= x <= bounds[a, 1] and bounds[b, 0] <= y <= bounds[b, 1]
        accepted.append(bool(valid))
        bits.append(int(bit) if valid else -1)
        if valid:
            restored[row, a], restored[row, b] = x, y
    out = original.copy()
    out[np.ix_(row_order, col_order)] = restored
    return dict(bits=bits, restored=out, accepted=accepted)
