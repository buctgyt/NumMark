"""Ren et al., TKDE 2024, DOI 10.1109/TKDE.2023.3324932.

Equations 14, 21--25 and Algorithms 1--6. This is new code, not author code.
Native embedding uses actual X/Y attributes from the same tuple. No LSB proxy,
external clipping, additional ECC or CRC. Unspecified choices are explicit.
"""
from dataclasses import dataclass, asdict
from fractions import Fraction
import hashlib
import math
import numpy as np
from .paper_ga_v1 import minimize


class UndefinedBinarySymbol(ValueError):
    """The paper's binary-string index selects the unhandled radix point."""


@dataclass(frozen=True)
class Config:
    bits_per_group: int = 3
    selection_divisor: int = 1
    sigma_r: float = .01
    decimal_places: int = 4
    population: int = 80
    generations: int = 200
    seed: int = 20261115
    sampling_limit: int = 10000
    # literal: exactly retain the radix point shown by the source example.
    # digits_only: explicitly named completion, NOT a literal paper definition.
    binary_mode: str = 'literal'

    def __post_init__(self):
        if self.bits_per_group < 1 or self.selection_divisor < 1:
            raise ValueError('positive group length and selection divisor required')
        if not np.isfinite(self.sigma_r) or self.sigma_r <= 0:
            raise ValueError('positive finite sigma_r required')
        if self.decimal_places < 0 or self.sampling_limit < 1:
            raise ValueError('invalid precision or rejection-sampling limit')
        if self.binary_mode not in ('literal', 'digits_only'):
            raise ValueError('unknown binary mode')


def binary_string(value, mode='literal'):
    """Exact finite binary expansion; source example 19.1875 -> 10011.0011.

    Floating values mean their stored IEEE value, not an invented decimal-grid
    parity. Negative values have no specified sign rule in the source.
    """
    number = Fraction(value)
    if number < 0:
        raise ValueError('paper does not define negative-value binary representation')
    denominator = number.denominator
    if denominator & (denominator - 1):
        raise ValueError('nonterminating binary fraction needs an explicit precision rule')
    integer, remainder = divmod(number.numerator, denominator)
    result = format(integer, 'b')
    if remainder:
        length = denominator.bit_length() - 1
        result += '.' + format(remainder, f'0{length}b')
    if mode == 'digits_only':
        return result.replace('.', '')
    if mode != 'literal':
        raise ValueError('unknown binary mode')
    return result


def _pk(pk):
    if isinstance(pk, (bool, np.bool_)) or int(pk) != pk:
        raise ValueError('numeric integer primary keys required')
    return int(pk)


def _pk_token(pk, divisor=1):
    ratio = Fraction(_pk(pk), divisor)
    # Algorithm 1 division is rational, not truncating integer division.
    return (str(ratio.numerator) if ratio.denominator == 1 else
            f'{ratio.numerator}/{ratio.denominator}').encode('ascii')


def potential(value, key, primary_key, length, mode='literal'):
    representation = binary_string(value, mode)
    bits = []
    for j in range(length):
        digest = hashlib.sha256(key + _pk_token(primary_key, j + 1)).digest()
        symbol = representation[int.from_bytes(digest, 'big') % len(representation)]
        if symbol not in '01':
            raise UndefinedBinarySymbol('Algorithm 1 selected radix point; paper gives no bit rule')
        bits.append(int(symbol))
    return np.asarray(bits, dtype=np.int8)


def grouping(primary_keys, key, message_length, config):
    groups = math.ceil(message_length / config.bits_per_group)
    if message_length < 1:
        raise ValueError('empty watermark')
    result = []
    for pk in primary_keys:
        inner = hashlib.sha256(key + _pk_token(pk)).digest()
        h = int.from_bytes(hashlib.sha256(key + inner).digest(), 'big')
        result.append(h % groups if h % config.selection_divisor == 0 else -1)
    return np.asarray(result, dtype=int)


def coefficients(x, y, sigma_r):
    """Eq. 21 with population moments, algebraically stable residual variance."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError('two aligned attributes required')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or sigma_r <= 0:
        raise ValueError('finite inputs and positive noise standard deviation required')
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    cov = float(np.mean((x - mx) * (y - my)))
    if vx <= 0 or vy <= 0:
        raise ValueError('constant attribute has no Eq. 21 solution')
    residual = vx - cov * cov / vy
    if residual <= np.finfo(float).eps * vx * 16:
        raise ValueError('perfectly correlated attributes have no Eq. 21 solution')
    vr = float(sigma_r) ** 2
    if vr > 4 * residual:
        raise ValueError('sigma_r violates nonnegative Gaussian residual variance')
    kx = -vr / (2 * residual)
    ky = -kx * cov / vy
    k1 = math.sqrt(max(0., vr - vr * vr / (4 * residual)))
    return dict(kx=kx, ky=ky, k1=k1, k2=-kx * mx - ky * my,
                mean_x=mx, mean_y=my, var_x=vx, var_y=vy, cov_xy=cov)


def _inputs(x, y, primary_keys):
    x, y = np.asarray(x, float), np.asarray(y, float)
    pks = [_pk(p) for p in primary_keys]
    if x.ndim != 1 or x.shape != y.shape or len(pks) != len(x):
        raise ValueError('unaligned relation')
    if len(set(pks)) != len(pks):
        raise ValueError('duplicate primary keys')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite attributes')
    return x, y, pks


def _message(bits):
    bits = np.asarray(bits)
    if bits.ndim != 1 or not len(bits) or not np.isin(bits, [0, 1]).all():
        raise ValueError('nonempty binary message required')
    return bits.astype(np.int8)


def fitness(x, primary_keys, message, key, config):
    """Eq. 25: mean of group good-number ratios, not tuple-weighted accuracy."""
    message = _message(message)
    group = grouping(primary_keys, key, len(message), config)
    ratios = []
    for g in range(math.ceil(len(message) / config.bits_per_group)):
        indices = np.flatnonzero(group == g)
        target = message[g * config.bits_per_group:(g + 1) * config.bits_per_group]
        good = sum(np.array_equal(potential(x[i], key, primary_keys[i], len(target),
                                           config.binary_mode), target) for i in indices)
        ratios.append(good / len(indices) if len(indices) else 0.)
    return float(np.mean(ratios))


def optimize_key(x, primary_keys, message, config):
    rng = np.random.default_rng(config.seed)
    initial = rng.integers(0, 2, (config.population, 256), dtype=np.uint8)

    def objective(chromosome):
        key = np.packbits(chromosome).tobytes()
        return -fitness(x, primary_keys, message, key, config)

    def mutate(child):
        child ^= (rng.random(len(child)) < 1 / len(child)).astype(np.uint8)
        return child

    best, diagnostic = minimize(initial, objective, rng, config.generations, mutate)
    return np.packbits(best).tobytes(), diagnostic


def embed(x, y, primary_keys, message, config=Config(), *, key=None):
    x, y, pks = _inputs(x, y, primary_keys)
    message = _message(message)
    c = coefficients(x, y, config.sigma_r)
    if not np.array_equal(x, np.round(x, config.decimal_places)):
        raise ValueError('X precision differs from registered decimal_places')
    # No secretly corrected negative/sign or radix-point policy.
    for value in x:
        binary_string(value, config.binary_mode)
    ga = None
    if key is None:
        key, ga = optimize_key(x, pks, message, config)
    if not isinstance(key, bytes) or not key:
        raise ValueError('nonempty byte key required')
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
    group = grouping(pks, key, len(message), config)
    out = x.copy()
    failed, attempts, unchanged_good = [], {}, 0
    for i in np.argsort(pks):
        g = group[i]
        if g < 0:
            continue
        target = message[g * config.bits_per_group:(g + 1) * config.bits_per_group]
        if np.array_equal(potential(x[i], key, pks[i], len(target), config.binary_mode), target):
            unchanged_good += 1
            continue
        for attempt in range(1, config.sampling_limit + 1):
            # Every proposal is based on the original tuple, not a random walk.
            noise = c['kx'] * x[i] + c['ky'] * y[i] + c['k1'] * rng.normal() + c['k2']
            candidate = float(np.round(x[i] + noise, config.decimal_places))
            if candidate < 0:
                raise ValueError('Gaussian proposal reached negative value; sign rule unspecified')
            if np.array_equal(potential(candidate, key, pks[i], len(target),
                                        config.binary_mode), target):
                out[i] = candidate
                break
        else:
            failed.append(pks[i])
        attempts[str(pks[i])] = attempt
    side = dict(config=asdict(config), message_length=len(message),
                # Key is native receiver information; no original X or message here.
                key_hex=key.hex())
    diagnostic = dict(coefficients=c, ga=ga, failed_primary_keys=failed,
                      proposal_counts=attempts, unchanged_good=unchanged_good,
                      selected_tuples=int(np.sum(group >= 0)),
                      complete=not failed, changed_tuples=int(np.sum(out != x)))
    return out, side, diagnostic


def extract(x, primary_keys, side):
    """Algorithms 4--6. Does not receive original values or expected watermark."""
    config = Config(**side['config'])
    x, _, pks = _inputs(x, x, primary_keys)
    key = bytes.fromhex(side['key_hex'])
    length = int(side['message_length'])
    group = grouping(pks, key, length, config)
    votes = np.zeros((length, 2), dtype=int)
    for i in np.argsort(pks):
        g = group[i]
        if g < 0:
            continue
        start = g * config.bits_per_group
        n = min(config.bits_per_group, length - start)
        found = potential(x[i], key, pks[i], n, config.binary_mode)
        for j, bit in enumerate(found):
            votes[start + j, bit] += 1
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2]))
    bits = np.array([int(np.argmax(v)) if v[0] != v[1] else int(rng.integers(0, 2))
                     for v in votes], dtype=np.int8)
    return dict(bits=bits.tolist(), votes=votes.tolist(),
                tied_positions=np.flatnonzero(votes[:, 0] == votes[:, 1]).tolist())
