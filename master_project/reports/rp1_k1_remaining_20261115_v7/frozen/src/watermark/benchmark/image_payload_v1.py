"""Declared numerical profiles of three image-message database techniques.

An image is the 64-bit MESSAGE, never the protected data. Zhang/ATBaM are
survey-grounded experimental profiles pending their original algorithm text.
Gort follows the 2017 numeric flowchart and bit compensation, corroborated by
the author's 2020 thesis, sections 4.1.1 and 4.2.1. Hash serialization, signed
lattice encoding and public-ID mapping are explicit benchmark adaptations.
"""
import hashlib
import json
import numpy as np

ZHANG = 'Zhang2011-numeric-profile'
ATBAM = 'ATBaM-numeric-profile'
GORT = 'Gort2017-adapted'
NAMES = (ZHANG, ATBAM, GORT)


def digest(key, *parts):
    return hashlib.sha256(key + json.dumps(parts, separators=(',', ':'),
                                          ensure_ascii=False).encode()).digest()


def arnold(bits, inverse=False, rounds=5):
    """8x8 Arnold permutation; accepts erasure (-1) as well as binary values."""
    a = np.asarray(bits).reshape(8, 8).copy()
    row, col = np.indices((8, 8))
    rr, cc = ((2*row-col) % 8, (-row+col) % 8) if inverse else ((row+col) % 8, (row+2*col) % 8)
    for _ in range(rounds):
        b = np.empty_like(a); b[rr, cc] = a; a = b
    return a.ravel()


def compensate(value, bit, mark):
    """Nonnegative magnitude, zero-based bit. Preserve if mark already agrees."""
    if (value >> bit) & 1 == mark:
        return value
    lower = (1 << bit)-1
    return ((value & ~((1 << (bit+1))-1)) | (mark << bit) |
            (lower if mark == 0 else 0))


class ImageMessage:
    information_bits = 64

    def __init__(self, name, ids, *, fixed_column=0, budget=None, lower=None, upper=None,
                 gamma=1, attribute_fraction=1, lsb_range=3, msb_range=3):
        if name not in NAMES:
            raise ValueError(name)
        self.name, self.ids = name, np.asarray(ids).astype(str)
        if len(set(self.ids.tolist())) != len(self.ids):
            raise ValueError('Unique public record IDs required')
        self.budget, self.lower, self.upper = budget, lower, upper
        self.p = dict(gamma=gamma, attribute_fraction=attribute_fraction,
                      fixed_column=fixed_column, lsb_range=lsb_range,
                      msb_range=msb_range, message_shape=[8, 8], information_bits=64,
                      arnold_rounds=5 if name == ATBAM else 0)
        self.capability = dict(function='message', original_access=False, secret_key=True,
            identity=name+'/v1', row_identity='public stable sample IDs plus numeric array coordinates',
            source_status='author_mechanism_with_declared_adaptations' if name == GORT else 'survey_grounded_profile_original_algorithm_pending',
            counted_independent_baseline=name == GORT,
            adaptation='SHA256 JSON serialization; training-frozen integer lattice; 8x8 message; majority vote with explicit ties/erasures',
            task_informed=False, side_information='public configuration, encoding and IDs; no original values or message in decoder')
        self._cached = None

    def _array(self, x):
        a = np.asarray(x)
        if a.ndim != 2 or len(a) != len(self.ids) or not np.isfinite(a).all():
            raise ValueError('Finite aligned numerical matrix required')
        if np.max(abs(a), initial=0) >= 2**50 or not np.array_equal(a, np.rint(a)):
            raise ValueError('Exactly represented integer ticks below 2**50 required')
        return a.astype(np.int64)

    def positions(self, x, key):
        a = self._array(x); n, p = a.shape
        high_signature = None
        if self.name == GORT:
            magnitude = abs(a)
            lengths = np.where(magnitude > 0, np.floor(np.log2(np.maximum(magnitude, 1)))+1, 0).astype(np.int64)
            high = magnitude >> np.maximum(lengths-self.p['msb_range'], 0)
            high_signature = hashlib.sha256(lengths.tobytes()+high.tobytes()).digest()
        signature = (key, a.shape, high_signature)
        if self._cached is not None and self._cached[0] == signature:
            return self._cached[1]
        selected = []
        for i, rid in enumerate(self.ids):
            vpk = digest(key, 'record', str(rid))
            if int.from_bytes(vpk, 'big') % self.p['gamma']:
                continue
            if self.name in (ZHANG, ATBAM):
                k = int.from_bytes(digest(key, 'pixel', str(rid)), 'big') % 64
                j = (int.from_bytes(digest(key, 'attribute', str(rid)), 'big') % p
                     if self.name == ZHANG else self.p['fixed_column'])
                if not 0 <= j < p:
                    raise ValueError('Fixed attribute outside numerical schema')
                bit = 0 if self.name == ZHANG else k % self.p['lsb_range']
                selected.append((i, j, bit, k, 0))
                continue
            for j in range(p):
                value = abs(int(a[i, j])); length = value.bit_length()
                if length <= self.p['msb_range'] + self.p['lsb_range']:
                    continue
                # Attribute content from immutable MSBs; identical high values
                # may select the same pixel across columns (not silently fixed).
                avv = value >> (length-self.p['msb_range'])
                avh = digest(vpk, 'attribute-msb', avv)
                number = int.from_bytes(avh, 'big')
                if number % self.p['attribute_fraction']:
                    continue
                k = number % 64
                bit = int.from_bytes(digest(avh, 'low-bit'), 'big') % self.p['lsb_range']
                if 2*(bit+1) >= length:
                    continue
                high = int.from_bytes(digest(avh, 'high-bit'), 'big') % self.p['msb_range']
                mask = (value >> (length-1-high)) & 1
                selected.append((i, j, bit, k, mask))
        indices = np.array(selected, dtype=np.int64).reshape(-1, 5).T
        self._cached = (signature, indices)
        return indices

    def embed(self, x, key, payload):
        a = self._array(x); y = a.copy()
        bits = np.unpackbits(np.frombuffer(payload, np.uint8))
        if len(bits) != 64:
            raise ValueError('Exactly 64 message bits required')
        if self.name == ATBAM:
            bits = arnold(bits)
        ii, jj, bb, kk, masks = self.positions(a, key)
        committed = np.zeros(64, int); rejected = 0
        for i, j, bit, k, mask in zip(ii, jj, bb, kk, masks):
            v = int(a[i, j]); mark = int(bits[k]) ^ int(mask)
            if self.name == GORT:
                z = compensate(abs(v), int(bit), mark) * (-1 if v < 0 else 1)
                if ((self.budget is not None and abs(z-v) > self.budget[j]) or
                    (self.lower is not None and z < self.lower[j]) or
                    (self.upper is not None and z > self.upper[j])):
                    rejected += 1
                    continue
            else:
                z = (v & ~(1 << int(bit))) | (mark << int(bit))
            y[i, j] = z; committed[k] += 1
        return y.astype(float), {}, dict(selected_cells=len(ii), committed_cells=int(committed.sum()),
            rejected_by_constraints=rejected, votes_per_message_position=committed.tolist(),
            uncovered_message_positions=int((committed == 0).sum()),
            embedding_changed_cells=int(np.count_nonzero(y != a)))

    def detect(self, x, key, side, original=None):
        a = self._array(x)
        ii, jj, bb, kk, masks = self.positions(a, key)
        values = abs(a[ii, jj]) if self.name == GORT else a[ii, jj]
        observed = ((values >> bb) & 1) ^ masks
        votes = np.zeros((64, 2), np.int64)
        np.add.at(votes, (kk, observed), 1)
        bits = np.where(votes[:, 0] > votes[:, 1], 0, np.where(votes[:, 1] > votes[:, 0], 1, -1))
        counts = votes.sum(1)
        if self.name == ATBAM:
            bits, counts = arnold(bits, inverse=True), arnold(counts, inverse=True)
        return dict(bits=bits.tolist(), valid=True, votes_per_bit=counts.tolist(),
                    selected_cells=int(counts.sum()), tie_or_missing_bits=int((bits < 0).sum()))
