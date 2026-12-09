"""Original-algorithm numerical adaptations; source crosswalk in v2 report.

Zhang: algorithms 1/2 (1634/1635), numerical branch only.
ATBaM: Em/Ex (266/267). Native >= tie decision is retained separately from
the benchmark's common evidence score, which treats ties as erasures.
"""
import hashlib
import numpy as np
from .image_payload_v1 import arnold

ZHANG = 'Zhang2011-numeric-adapted'
ATBAM = 'ATBaM-adapted'
NAMES = (ZHANG, ATBAM)


def hash_parts(*parts):
    """Ordered, length-prefixed SHA256; encoding is an explicit adaptation."""
    h = hashlib.sha256()
    for part in parts:
        b = part if isinstance(part, bytes) else str(part).encode('utf-8')
        h.update(len(b).to_bytes(8, 'big')); h.update(b)
    return int.from_bytes(h.digest(), 'big')


class ImageMessage:
    information_bits = 64

    def __init__(self, name, ids, *, fixed_column=0, group_multiplier=2,
                 gamma=1, epsilon=None, min_digits=4, arnold_rounds=5):
        if name not in NAMES:
            raise ValueError(name)
        self.name, self.ids = name, np.asarray(ids).astype(str)
        if len(set(self.ids.tolist())) != len(self.ids):
            raise ValueError('Unique public record IDs required')
        epsilon = (1 if name == ZHANG else 3) if epsilon is None else epsilon
        if not (group_multiplier >= 1 and gamma >= 1 and 1 <= epsilon <= 16
                and 1 <= min_digits <= 15 and arnold_rounds >= 0):
            raise ValueError('Invalid grouping, bit-range or digit parameters')
        self.p = dict(fixed_column=fixed_column, group_multiplier=group_multiplier,
            gamma=gamma, epsilon=epsilon, min_decimal_tick_digits=min_digits,
            message_shape=[8, 8], information_bits=64, arnold_rounds=arnold_rounds)
        self.capability = dict(function='message', original_access=False, secret_key=True,
            identity=name+'/v2', counted_independent_baseline=True,
            source_status='original_algorithm_with_declared_numeric_adaptations',
            row_identity='public stable sample IDs plus numeric array coordinates',
            adaptation='ordered length-prefixed SHA256; frozen integer lattice; signed two-complement low bits; 8x8 binary message',
            task_informed=False,
            side_information='public parameters, encoding and IDs; no original values or message in decoder',
            eligibility=('absolute integer ticks >=10**(min_digits-1); decimal effective-digit convention is an adaptation'
                         if name == ZHANG else 'one fixed numerical attribute'),
            decoding='shared evidence bits erase ties; ATBaM paper_bits additionally retain native >= tie-to-one')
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
        signature = (key, a.shape)
        if self._cached is None or self._cached[0] != signature:
            rows, bits, groups = [], [], []
            for i, rid in enumerate(self.ids):
                if self.name == ZHANG:
                    h = hash_parts(key, rid)
                    group = h % (64*self.p['group_multiplier'])
                    if group >= 64:
                        continue
                else:
                    if hash_parts(key, rid) % self.p['gamma']:
                        continue
                    h = hash_parts(rid, key, 8)
                    group = h % 64
                rows.append(i); bits.append(h % self.p['epsilon']); groups.append(group)
            self._cached = signature, tuple(np.asarray(v, dtype=np.int64) for v in (rows, bits, groups))
        rows, bits, groups = self._cached[1]
        if self.name == ZHANG:
            # Eligibility must be recomputed from the received values. Never
            # reuse original-data eligibility at detection.
            rr, cc = np.nonzero(abs(a[rows]) >= 10**(self.p['min_decimal_tick_digits']-1))
            return rows[rr], cc, bits[rr], groups[rr]
        col = self.p['fixed_column']
        if not 0 <= col < p:
            raise ValueError('Fixed attribute outside numerical schema')
        return rows, np.full(len(rows), col, dtype=np.int64), bits, groups

    def embed(self, x, key, payload):
        a = self._array(x); y = a.copy()
        bits = np.unpackbits(np.frombuffer(payload, np.uint8))
        if len(bits) != 64:
            raise ValueError('Exactly 64 message bits required')
        if self.name == ATBAM:
            bits = arnold(bits, rounds=self.p['arnold_rounds'])
        ii, jj, bb, kk = self.positions(a, key)
        y[ii, jj] = (a[ii, jj] & ~(1 << bb)) | (bits[kk].astype(np.int64) << bb)
        counts = np.bincount(kk, minlength=64)
        return y.astype(float), {}, dict(selected_cells=len(ii), committed_cells=len(ii),
            selected_rows=len(np.unique(ii)), rejected_by_constraints=0,
            votes_per_message_position=counts.tolist(), uncovered_message_positions=int((counts == 0).sum()),
            embedding_changed_cells=int(np.count_nonzero(y != a)),
            eligibility_rule=self.capability['eligibility'])

    def detect(self, x, key, side, original=None):
        a = self._array(x)
        ii, jj, bb, kk = self.positions(a, key)
        observed = (a[ii, jj] >> bb) & 1
        votes = np.zeros((64, 2), np.int64)
        np.add.at(votes, (kk, observed), 1)
        bits = np.where(votes[:, 0] > votes[:, 1], 0, np.where(votes[:, 1] > votes[:, 0], 1, -1))
        native = np.where(votes[:, 1] >= votes[:, 0], 1, 0) if self.name == ATBAM else bits.copy()
        if self.name == ATBAM:
            bits = arnold(bits, inverse=True, rounds=self.p['arnold_rounds'])
            native = arnold(native, inverse=True, rounds=self.p['arnold_rounds'])
            votes = np.stack([arnold(votes[:, j], inverse=True, rounds=self.p['arnold_rounds']) for j in (0, 1)], 1)
        counts = votes.sum(1)
        return dict(bits=bits.tolist(), paper_bits=native.tolist(), valid=True,
            votes_per_bit=counts.tolist(), votes_zero_one=votes.tolist(), selected_cells=int(counts.sum()),
            tie_or_missing_bits=int((bits < 0).sum()), missing_bits=int((counts == 0).sum()),
            tied_observed_bits=int(((votes[:, 0] == votes[:, 1]) & (counts > 0)).sum()),
            paper_tie_policy='one' if self.name == ATBAM else 'not specified; benchmark erasure convention')
