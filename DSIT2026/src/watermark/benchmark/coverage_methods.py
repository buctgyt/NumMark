"""Coverage batch 1 adapters. Old frozen wrappers remain byte-for-byte unchanged.

These are source-mechanism adaptations, not author-code or paper-exact replicas.
Decoders receive neither labels nor the expected message.
"""
import hashlib
import numpy as np
from .common import Incompatible, legacy
from .methods import Method, METHODS

EXTRA = {
    "Sion": dict(literature_id="N03", function="message", original_access=False,
                 identity="Sion-homogeneous-record-groups-rank-search-v1"),
    "WATERMILL": dict(literature_id="N05", function="message", original_access=False,
                      identity="WATERMILL-column-sum-pairing-v1"),
    "Shehab": dict(literature_id="N04", function="message", original_access=False,
                   identity="Shehab-single-attribute-sparse-box-search-v1"),
}


def make_method(name, parameters, dataset, payload_bytes):
    return Method(name, parameters, dataset, payload_bytes) if name in METHODS else CoverageMethod(name, parameters, dataset, payload_bytes)


class CoverageMethod:
    def __init__(self, name, parameters, dataset, payload_bytes):
        if name not in EXTRA:
            raise Incompatible(f"Unknown coverage adapter {name}")
        self.name, self.p, self.capability = name, dict(parameters), EXTRA[name]
        self.information_bits = payload_bytes * 8
        self.quantum = float(parameters["quantum"])
        self.shape = dataset.values.shape
        self.table = dataset.config["kind"] == "csv"
        self.pk_cache = {}
        self._packed(dataset.values)
        self.bounds = parameters["bounds_ticks"]
        self.columns = dataset.metadata["column_ids"].astype(str)
        self.rows = dataset.metadata["row_ids"].astype(str)
        if name == "Sion":
            self.sion = dict(group_length=16, max_groups=512, information_bits=self.information_bits,
                             confidence=.9, vfalse=.2, vtrue=.3, search_iterations=16,
                             bound_C=parameters["budget_ticks"], valid_min_C=-(2**40), valid_max_C=2**40)
            if (self.shape[0] if self.table else self.shape[1]) < 16:
                raise Incompatible("Sion needs at least 16 values per homogeneous sequence")
        if name == "Shehab":
            # Deterministic public identity sample, independent of values and target.
            coords = [(i, 0) for i in range(self.shape[0])] if self.table else list(np.ndindex(self.shape))
            ids = [(hashlib.sha256((dataset.config['id']+'|'+self.rows[i]+'|'+self.columns[j]).encode()).digest(), i, j)
                   for i, j in coords]
            ids = sorted(ids)[:8192]
            self.ij = np.array([[i, j] for _, i, j in ids], int)
            self.pk = np.array([np.frombuffer(d[:12], dtype='>u4') for d, _, _ in ids], dtype=np.uint32)
            if len(np.unique(self.pk, axis=0)) != len(self.pk):
                raise ValueError("Public identity hash collision")
            if len(ids) < 1280:
                raise Incompatible("Shehab requires >=1280 selected values for 128 partitions/minimum 10")

    def _packed(self, x):
        q = np.asarray(x) / self.quantum
        if not np.isfinite(q).all() or np.max(np.abs(q)) >= 2**50 or not np.allclose(q, np.rint(q), atol=1e-6, rtol=0):
            raise Incompatible("Declared quantum must represent original values exactly")
        return np.rint(q).astype(np.int64)

    def embed(self, x, key, payload):
        bits = np.unpackbits(np.frombuffer(payload, np.uint8))
        q = self._packed(x)
        if self.name == "Sion":
            v = q.T if self.table else q
            y, _, _, diag = legacy('watermark.literature_v12').sion_developed_embed(v, key, bits, self.sion, 1.)
            return (y.T if self.table else y)*self.quantum, {}, diag
        if self.name == "WATERMILL":
            p = dict(max_pairs_per_group=128, max_bit=0, valid_min_C=-(2**40), valid_max_C=2**40,
                     information_bits=self.information_bits)
            c = dict(region_id=np.zeros(self.shape[0], int), time_ids=np.arange(self.shape[1]))
            y, _, aux, diag = legacy('watermark.literature_v11').watermill_embed(q, key, bits, p, c, 1.)
            # Reject the whole pair if either endpoint violates its field bound.
            # Keeping the registered pair in the decoder prevents success-map leakage.
            pairs = aux['pairs']
            rejected = 0
            for a, b in pairs:
                j = int(a) % self.shape[1]
                lo, hi = self.bounds[j]
                if min(y.ravel()[a], y.ravel()[b]) < lo or max(y.ravel()[a], y.ravel()[b]) > hi:
                    y.ravel()[[a, b]] = q.ravel()[[a, b]]
                    rejected += 1
            diag.update(rejected_bound_pairs=rejected,
                        exact_column_sum_ticks=int(np.abs((y-q).sum(axis=0)).max()))
            return y*self.quantum, {k: v.tolist() for k, v in aux.items()}, diag
        mod = legacy('shehab_v083.method')
        i, j = self.ij.T
        v = q[i, j].astype(float)
        limits = np.array(self.bounds)[j]
        b = self.p['budget_ticks']
        lower, upper = np.maximum(-b, limits[:, 0]-v), np.minimum(b, limits[:, 1]-v)
        profile = dict(mesh_initial=1., mesh_cap=1., mesh_expand=2., mesh_contract=.5,
                       mesh_tolerance=.01, improvement_tolerance=1e-12, alpha_f=1., max_sweeps=2)
        changed, side, diag = mod.embed(self.pk, v, bits, key, lower, upper, profile, m=128, minimum=10)
        y = q.astype(float)
        y[i, j] = changed
        diag.update(selected_values=len(v), attribute=self.columns[0] if self.table else 'sampled_grid_values',
                    max_sweeps=2, scope='sparse bounded coordinate search; not full original optimizer')
        return y*self.quantum, side, diag

    def detect(self, x, key, side, original=None):
        q = self._packed(x)
        if self.name == 'Sion':
            r = legacy('watermark.literature_v12').sion_developed_decode(q.T if self.table else q, key, self.sion)
        elif self.name == 'WATERMILL':
            aux = dict(pairs=np.array(side['pairs'], int).reshape(-1, 2), bit_positions=np.array(side['bit_positions'], int))
            r = legacy('watermark.literature_v11').watermill_decode(q, key, dict(information_bits=self.information_bits), aux, 1.)
        else:
            r = legacy('shehab_v083.method').detect(self.pk, q[tuple(self.ij.T)], key, side)
            r['bits'] = [-1 if b is None else b for b in r['bits']]
        return {'bits': r['bits'], 'valid': True}
