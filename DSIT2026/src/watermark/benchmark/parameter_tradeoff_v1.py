"""Explicit native parameter overrides; frozen historical adapters stay unchanged."""
import numpy as np
from scipy.fft import dctn, idctn
from .image_payload_v4 import NumericalImageAdaptation, DCT, binary
from .image_payload_v2 import ImageMessage, ATBAM


def positive_integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('Parameter must be a positive integer')
    return int(value)


def with_ak_gamma(method, gamma):
    """Set both embedding and detection through their shared native parameter map."""
    if method.name != 'AK':
        raise ValueError('AK only')
    method.p['gamma'] = positive_integer(gamma)
    return method


def atbam(ids, gamma, fixed_column=0):
    return ImageMessage(ATBAM, ids, gamma=positive_integer(gamma), fixed_column=fixed_column)


class ParameterizedDCT(NumericalImageAdaptation):
    """DCT v4 algorithm with the former literal16 exposed as a constructor value.

    Group count is frozen in side information; the receiver must not recompute
    it from shortened input after deletion. Default16 is bit-identical to v4.
    """
    def __init__(self, ids, *, average_group_size=16, **kwargs):
        super().__init__(DCT, ids, **kwargs)
        self.p['average_group_size'] = positive_integer(average_group_size)

    def embed(self, x, key, payload):
        a = self._array(x); y = a.copy()
        bits = binary(np.unpackbits(np.frombuffer(payload, np.uint8)))
        size = self.p['average_group_size']
        side = dict(groups=max(1, int(np.ceil(len(a)/size))), average_group_size=size)
        data, ii, jj, gg, ss, counts = self._dct_groups(a, key, side)
        coefficients = dctn(data, axes=(-2, -1), norm='ortho')
        coords = np.array(self.p['medium_coefficients'])
        b = bits[np.arange(len(data)) % 64]
        selected = coefficients[:, coords[:, 0], coords[:, 1]]
        coefficients[:, coords[:, 0], coords[:, 1]] = np.where(b[:, None] == 0, abs(selected), -abs(selected))
        rebuilt = idctn(coefficients, axes=(-2, -1), norm='ortho').reshape(-1, 64)*7
        low = np.clip(np.rint(rebuilt[gg, ss]), 0, 7).astype(np.int64)
        y[ii, jj] = (a[ii, jj] & ~7) | low
        coverage = np.bincount(gg % 64, minlength=64)
        return y.astype(float), side, dict(selected_cells=len(ii), committed_cells=len(ii),
            selected_rows=len(np.unique(ii)), rejected_by_constraints=0,
            votes_per_message_position=coverage.tolist(), uncovered_message_positions=int((coverage == 0).sum()),
            embedding_changed_cells=int(np.count_nonzero(y != a)), coded_bits=64,
            groups=side['groups'], nonempty_groups=int((counts > 0).sum()),
            padding_cells=int(np.maximum(64-counts, 0).sum()), truncated_rows=int(np.maximum(counts-64, 0).sum()),
            reachable_message_bits=len(set((np.flatnonzero(counts) % 64).tolist())))
