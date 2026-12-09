"""Semantics-preserving Gort position cache for wider numerical matrices."""
import hashlib
import numpy as np
from . import image_payload_v1 as original


class CachedGort(original.ImageMessage):
    def __init__(self, ids, **kwargs):
        super().__init__(original.GORT, ids, **kwargs)

    def positions(self, x, key):
        a = self._array(x); mag = abs(a); n, p = a.shape
        lengths = np.where(mag > 0, np.floor(np.log2(np.maximum(mag, 1)))+1, 0).astype(np.int64)
        high = mag >> np.maximum(lengths-self.p['msb_range'], 0)
        sig = key, a.shape, hashlib.sha256(lengths.tobytes()+high.tobytes()).digest()
        if self._cached is not None and self._cached[0] == sig:
            return self._cached[1]
        # The author adaptation hashes the MSB value, not the attribute index.
        # Compute once for each distinct eligible MSB value in each record.
        eligible = lengths > self.p['msb_range']+self.p['lsb_range']
        ii, jj = np.nonzero(eligible)
        groups = np.full((n, 1 << self.p['msb_range']), -1, np.int64)
        low = np.zeros_like(groups); high_bit = np.zeros_like(groups)
        for i in range(n):
            vpk = original.digest(key, 'record', str(self.ids[i]))
            if int.from_bytes(vpk, 'big') % self.p['gamma']: continue
            for avv in np.unique(high[i, eligible[i]]):
                avh = original.digest(vpk, 'attribute-msb', int(avv))
                number = int.from_bytes(avh, 'big')
                if number % self.p['attribute_fraction']: continue
                groups[i, avv] = number % 64
                low[i, avv] = int.from_bytes(original.digest(avh, 'low-bit'), 'big') % self.p['lsb_range']
                high_bit[i, avv] = int.from_bytes(original.digest(avh, 'high-bit'), 'big') % self.p['msb_range']
        avv = high[ii, jj]; bb = low[ii, avv]; kk = groups[ii, avv]
        keep = (kk >= 0) & (2*(bb+1) < lengths[ii, jj])
        ii, jj, bb, kk = ii[keep], jj[keep], bb[keep], kk[keep]
        mask = (mag[ii, jj] >> (lengths[ii, jj]-1-high_bit[ii, high[ii, jj]])) & 1
        result = np.array([ii, jj, bb, kk, mask], dtype=np.int64)
        self._cached = sig, result
        return result
