"""Packed-cent WGTD adaptation, synthetic profile v1.8 (not native WGTD).

No data-file access in embed/detect; threshold is supplied after null calibration.
"""
from dataclasses import dataclass
import hashlib
import hmac
import numpy as np

FILL = -32768


@dataclass
class Field:
    sst: np.ndarray
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    mask: np.ndarray

    def validate(self):
        if self.sst.dtype != np.int16 or self.sst.shape != (len(self.time), len(self.lat), len(self.lon)):
            raise ValueError('Expected time/lat/lon Int16 cent array')
        if self.mask.dtype != bool or self.mask.shape != self.sst.shape[1:]:
            raise ValueError('Invalid ocean mask')
        if np.any(self.sst[:, self.mask] == FILL):
            raise ValueError('Ocean missing values are unsupported by this synthetic profile')
        if np.any(self.sst[:, ~self.mask] != FILL):
            raise ValueError('Land must retain fill sentinel')


def fractional_parts(q):
    q = np.asarray(q, dtype=np.int64)
    if np.any(q == FILL):
        raise ValueError('Exclude missing values before mapping')
    return q // 100, q % 100


def green_list(key):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError('Expected 32-byte development key')
    return np.array([hmac.new(key, b'OWB-WGTD-synthetic-v1.8/green/' + j.to_bytes(4, 'big'),
                               hashlib.sha256).digest()[0] & 1 for j in range(50)], dtype=np.int64)


def stratum_ids(field):
    months = field.time.astype('datetime64[M]').astype(int) % 12
    bands = np.where(field.lat < -30, 0, np.where(field.lat <= 30, 1, 2))
    return np.broadcast_to(months[:, None, None] * 3 + bands[None, :, None], field.sst.shape)


def memberships(field, key):
    field.validate()
    r = field.sst.astype(np.int64) % 100
    green = (r % 2 == green_list(key)[r // 2])
    return green & field.mask[None, :, :]


def embed(data, key):
    data.validate()
    q = data.sst[:, data.mask].astype(np.int64)
    integer, r = fractional_parts(q)
    target = integer * 100 + (r // 2) * 2 + green_list(key)[r // 2]
    if np.any((target <= FILL) | (target > 32767)):
        raise ValueError('Quantization target overflow/fill: no silent clipping')
    out = data.sst.copy()
    out[:, data.mask] = target.astype(np.int16)
    return Field(out, data.time.copy(), data.lat.copy(), data.lon.copy(), data.mask.copy())


def detect(candidate, key, threshold=None):
    member = memberships(candidate, key)
    ids = stratum_ids(candidate)[:, candidate.mask].ravel()
    counts = np.bincount(ids, minlength=36)
    hits = np.bincount(ids, weights=member[:, candidate.mask].ravel(), minlength=36).astype(np.int64)
    total = int(counts.sum())
    if not total:
        raise ValueError('Empty host')
    score = float(hits.sum() / total)
    return {'score': score, 'green_count': int(hits.sum()), 'valid_count': total,
            'stratum_counts': counts.tolist(), 'stratum_hits': hits.tolist(),
            'stratum_scores': [float(h/n) if n else None for h,n in zip(hits,counts)],
            'accept': None if threshold is None else bool(score > threshold)}


def synthetic_host(seed):
    """Correlated discrete field; no original OISST inputs or iid-float host."""
    rng = np.random.Generator(np.random.PCG64(seed))
    time = np.datetime64('2000-01-02') + np.arange(104) * np.timedelta64(7, 'D')
    lat = np.arange(-87.5, 90, 5.)
    lon = np.arange(2.5, 60, 5.)
    iy = np.floor((lat + 90) / 10).astype(int)
    ix = np.floor(lon / 10).astype(int)
    mask = (iy[:, None] + 2*ix[None, :]) % 7 != 0
    # Same tile shares the latitude baseline and random temporal-block effects.
    tile_lat = -85 + 10*iy
    base = 2900 - 38*np.abs(tile_lat)
    seasonal = np.rint(130*np.sin(2*np.pi*np.arange(104)/52)).astype(int)
    effects = rng.integers(-100, 101, size=(13,18,6))
    q = base[None,:,None] + seasonal[:,None,None] + effects[np.arange(104)//8][:,iy][:,:,ix]
    q = q.astype(np.int16)
    q[:,~mask] = FILL
    field = Field(q,time,lat,lon,mask)
    field.validate()
    return field


def block_summaries(field, key):
    """Exact sufficient counts for whole-block bootstrap, preserving month labels."""
    field.validate()
    member = memberships(field,key)
    labels = stratum_ids(field)
    y = np.floor((field.lat+90)/10).astype(int)
    x = np.floor((field.lon % 360)/10).astype(int)
    hits, counts, metadata = [], [], []
    for t in range(0,len(field.time),8):
        for a in np.unique(y):
            for b in np.unique(x):
                mask = field.mask & (y[:,None]==a) & (x[None,:]==b)
                if not np.any(mask):
                    continue
                lab = labels[t:t+8,mask].ravel()
                counts.append(np.bincount(lab,minlength=36))
                hits.append(np.bincount(lab,weights=member[t:t+8,mask].ravel(),minlength=36))
                metadata.append((t,min(t+8,len(field.time)),int(a),int(b)))
    return np.array(hits,dtype=np.int64), np.array(counts,dtype=np.int64), metadata


def bootstrap_scores(hits, counts, seed, replicates):
    rng = np.random.Generator(np.random.PCG64(seed))
    h,n = hits.sum(axis=1),counts.sum(axis=1)
    scores = np.empty(replicates)
    strata = np.empty((replicates,36))
    for j in range(replicates):
        selected = rng.integers(0,len(h),size=len(h))
        scores[j] = h[selected].sum()/n[selected].sum()
        ns = counts[selected].sum(axis=0)
        hs = hits[selected].sum(axis=0)
        strata[j] = np.divide(hs,ns,out=np.full(36,np.nan),where=ns>0)
    return scores,strata


def save_field(path, field):
    field.validate()
    np.savez_compressed(path, sst=field.sst,time=field.time,lat=field.lat,lon=field.lon,mask=field.mask)


def load_field(path):
    with np.load(path,allow_pickle=False) as f:
        result = Field(**{name:f[name].copy() for name in ('sst','time','lat','lon','mask')})
    result.validate()
    return result
