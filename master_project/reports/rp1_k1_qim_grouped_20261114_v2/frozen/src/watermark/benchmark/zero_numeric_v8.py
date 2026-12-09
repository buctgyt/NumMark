"""Numeric zero-watermark integrity profile and exact-hash reference.

Camara et al. 2014 determinant + diagonal-minor features. Explicit adaptation:
key-sorted balanced row groups (paper's modulo grouping does not guarantee square
matrices), <=4-column blocks, exact binary-rational arithmetic. No value changes.
Certificates are frozen by the experiment runner; this is not a deployed CA.
"""
import hashlib
import json
from fractions import Fraction

import numpy as np


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def determinant(matrix):
    a = [list(row) for row in matrix]
    n = len(a)
    if n == 0:
        return Fraction(1)
    sign, value = 1, Fraction(1)
    for j in range(n):
        pivot = next((k for k in range(j, n) if a[k][j]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != j:
            a[j], a[pivot] = a[pivot], a[j]
            sign *= -1
        d = a[j][j]
        value *= d
        for i in range(j+1, n):
            ratio = a[i][j]/d
            for k in range(j+1, n):
                a[i][k] -= ratio*a[j][k]
    return value*sign


def group_indices(ids, columns, key):
    if len(set(map(str, ids))) != len(ids):
        raise ValueError("Stable unique row IDs required")
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(key+str(ids[i]).encode()).digest())
    for first in range(0, columns, 4):
        cols = list(range(first, min(first+4, columns)))
        size = len(cols)
        for start in range(0, len(order), size):
            rows = order[start:start+size]
            rows += order[:size-len(rows)]
            yield rows, cols


def camara_features(x, ids, key):
    x = np.asarray(x, float)
    features = []
    for rows, cols in group_indices(ids, x.shape[1], key):
        a = [[Fraction(float(x[i, j])) for j in cols] for i in rows]
        ds = [determinant(a)]
        ds += [determinant([[a[i][j] for j in range(len(cols)) if j != k]
                           for i in range(len(cols)) if i != k]) for k in range(len(cols))]
        features.append(hash_json([str(v) for v in ds]))
    return features


def content_hash(x, ids):
    order = np.argsort(np.asarray(ids).astype(str), kind="stable")
    return hashlib.sha256(np.asarray(x, dtype="<f8")[order].tobytes()).hexdigest()


def register(name, x, ids, key, owner, timestamp):
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Finite nonempty numerical table required")
    if name == "Camara2014-adapted":
        feature = camara_features(x, ids, key)
    elif name == "CanonicalHash":
        feature = [content_hash(x, ids)]
    else:
        raise ValueError(name)
    body = dict(method=name, owner=owner, registered_utc=timestamp, shape=list(x.shape),
                row_id_set_sha256=hash_json(sorted(map(str, ids))), features=feature,
                protocol="local-frozen-registry-emulation-not-trusted-timestamp-service")
    return dict(body, certificate_sha256=hash_json(body))


def verify(x, ids, key, certificate, expected_certificate_hash):
    body = {k: v for k, v in certificate.items() if k != "certificate_sha256"}
    intact = hash_json(body) == certificate["certificate_sha256"] == expected_certificate_hash
    if not intact:
        return dict(accepted=False, certificate_valid=False, match_fraction=0.)
    current = register(certificate["method"], x, ids, key, certificate["owner"], certificate["registered_utc"])
    same_shape = current["shape"] == certificate["shape"]
    same_ids = current["row_id_set_sha256"] == certificate["row_id_set_sha256"]
    a, b = current["features"], certificate["features"]
    matches = sum(u == v for u, v in zip(a, b))
    fraction = matches/max(len(a), len(b))
    return dict(accepted=bool(same_shape and same_ids and a == b), certificate_valid=True,
                match_fraction=fraction, same_ids=same_ids, same_shape=same_shape,
                changed_groups=[i for i, (u, v) in enumerate(zip(a, b)) if u != v])


def transpose_collision(x, ids, key):
    """White-box negative: det(A)=det(A.T), including each diagonal minor."""
    out = np.asarray(x).copy()
    for rows, cols in group_indices(ids, out.shape[1], key):
        if len(cols) > 1 and len(set(rows)) == len(rows):
            block = out[np.ix_(rows, cols)].copy()
            if not np.array_equal(block, block.T):
                out[np.ix_(rows, cols)] = block.T
                return out
    return out
