"""Prepared K1 adapter; current execution registry still blocks this method."""
import hashlib
import numpy as np
from src.watermark.benchmark import phimark_source_v1 as phi


def keys(root_key):
    if not isinstance(root_key,bytes) or len(root_key)!=32:raise ValueError('Expected registered 32-byte root key')
    # Explicit K1 binding of the source's two independent secret strings.
    return tuple(hashlib.sha256(root_key+b'/PhiMark/'+tag).hexdigest() for tag in (b'SK1',b'SK2'))


def register(values, columns, root_key, payload, parameters):
    if not isinstance(payload,bytes) or len(payload)!=4:raise ValueError('K1 zero-watermark profile: 32 information bits')
    side,diag=phi.register(values,columns,*keys(root_key),np.unpackbits(np.frombuffer(payload,np.uint8)),parameters)
    return np.asarray(values).copy(),side,diag


def extract(values, columns, root_key, side):
    return phi.extract(values,columns,*keys(root_key),side)
