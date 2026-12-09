"""Uncoded QIM and the existing Li-T numerical profile for K1.

Embedding/extraction receive features and public identities, never task labels.
The evaluation harness, not the decoder, compares the recovered message.
"""
from pathlib import Path
import hashlib
import hmac
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from watermark.benchmark.classic_numeric_v1 import LiFingerprint


def qim_schedule(ids, columns, key, context, length=64):
    cells = []
    for i, rid in enumerate(ids):
        for j, col in enumerate(columns):
            name = f'{context}|{rid}|{col}'.encode()
            tag = hmac.new(key, b'K1-QIM/position/'+name, hashlib.sha256).digest()
            d = hmac.new(key, b'K1-QIM/dither/'+name, hashlib.sha256).digest()
            cells.append((tag, str(rid), col, i, j, int.from_bytes(d[:8], 'big')/2**64))
    if len(cells) < length:
        raise ValueError('Not enough distinct scalar carriers')
    return [(i,j,u) for _,_,_,i,j,u in sorted(cells)[:length]]


def quantize(x, bit, q, d):
    # Same two-coset quantizer as SciWaterBench/owb/methods.py:quantize.
    return d + q*(2*np.rint(((x-d)/q-bit)/2)+bit)


def qim_embed(x, ids, columns, key, payload, quantum, context):
    bits = np.unpackbits(np.frombuffer(payload, np.uint8))
    if len(bits) != 64:
        raise ValueError('Exactly 64 raw information bits required')
    y = x.copy()
    for b,(i,j,u) in zip(bits, qim_schedule(ids,columns,key,context)):
        q = quantum[j]
        y[i,j] = quantize(x[i,j], int(b), q, 2*q*u)
    return y


def qim_extract(y, ids, columns, key, quantum, context):
    result = []
    for i,j,u in qim_schedule(ids,columns,key,context):
        q = quantum[j]; d = 2*q*u; value = y[i,j]
        if not np.isfinite(value):
            result.append(-1)
            continue
        e0 = abs(value-quantize(value,0,q,d))
        e1 = abs(value-quantize(value,1,q,d))
        result.append(0 if e0<e1 else 1 if e1<e0 else -1)
    return result


def li_embed(x, ids, key, payload, quantum):
    ticks = np.rint(x/quantum)
    if not np.isfinite(ticks).all() or np.max(abs(ticks)) >= 2**45:
        raise ValueError('Unsafe signed fixed-point representation')
    method = LiFingerprint(ids, variant='T', gamma=1, xi=1)
    changed, side, diagnostics = method.embed(ticks,key,payload)
    return changed*quantum, ticks*quantum, diagnostics


def li_extract(y, ids, key, quantum):
    return LiFingerprint(ids,variant='T',gamma=1,xi=1).detect(np.rint(y/quantum),key,{})['bits']


def ber(decoded, payload):
    expected = np.unpackbits(np.frombuffer(payload,np.uint8))
    received = np.asarray(decoded)
    if received.shape != expected.shape or not np.isin(received,[-1,0,1]).all():
        raise ValueError('Decoder must return one 0/1/erasure per information bit')
    errors = int(np.count_nonzero(received != expected))
    return {'errors':errors,'information_bits':len(expected),'ber':errors/len(expected),
            'erasures_counted_as_errors':int(np.count_nonzero(received==-1)),
            'extracted_bits':received.tolist()}
