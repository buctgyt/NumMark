"""Preserve frozen QIM/NSHGW carrier identities after record deletion.

Registration contains original public IDs/schema only, never original values
or message truth. These receivers do not change embedding or native decisions.
"""
import numpy as np
from k1_qim_grouped_v2 import schedule, quantize
from k1_message_extensions_v1 import ticks
from watermark.literature_v11 import rng
from watermark.literature_v12 import nshgw_decode

METHODS = ('QIM-grouped64-v2', 'NSHGW-k1-v7')
REVISION = 'qns-original-identity-v4'


def identity_manifest(method, original_ids, columns, context):
    if method not in METHODS:
        raise ValueError('Unregistered receiver method')
    ids = sorted(map(str, original_ids))
    columns = list(map(str, columns))
    if not ids or len(set(ids)) != len(ids) or not columns or len(set(columns)) != len(columns):
        raise ValueError('Unique nonempty original IDs and columns required')
    if method == METHODS[0] and len(ids) * len(columns) < 64:
        raise ValueError('Original QIM registration needs at least 64 cells')
    if not isinstance(context, str) or not context:
        raise ValueError('Explicit original context required')
    return dict(revision=REVISION, method=method, canonical_public_ids=ids,
                columns=columns, context=context, information_bits=64)


def locate(method, received_ids, received_columns, key, identity):
    """Return original message groups for survivors; does not read values."""
    if set(identity) != {'revision', 'method', 'canonical_public_ids', 'columns', 'context', 'information_bits'}:
        raise ValueError('Unexpected registration fields')
    original = identity['canonical_public_ids']
    expected = identity_manifest(method, original, identity['columns'], identity['context'])
    if identity != expected:
        raise ValueError('Invalid original identity registration')
    if list(received_columns) != identity['columns']:
        raise ValueError('Received field order differs from registered schema')
    ids = list(map(str, received_ids))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate received ID')
    lookup = {rid: i for i, rid in enumerate(original)}
    if any(rid not in lookup for rid in ids):
        raise ValueError('Unknown received ID')
    original_to_received = np.full(len(original), -1, dtype=np.int64)
    original_to_received[[lookup[rid] for rid in ids]] = np.arange(len(ids))
    width = len(identity['columns'])
    if method == METHODS[0]:
        ii, jj, dither, groups = schedule(original, identity['columns'], key, identity['context'])
    else:
        ii = np.repeat(np.arange(len(original)), width)
        jj = np.tile(np.arange(width), len(original))
        groups = rng(key, 'coverage2/NSHGW/groups').permutation(np.arange(len(ii)) % 64)
        dither = np.zeros(len(ii))
    keep = original_to_received[ii] >= 0
    return dict(rows=original_to_received[ii[keep]], columns=jj[keep],
                groups=groups[keep], dither=dither[keep], original_rows=ii[keep],
                original_group_sizes=np.bincount(groups, minlength=64))


def extract(method, received, received_ids, received_columns, key, quantum, side, identity):
    loc = locate(method, received_ids, received_columns, key, identity)
    y = np.asarray(received, dtype=float); q = np.asarray(quantum, dtype=float)
    width = len(identity['columns'])
    if y.shape != (len(received_ids), width) or q.shape != (width,) or not np.isfinite(q).all() or (q <= 0).any():
        raise ValueError('Invalid aligned received matrix or quantum')
    ii, jj, groups = loc['rows'], loc['columns'], loc['groups']
    if method == METHODS[0]:
        values = y[ii, jj]; finite = np.isfinite(values)
        a = q[jj[finite]]; d = 2 * a * loc['dither'][finite]; v = values[finite]
        evidence = ((v - quantize(v, 0, a, d)) / a)**2 - ((v - quantize(v, 1, a, d)) / a)**2
        counts = np.bincount(groups[finite], minlength=64)
        totals = np.bincount(groups[finite], weights=evidence, minlength=64)
        means = np.divide(totals, counts, out=np.zeros(64), where=counts > 0)
        bits = np.where((counts == 0) | (means == 0), -1, (means > 0).astype(int))
        extra = dict(group_scores=means.tolist(), finite_evidence_per_group=counts.tolist(),
                     aggregation='mean normalized squared-distance difference')
    else:
        if not np.isfinite(y).all():
            raise ValueError('NSHGW native integer representation requires finite values')
        # Read only surviving cells in their original canonical order. Native
        # peak/gap extraction receives the corresponding ORIGINAL groups.
        selected = ticks(y, q).astype(np.int64)[ii, jj]
        native = nshgw_decode(selected, groups, side, 64)
        bits = np.asarray(native['bits'], dtype=int)
        votes = np.asarray(native['votes'], dtype=np.int64)
        counts = votes.sum(1)
        extra = dict(votes=votes.tolist(), aggregation='native peak/gap votes; ties erase')
    return dict(bits=bits.tolist(), support_per_bit=counts.tolist(),
                missing_bits=int((counts == 0).sum()),
                tied_observed_bits=int(((counts > 0) & (bits < 0)).sum()),
                erasures=int((bits < 0).sum()),
                original_group_sizes=loc['original_group_sizes'].tolist(),
                surviving_candidate_cells=len(groups),
                receiver_revision=REVISION, **extra)
