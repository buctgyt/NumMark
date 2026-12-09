import numpy as np
import pytest
from watermark.benchmark.image_payload_v4 import (
    NumericalImageAdaptation as Method, HUANG, HU, ZHOU, SARD, DCT,
    BCH_WORDS, DATA_WORDS, bch_encode, bch_decode, parity_modify, image_recovery)


def test_bch_recovers_all_single_bit_errors_and_keeps_ambiguous_erasures():
    payload=DATA_WORDS.ravel();code=bch_encode(payload)
    assert min(np.count_nonzero(a!=b) for i,a in enumerate(BCH_WORDS) for b in BCH_WORDS[i+1:]) == 3
    for bit in range(7):
        corrupted=code.reshape(16,7).copy();corrupted[:,bit]^=1
        decoded,n=bch_decode(corrupted);np.testing.assert_array_equal(decoded,payload);assert n==0
    erased=code.copy();erased[:7]=-1
    decoded,n=bch_decode(erased);assert n==1 and np.all(decoded[:4]==-1)
    np.testing.assert_array_equal(decoded[4:],payload[4:])


def test_huang_decimal_digit_rule_for_signed_values():
    np.testing.assert_array_equal(parity_modify(np.array([8,9,10,0,-9,-8]),np.array([1,0,1,1,0,1])),[9,8,11,1,-8,-9])


@pytest.mark.parametrize('name',[HU,ZHOU,SARD])
def test_message_roundtrip_permutation_and_wrong_key(name):
    x=np.random.default_rng(41).integers(1000,50000,(4096,5));ids=np.arange(len(x)).astype(str)
    payload=b'abcdefgh';expected=np.unpackbits(np.frombuffer(payload,np.uint8))
    m=Method(name,ids);y,side,d=m.embed(x,b'key',payload)
    result=m.detect(y,b'key',side);np.testing.assert_array_equal(result['bits'],expected)
    perm=np.random.default_rng(8).permutation(len(x));other=Method(name,ids[perm])
    np.testing.assert_array_equal(other.detect(y[perm],b'key',side)['bits'],result['bits'])
    wrong=m.detect(y,b'other-key',side)
    assert np.mean(np.asarray(wrong['bits'])==expected)<.8
    if name==ZHOU: assert len(result['coded_bits'])==112 and m.p['coded_bits']==112


def test_hu_precommit_budget_rejects_without_needing_original_at_detection():
    x=np.arange(600).reshape(200,3);m=Method(HU,np.arange(200),budget=np.zeros(3))
    y,side,d=m.embed(x,b'key',b'abcdefgh');np.testing.assert_array_equal(y,x)
    assert d['rejected_by_constraints']>0
    assert m.detect(y,b'key',side,original=None)['valid']


def test_cluster_receiver_reclusters_and_does_not_reuse_embedding_labels():
    rng=np.random.default_rng(4);x=rng.integers(100,10000,(512,4));ids=np.arange(512).astype(str)
    m=Method(HUANG,ids,tick_scales=np.ones(4)*1000)
    y,side,d=m.embed(x,b'key',b'abcdefgh');assert set(side)=={'initial_centers','credential'}
    assert np.max(abs(y-x))<=1 and sum(d['cluster_message_lengths'])==64
    a=m.detect(y,b'key',side);changed=y.copy();changed[:100]+=100000
    b=m.detect(changed,b'key',side);assert a['assignments_sha256']!=b['assignments_sha256']
    perm=rng.permutation(len(x));n=Method(HUANG,ids[perm],tick_scales=np.ones(4)*1000)
    np.testing.assert_array_equal(n.detect(y[perm],b'key',side)['bits'],a['bits'])


def test_dct_preserves_upper_bits_order_invariance_and_frozen_group_count():
    x=np.random.default_rng(7).integers(-10000,10000,(2048,4));ids=np.arange(len(x)).astype(str)
    m=Method(DCT,ids);y,side,d=m.embed(x,b'key',b'abcdefgh')
    np.testing.assert_array_equal(y.astype(np.int64)>>3,x>>3)
    assert np.max(abs(x-y))<=7 and np.all(np.count_nonzero(y!=x,axis=1)<=1)
    a=m.detect(y,b'key',side)
    perm=np.random.default_rng(12).permutation(len(x));n=Method(DCT,ids[perm])
    np.testing.assert_array_equal(n.detect(y[perm],b'key',side)['bits'],a['bits'])
    subset=Method(DCT,ids[:100]);assert subset.detect(y[:100],b'key',side)['group_count']==128


def test_recovery_is_separate_and_makes_no_changes_to_input_bits():
    original=np.zeros(64,np.int64);original[27]=1;original[45]=-1;before=original.copy()
    native=image_recovery(original,fill_missing=True)
    assert native[27]==0 and native[45]==0
    np.testing.assert_array_equal(original,before)


def test_sardroudi_small_magnitudes_are_excluded_by_original_bitlength_rule():
    x=np.tile(np.arange(-63,64)[:,None],(1,4));m=Method(SARD,np.arange(len(x)))
    y,side,d=m.embed(x,b'key',b'abcdefgh');np.testing.assert_array_equal(y,x)
    assert d['selected_cells']==0 and m.detect(y,b'key',side)['missing_bits']==64
