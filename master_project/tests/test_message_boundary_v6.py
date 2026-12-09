"""Tests of message identity, decoder independence and failure separation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import run_message_boundary_v6 as v


def test_new_key_and_message_domains():
    root = b'x'*32
    keys = [v.derive(root, domain, i) for domain in ('embed','message','paired_wrong') for i in range(30)]
    assert len(set(keys)) == 90
    assert keys[0] != v.prev.derive(root, 'embed/000')
    assert keys[0] != v.base.key_for(root, 'embed', 0)


def test_hgw_decoder_has_no_original_or_expected_message_input():
    p = dict(method='HGW-OISST-adapted', payload_bits=128)
    dates = np.arange('2022-01-01','2022-04-11',dtype='datetime64[D]')
    coords = dict(indices=np.arange(100))
    rng = np.random.default_rng(611)
    original = rng.integers(1980,2020,(100,100),dtype=np.int16)
    key = b'w'*32; payload = b'new-data'
    pk = v.remaining.pk_for(coords, dates)
    marked, side, _ = v.remaining.hgw.embed(original.T.ravel(), pk, payload*2, key, profile='A')
    dec = v.prev.Detector(p,key,dates,coords,original.shape)
    candidate = marked.reshape(100,100).T
    result = dec.decode(candidate,.01,side)
    assert result['bits'] == v.remaining.hgw.extract(marked,pk,side,key)['bits']
    restored = v.remaining.hgw.restore(marked,pk,side,key)
    np.testing.assert_array_equal(restored,original.T.ravel())


def test_claim_change_is_not_decoder_change():
    payload=b'abcdefgh'
    bits=np.unpackbits(np.frombuffer(payload*2,np.uint8)).tolist()
    decoded=dict(bits=bits,complete=True)
    assert v.prev.score_decoded('HGW-OISST-adapted',decoded,payload,.5859375000000001)['accepted']
    assert not v.prev.score_decoded('HGW-OISST-adapted',decoded,b'bbcdefgh',.5859375000000001)['accepted']
    incomplete=dict(bits=[None]+bits[1:],complete=False)
    assert not v.prev.score_decoded('HGW-OISST-adapted',incomplete,payload,.1)['accepted']


def test_science_and_detection_failures_are_separate():
    req=dict(operator='all_zero',fields=['new','disappeared'])
    record=dict(new=0,disappeared=0)
    assert v.base.use.judge(record,req,True)[0]=='met'
    assert v.base.use.judge(record,req,False)[0]=='not_met'
    record['new']=1
    assert v.base.use.judge(record,req,True)[0]=='not_met'
    del record['new']
    assert v.base.use.judge(record,req,True)[0]=='insufficient'
