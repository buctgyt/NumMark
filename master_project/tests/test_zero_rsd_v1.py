import numpy as np
from watermark.benchmark import zero_rsd_v1 as z


def test_cyclic_code_all_words_and_single_bit_errors():
    words=[z.encode(v) for v in range(16)]
    assert len(set(words))==16
    for value,word in enumerate(words):
        assert z.remainder(word)==0 and word>>3==value
        for j in range(7):assert z.remainder(word^(1<<j))!=0


def test_peeling_chain_and_conflict():
    known,conflict=z.peel([({0,1},3),({1,2},6),({2},4)])
    assert known=={2:4,1:2,0:1} and not conflict
    assert z.peel([({0},1),({0},2)])[1]
    assert z.peel([({0,1},1),({0,1},1)])[0]=={}


def test_roundtrip_immutability_order_and_external_seal():
    x=np.random.default_rng(1).normal(size=(64,4));before=x.copy()
    ids=[str(i) for i in range(64)];cols=list('abcd');key=b'test-fixed-key'
    payload=np.arange(32,dtype=np.uint8)%2
    cert=z.register(x,ids,cols,key,payload)
    d=z.extract(x,ids,cols,key,cert,cert['certificate_sha256'])
    assert z.score(d,payload)['full_message']
    assert z.score(z.extract(x[::-1],ids[::-1],cols,key,cert,cert['certificate_sha256']),payload)['full_message']
    assert np.array_equal(x,before)
    forged=dict(cert,n=16);forged['certificate_sha256']=z.digest({k:v for k,v in forged.items() if k!='certificate_sha256'})
    assert not z.extract(x,ids,cols,key,forged,cert['certificate_sha256'])['certificate_valid']


def test_character_parity_collision_is_not_hidden():
    # A different numerical table with equal character parity must expose the
    # feature limitation, rather than be secretly rejected by a full-table hash.
    x=np.full((64,4),11111111.);other=np.full_like(x,33333333.)
    ids=[str(i) for i in range(64)];cols=list('abcd');key=b'collision-example'
    payload=np.arange(32,dtype=np.uint8)%2
    cert=z.register(x,ids,cols,key,payload)
    assert z.score(z.extract(other,ids,cols,key,cert,cert['certificate_sha256']),payload)['full_message']
