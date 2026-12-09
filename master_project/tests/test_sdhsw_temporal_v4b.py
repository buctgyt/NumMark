import numpy as np
from scripts.rp1.sdhsw_temporal_adapter_v4b import SDHSWTemporal
from watermark.literature_v9 import sdhsw_embed,sdhsw_decode_restore

def test_cell_time_mapping_roundtrip_and_boundaries():
    q=np.arange(64*32).reshape(64,32)
    method=SDHSWTemporal(q.reshape(-1,1),32)
    np.testing.assert_array_equal(method.table(q.reshape(-1,1)),q)
    np.testing.assert_array_equal(method.flatten(q),q.reshape(-1,1))
    assert method.table(q.reshape(-1,1))[1,0]==32

def test_same_core_embedding_and_detection_after_mapping():
    rng=np.random.default_rng(20261023);q=rng.integers(0,20,(64,32));x=q.reshape(-1,1).astype(float)
    key=b'temporal-SDHSW';payload=b'RP1TEST!';bits=np.unpackbits(np.frombuffer(payload,np.uint8))
    method=SDHSWTemporal(x,32)
    y,side,diag=method.embed(x,key,payload)
    direct,direct_side,direct_diag=sdhsw_embed(q,key,bits,4,2)
    np.testing.assert_array_equal(method.table(y),direct)
    assert side==direct_side and diag['covered_bits']==direct_diag['covered_bits']
    detected=method.detect(y,key,side)
    expected,restored,votes=sdhsw_decode_restore(direct,key,direct_side)
    assert detected['bits']==expected.tolist()
    np.testing.assert_array_equal(restored,q)
    assert method.information_bits==64 and method.p['groups']==4 and method.p['frequency']==2
