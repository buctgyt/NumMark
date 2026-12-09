"""Semantic equivalence on signed inputs, wrong keys and partial projection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from watermark.benchmark.li2005_numeric_v1 import Li2005, buyer_code
from watermark.benchmark.classic_execution_v2 import CachedLi2005, zero_features
from watermark.benchmark.classic_numeric_v1 import BC, DCT, zero_features as reference


def test_cached_outputs_match_frozen_adapter():
    rng = np.random.default_rng(20261024)
    for n, p in [(31, 512), (512, 10), (4096, 1)]:
        x = rng.integers(-3000, 3000, (n, p)).astype(float)
        ids = np.array([f'sample/{i}/coordinate' for i in range(n)])
        old, new = Li2005(ids), CachedLi2005(ids)
        for key in [b'correct', b'wrong', b'correct']:
            payload = buyer_code(key, 'recipient')
            a, sa, da = old.embed(x, key, payload)
            b, sb, db = new.embed(x, key, payload)
            np.testing.assert_array_equal(a, b)
            assert sa == sb and da == db
            projected = b.copy(); projected[::2] = x[::2]
            for values in [x, b, projected, 2*np.rint(b/2)]:
                assert old.detect(values, key, {}) == new.detect(values, key, {})


def test_bc_encoding_unchanged():
    rng = np.random.default_rng(5)
    for n,p in [(17,1),(129,11),(512,2)]:
        x=rng.normal(size=(n,p));ids=np.array([f'row/{i}' for i in range(n)])
        for key in (b'a',b'b'):
            for name in (BC,DCT):
                assert zero_features(name,x,ids,key,np.ones(p)*.01)==reference(name,x,ids,key,np.ones(p)*.01)


if __name__ == '__main__':
    test_cached_outputs_match_frozen_adapter()
    test_bc_encoding_unchanged()
    print('Li2005 and BC execution equivalence passed')
