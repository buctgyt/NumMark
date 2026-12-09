import numpy as np
from watermark.literature_v20 import (spatial_blocks, haar, inverse_haar,
    dem_embed, dem_decode, near_lossless_embed, near_lossless_score)


def test_spatial_block_excludes_missing_land_and_never_bridges_regions():
    ids = np.arange(64).reshape(8, 8)
    coords = dict(indices=ids.ravel(), nlon=8, region_id=np.zeros(64))
    assert spatial_blocks(coords).shape == (1, 8, 8)
    coords["indices"] = coords["indices"][:-1]
    coords["region_id"] = coords["region_id"][:-1]
    assert spatial_blocks(coords).shape == (0, 8, 8)


def fixture():
    rr = np.random.default_rng(200)
    x = 25+rr.normal(0, .3, (64, 90))
    return x, np.arange(64).reshape(1, 8, 8)


def test_haar_roundtrip_and_energy():
    x, blocks = fixture()
    x = x.T.reshape(-1, 8, 8)
    low, detail = haar(x)
    np.testing.assert_allclose(inverse_haar(low, detail), x, atol=1e-13)
    np.testing.assert_allclose(np.sum(x*x), np.sum(low*low)+np.sum(detail*detail))


def test_dem_native_roundtrip_original_abstains_all_zero_message():
    x, blocks = fixture()
    x = np.rint(x/.01)*.01
    for bits in (np.zeros(16, int), np.ones(16, int), np.arange(16)%2):
        y, side, diag = dem_embed(x, blocks, b"correct", bits, .02, .05)
        assert np.sqrt(np.mean((y-x)**2)) <= .02+1e-12
        assert np.max(abs(y-x)) <= .05+1e-12
        y = np.rint(y/.01)*.01
        assert dem_decode(y, x, blocks, b"correct", side)["bits"] == bits.tolist()
        assert dem_decode(x, x, blocks, b"correct", side)["bits"] == [-1]*16
        assert dem_decode(y, x, blocks, b"wrong", side)["bits"] != bits.tolist()


def test_clipping_is_an_embedding_operation_and_has_paired_control():
    x, blocks = fixture()
    clipped, dc = near_lossless_embed(x, blocks, b"key", .05, .03)
    raw, dr = near_lossless_embed(x, blocks, b"key", .05, .03, clipped=False)
    assert np.max(abs(clipped-x)) <= .03+1e-12
    assert np.max(abs(raw-x)) > .03
    assert dc["clipped_cells_before_quantization"] > 0
    assert near_lossless_score(clipped, blocks, b"key") > near_lossless_score(clipped, blocks, b"wrong")
