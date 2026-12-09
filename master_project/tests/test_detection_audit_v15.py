"""Statistical unit, null semantics, and analytic-mechanism checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import numpy as np
import pytest
import detection_audit_v15 as v
import latent_diffusion_v14 as d
import timewak_adapter_v14 as t


def test_rank_and_ties_are_conservative():
    cutoff, rank = v.threshold([.5]*99)
    assert rank == 99 and cutoff > .5
    assert not any(x >= cutoff for x in [.5]*99)
    with pytest.raises(ValueError):
        v.threshold([.5]*98)


def test_zero_failures_upper_bound_is_not_zero():
    result = v.binomial(0, 300)
    assert .0099 < result['upper95_one_sided'] < .01
    assert result['CP95_high'] > .01
    assert v.binomial(0, 60)['upper95_one_sided'] > .04


def test_fresh_domains_are_disjoint():
    labels = [f'TabWak/site0/clone2/{p}/{i}/{k}' for p in ['cal','test'] for i in range(8) for k in ['key','wrong/0']]
    assert len({v.secret(x) for x in labels}) == len(labels)
    assert all(v.secret(x) != v.a.secret(x) for x in labels)


def test_tab_oracle_shared_pair_prediction():
    key = b'correct'
    noise = d.tabwak_noise(20000,key,np.random.default_rng(271))
    assert np.all(d.tabwak_scores(noise,key) == 1)
    for wrong in [b'a',b'b',b'c']:
        expected = .5 + .5*v.tab_overlap(key,wrong)
        assert abs(d.tabwak_scores(noise,wrong).mean()-expected) < .008


def test_tab_identity_is_pair_partition_not_permutation_order():
    # Swapping both cloned halves and reordering pairs preserves ALL comparisons.
    z = d.tabwak_noise(64,b'k',np.random.default_rng(7))
    perm = np.random.default_rng(v.a.seed(b'k')).permutation(16)
    unshuffled = z[:,np.argsort(perm)]
    order = np.array([7,2,0,6,3,1,5,4])
    assert np.array_equal(unshuffled[:,:8]>=0, unshuffled[:,8:]>=0)
    assert np.all((unshuffled[:,8:][:,order]>=0) == (unshuffled[:,:8][:,order]>=0))


@pytest.mark.parametrize('interval',[8,16])
def test_time_oracle_origin_prediction(interval):
    key, wrong = b'correct', b'wrong'
    labels = v.time_labels(key,interval)
    assert len(np.unique(labels)) == (480//interval)*4
    noise = t.marked_noise(2000,key,np.random.default_rng(9),interval)
    np.testing.assert_allclose(t.scores(noise,key,interval),1.)
    expected = .5 + .5*v.time_overlap(key,wrong,interval)
    assert abs(t.scores(noise,wrong,interval).mean()-expected) < .002


def test_tablemark_null_word_and_reserved_capacity():
    for site in range(4):
        m = v.a.model(site)
        pairs, codebook = v.a.template(m,b'audit-key')
        initial = v.a.histogram(m['counts'],512)
        bits = (initial[pairs[:,0]] < initial[pairs[:,1]]).astype(np.uint8)
        np.testing.assert_array_equal(codebook[0],bits)
        assert len(codebook[1:]) == 15
        for buyer in range(16):
            wanted = v.a.marked_histogram(initial,pairs,codebook[buyer],2)
            decoded = (wanted[pairs[:,0]] < wanted[pairs[:,1]]).astype(np.uint8)
            np.testing.assert_array_equal(decoded,codebook[buyer])
            assert wanted.sum() == 512


def test_negative_family_counts_tables_not_keys():
    rows = [[.2,.8,.2,.9],[.1,.1,.1,.1]]
    assert sum(max(x) >= .7 for x in rows) == 1
    assert len(rows) == 2  # Not eight independent trials.
