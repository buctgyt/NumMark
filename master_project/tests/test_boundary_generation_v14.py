import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
import boundary_validation_v14 as b
import generation_adapters_v14 as a


def test_complete_calendar_and_native_no_clipping():
    assert np.all(np.diff(a.DATES)==np.timedelta64(1,'D'))
    assert len(a.DATES)==480 and a.SCORE.sum()==365 and np.flatnonzero(a.SCORE)[0]==84
    assert a.native(np.array([-4.,46.]),.01).tolist()==[-400,4600]
    with pytest.raises(ValueError):a.native(np.array([1000.]),.01)


def test_histogram_rounding_and_pair_capacity():
    counts=np.array([1]*47+[10000]);h=a.histogram(counts,512)
    assert h.sum()==512 and np.all(h>=1)
    pair=np.array([[0,1]])
    for bit in (0,1):
        marked=a.marked_histogram(h,pair,[bit],2)
        assert marked.sum()==h.sum() and np.all(marked>=0)
        assert int(marked[0]<marked[1])==bit
    with pytest.raises(ValueError):a.marked_histogram(np.array([0,0]),pair,[1],1)


def test_pair_projection_is_minimal_integer_change():
    for left in range(9):
        for right in range(9):
            total=left+right
            if total<2:continue
            for bit in (0,1):
                h=np.array([left,right]);z=a.marked_histogram(h,np.array([[0,1]]),[bit],2)
                feasible=[np.array([v,total-v]) for v in range(total+1) if ((total-2*v>=2) if bit else (2*v-total>=2))]
                assert np.sum((z-h)**2)==min(np.sum((v-h)**2) for v in feasible)


def test_codebook_and_template_access_are_explicit():
    model=dict(counts=np.arange(1,49));pairs,book=a.template(model,b'demo key')
    assert len(np.unique(pairs))==32 and len(book)==16
    assert min(np.count_nonzero(x!=y) for i,x in enumerate(book) for y in book[i+1:])>=3
    other,_=a.template(model,b'other key');assert not np.array_equal(pairs,other)


def test_tabwak_clone_is_decoded_without_original_noise_reference():
    from latent_diffusion_v14 import tabwak_noise,tabwak_scores
    noise=tabwak_noise(128,b'test key',np.random.default_rng(1))
    assert tabwak_scores(noise,b'test key').mean()==1
    assert tabwak_scores(noise,b'wrong key').mean()<.9


def test_timewak_temporal_chain_uses_all_real_variables():
    from timewak_adapter_v14 import marked_noise,scores
    for interval in (8,16):
        noise=marked_noise(64,b'time key',np.random.default_rng(11),interval)
        assert noise.shape==(64,480,4)
        assert scores(noise,b'time key',interval).mean()==1
        assert scores(noise,b'wrong time key',interval).mean()<.6
        unmarked=np.random.default_rng(12).standard_normal(noise.shape)
        assert .45<scores(unmarked,b'time key',interval).mean()<.55


def test_bdia_recurrence_inverse_with_known_pair():
    from timewak_adapter_v14 import step,reverse_step
    alpha=np.cumprod(1-np.linspace(.0001,.1,100));rng=np.random.default_rng(13)
    # Numpy scalars do not have Tensor.sqrt; use torch scalars only for algebra,
    # no neural training or inference is performed on CPU.
    import torch
    alpha=torch.tensor(alpha,dtype=torch.float64)
    high,current,eps=[torch.tensor(rng.normal(size=(2,10,4)),dtype=torch.float64) for _ in range(3)]
    for t in (1,20,98):
        low=step(alpha,t,high,current,eps)
        np.testing.assert_allclose(reverse_step(alpha,t,low,current,eps).numpy(),high.numpy(),rtol=1e-12,atol=1e-12)


def test_new_keys_do_not_reuse_prior_validation_keys():
    s=dict(root=b'demo only',dataset='daily_2024')
    assert b.key(s,'embedding',0)!=b.g.key_for(s,'embedding',0)
    assert b.key(s,'embedding',0)!=b.key(s,'message',0)
