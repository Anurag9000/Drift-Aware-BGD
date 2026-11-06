import torch
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.paper_profile import (
    paper_probability_profiles, OriginalPaperStream)
from drift_aware_bgd.data import make_synthetic

def test_paper_profiles_are_causal_distributions():
    p=paper_probability_profiles(200,5,4)
    assert p.shape==(200,5)
    assert torch.allclose(p.sum(1),torch.ones(200,dtype=torch.float64))
    assert (p >= 0).all()
    assert p[0,0] == 1
    assert p[-1,-1] == 1

def test_original_paper_stream_observations():
    cfg=StreamConfig(name="synthetic",scenario="paper_profile",num_domains=3,
                     total_steps=30,batch_size=8,validation_size=0)
    train,_,_=make_synthetic(cfg)
    a=OriginalPaperStream(cfg,*train)
    for _ in range(cfg.total_steps):
        batch=a.next_batch()
        assert batch.learner.inputs.shape==(8,1,32,32)
        assert batch.learner.labels.shape==(8,)
        assert "source_domains" not in vars(batch.learner)


def test_original_sampler_independent_per_batch_draws_and_grouped_sources():
    cfg=StreamConfig(name="synthetic",scenario="paper_profile",
                     num_domains=3,total_steps=100,batch_size=32,validation_size=0)
    train,_,_=make_synthetic(cfg)
    one=OriginalPaperStream(cfg,*train)
    two=OriginalPaperStream(cfg,*train)
    for _ in range(cfg.total_steps):
        a,b=one.next_batch(),two.next_batch()
        assert torch.equal(a.learner.inputs,b.learner.inputs)
        assert torch.equal(a.truth.source_domains,b.truth.source_domains)
        seq=a.truth.source_domains.tolist()
        assert seq==sorted(seq)  # Historical sampler concatenates source blocks.
