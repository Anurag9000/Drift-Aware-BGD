"""The historical author's five inference rules are different algorithms."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from drift_aware_bgd.config import BGDConfig
from drift_aware_bgd.historical_inference import (
    historical_batch_scores,historical_eval_modes,HISTORICAL_METHODS,
)
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter


class FixedDrawLogits(torch.nn.Module):
    """Deterministic draws isolate the author's decision rules from RNG."""
    def __init__(self, logits):
        super().__init__()
        self.logits=[torch.tensor(row,dtype=torch.float32) for row in logits]
        self.position=0
    def forward(self, x):
        line=self.logits[self.position%len(self.logits)]
        self.position+=1
        return line[None,:].repeat(x.size(0),1)


class FixedPosterior:
    def __init__(self):
        self.cfg=SimpleNamespace(std_init=.1)
        self.parameters=[]
        self.mean={}
    def set_to_mean(self):
        pass
    def sample_into_model(self,generator):
        return {}


def _batch(model,mode,*,samples=2,committee_size=2):
    return historical_batch_scores(
        model,FixedPosterior(),
        torch.zeros(1,1),torch.tensor([0]),
        torch.Generator().manual_seed(100),mode=mode,
        mc_samples=samples,committee_size=committee_size)


def test_historical_per_draw_accuracy_is_not_aggregated_softmax_accuracy():
    logits=[[5.,0.],[0.,1.]]
    sample=_batch(FixedDrawLogits(logits),"test_mc")
    aggregate=_batch(FixedDrawLogits(logits),"agg_softmax")
    assert sample["accuracy_fraction"]==pytest.approx(.5)
    assert aggregate["accuracy_fraction"]==pytest.approx(1.)
    assert sample["weight_sample_forwards"]==2
    assert aggregate["weight_sample_forwards"]==2
    assert sample["decision_rule"]=="mean_accuracy_over_individual_draws"
    assert aggregate["decision_rule"]=="argmax_of_mean_softmax"


def test_committee_uses_votes_not_softmax_weighting():
    # A confident class-0 draw and two weak class-1 draws.
    # Majority vote chooses class 1; averaging probability chooses 0.
    logits=[[10.,0.],[0.,.3],[0.,.3]]
    committee=_batch(FixedDrawLogits(logits),"committee",committee_size=3)
    aggregate=_batch(FixedDrawLogits(logits),"agg_softmax",samples=3)
    assert committee["accuracy_fraction"]==pytest.approx(0.)
    assert aggregate["accuracy_fraction"]==pytest.approx(1.)
    assert committee["average_individual_draw_accuracy"]==pytest.approx(1/3)
    assert committee["weight_sample_forwards"]==3


def test_tie_uses_original_argmax_smallest_class_index():
    tied=_batch(FixedDrawLogits([[0.,10.],[10.,0.]]),
                "committee",committee_size=2)
    assert tied["accuracy_fraction"]==pytest.approx(1.)


def test_map_uses_only_one_posterior_mean_forward():
    result=_batch(FixedDrawLogits([[4.,0.],[0.,100.]]),
                  "map",samples=30,committee_size=50)
    assert result["accuracy_fraction"]==1.
    assert result["weight_sample_forwards"]==1


@pytest.mark.parametrize("mode",HISTORICAL_METHODS)
def test_historical_rules_restore_original_posterior_mean_weights(mode):
    model=torch.nn.Linear(1,2,bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.],[-1.]]))
    optimizer=OriginalBGDAdapter(
        model,BGDConfig(std_init=.2,mean_eta=1.,
                        mc_samples=1,prediction_samples=1))
    saved=optimizer.state_dict()
    result=historical_batch_scores(
        model,optimizer,torch.ones(3,1),torch.zeros(3,dtype=torch.long),
        torch.Generator().manual_seed(44),mode=mode,
        mc_samples=3,committee_size=3)
    assert 0<=result["accuracy_fraction"]<=1
    assert torch.equal(model.weight,optimizer.mean["weight"])
    for field in ("std","initial_variance","mean"):
        for key in saved[field]:
            assert torch.equal(getattr(optimizer,field)[key],saved[field][key])


def test_historical_evaluation_is_invariant_to_declared_mode_order():
    model=torch.nn.Linear(1,2,bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.],[-1.]]))
    opt=OriginalBGDAdapter(model,BGDConfig(
        std_init=.2,mean_eta=1.,mc_samples=1,prediction_samples=2))
    heldout=[(torch.ones(5,1),torch.zeros(5,dtype=torch.long))]
    a=historical_eval_modes(model,opt,heldout,device=torch.device("cpu"),
        seed=33,modes=("test_mc","agg_softmax"),mc_samples=5,batch_size=2)
    b=historical_eval_modes(model,opt,heldout,device=torch.device("cpu"),
        seed=33,modes=("agg_softmax","test_mc"),mc_samples=5,batch_size=2)
    for mode in ("test_mc","agg_softmax"):
        assert a["results"][mode]==b["results"][mode]
    assert model.training


def test_mode_validation_rejects_invalid_or_duplicate_rules():
    model=FixedDrawLogits([[2.,0.]])
    for mode in ("future_oracle","",None):
        with pytest.raises(ValueError):
            historical_batch_scores(
                model,FixedPosterior(),
                torch.zeros(1,1),torch.tensor([0]),
                torch.Generator().manual_seed(1),
                mode=mode,mc_samples=1,committee_size=1)
    with pytest.raises(ValueError,match="declared and distinct"):
        historical_eval_modes(model,FixedPosterior(),
            [(torch.ones(1,1),torch.zeros(1,dtype=torch.long))],
            device=torch.device("cpu"),seed=1,
            modes=("map","map"))
