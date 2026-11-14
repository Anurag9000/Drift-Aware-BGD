"""BGD checkpoint loads must be atomic and preserve original-source semantics."""
import copy

import pytest
import torch

from drift_aware_bgd.config import BGDConfig
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter


def _optimizer(backend):
    torch.manual_seed(100)
    model=torch.nn.Sequential(torch.nn.Linear(3,4),
                              torch.nn.Tanh(),torch.nn.Linear(4,2))
    cfg=BGDConfig(mc_samples=2,std_init=.06,mean_eta=1.)
    return model,backend(model,cfg)


def _same_state(left,right):
    assert set(left)==set(right)
    for key in ("mean","std","initial_variance","acc_g","acc_h","last_g"):
        assert left[key].keys()==right[key].keys()
        for name in left[key]:
            assert torch.equal(left[key][name],right[key][name]),(key,name)
    for key in ("mc_taken","last_diffusion","cumulative_diffusion"):
        assert left[key]==right[key]


@pytest.mark.parametrize("backend",[DiagonalBGD,OriginalBGDAdapter])
def test_optimizer_checkpoint_is_an_independent_tensor_snapshot(backend):
    model,opt=_optimizer(backend)
    saved=opt.state_dict()
    before=copy.deepcopy(saved)
    with torch.no_grad():
        for x in opt.std.values():
            x.mul_(.5)
    _same_state(saved,before)


@pytest.mark.parametrize("backend",[DiagonalBGD,OriginalBGDAdapter])
@pytest.mark.parametrize("corruption",[
    "bad_shape","bad_dtype","nan_mean","inf_gradient",
    "zero_std","negative_initial_variance","bad_mc",
    "negative_diffusion","missing_field","unexpected_field",
])
def test_corrupted_checkpoint_rejected_without_any_partial_changes(
        backend,corruption):
    model,opt=_optimizer(backend)
    before=opt.state_dict()
    model_before={k:v.detach().clone() for k,v in model.state_dict().items()}
    bad=copy.deepcopy(before)
    name=next(iter(bad["mean"]))
    if corruption=="bad_shape":
        bad["last_g"][name]=torch.ones((1,))
    elif corruption=="bad_dtype":
        bad["std"][name]=bad["std"][name].double()
    elif corruption=="nan_mean":
        bad["mean"][name].flatten()[0]=float("nan")
    elif corruption=="inf_gradient":
        bad["acc_h"][name].flatten()[0]=float("inf")
    elif corruption=="zero_std":
        bad["std"][name].zero_()
    elif corruption=="negative_initial_variance":
        bad["initial_variance"][name].fill_(-1.)
    elif corruption=="bad_mc":
        bad["mc_taken"]=opt.cfg.mc_samples+1
    elif corruption=="negative_diffusion":
        bad["cumulative_diffusion"]=-1.
    elif corruption=="missing_field":
        bad.pop("acc_h")
    elif corruption=="unexpected_field":
        bad["unknown"]="untrusted"
    with pytest.raises(ValueError):
        opt.load_state_dict(bad)
    _same_state(opt.state_dict(),before)
    assert all(torch.equal(model.state_dict()[n],v)
               for n,v in model_before.items())


@pytest.mark.parametrize("backend",[DiagonalBGD,OriginalBGDAdapter])
def test_checkpoint_roundtrip_restores_valid_posterior_and_gradient_accumulators(backend):
    model,opt=_optimizer(backend)
    rng=torch.Generator().manual_seed(500)
    noise=opt.sample_into_model(rng)
    for _,parameter in model.named_parameters():
        parameter.grad=torch.ones_like(parameter)
    opt.accumulate(noise,batch_size=7)
    checkpoint=opt.state_dict()
    model2=copy.deepcopy(model)
    restored=backend(model2,opt.cfg)
    restored.load_state_dict(checkpoint)
    _same_state(opt.state_dict(),restored.state_dict())
    for state_name in opt.mean:
        assert torch.equal(restored.mean[state_name],
                           dict(model2.named_parameters())[state_name])
