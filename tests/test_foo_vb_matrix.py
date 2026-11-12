"""Standalone source-oriented FOO-VB optimizer tests."""
import copy
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import torch
import torch.nn.functional as F
import pytest
from drift_aware_bgd.foo_vb_matrix import MatrixFOOVB
from drift_aware_bgd.foo_vb_math import (
    matrix_normal_mean_update, relative_fixed_point_residual)


def pair(k=2):
    torch.manual_seed(111)
    net=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.ReLU(),torch.nn.Linear(4,2))
    return net,MatrixFOOVB(net,mc_samples=k)


def authors():
    p=Path(__file__).resolve().parents[1]/"upstream"/"foo_vb_original"/"utils.py"
    spec=importlib.util.spec_from_file_location("_original_foo_utils",p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def put_grad(opt,scale):
    for l in opt.layers:
        l.module.weight.grad=torch.full_like(l.module.weight,scale)
        l.module.bias.grad=torch.full_like(l.module.bias,scale/2)


def test_author_gradient_contractions_and_fixed_point_update():
    _,opt=pair()
    original=authors()
    args=SimpleNamespace(train_mc_iters=2)
    for k in range(2):
        phi=opt.sample_into_model(torch.Generator().manual_seed(9+k))
        put_grad(opt,.01*(k+1))
        gradients=[torch.cat([l.module.weight.grad,
                              l.module.bias.grad[:,None]],1)*5 for l in opt.layers]
        avg=[l.avg_g.clone() for l in opt.layers]
        ea=[l.ea.clone() for l in opt.layers]
        eb=[l.eb.clone() for l in opt.layers]
        original.aggregate_grads(args,avg,gradients)
        original.aggregate_e_a(args,ea,gradients,[l.b for l in opt.layers],
                               [phi[l.name] for l in opt.layers])
        original.aggregate_e_b(args,eb,gradients,[l.a for l in opt.layers],
                               [phi[l.name] for l in opt.layers])
        opt.accumulate(phi,5)
        for i,l in enumerate(opt.layers):
            torch.testing.assert_close(l.avg_g,avg[i],rtol=1e-6,atol=1e-7)
            torch.testing.assert_close(l.ea,ea[i],rtol=1e-6,atol=1e-7)
            torch.testing.assert_close(l.eb,eb[i],rtol=1e-6,atol=1e-7)
    state=copy.deepcopy(opt.state_dict())
    opt.step()
    for l in opt.layers:
        s=state["layers"][l.name]
        torch.testing.assert_close(l.mean,matrix_normal_mean_update(
            s["mean"],s["a"],s["b"],s["avg_g"]),rtol=1e-5,atol=1e-6)
        assert relative_fixed_point_residual(l.a,s["a"]@s["a"].T,s["ea"])<1e-5
        assert relative_fixed_point_residual(l.b,s["b"]@s["b"].T,s["eb"])<1e-5


def test_later_layer_error_is_failure_atomic():
    _,opt=pair(k=1)
    phi=opt.sample_into_model(torch.Generator().manual_seed(11))
    put_grad(opt,.01)
    opt.layers[-1].module.bias.grad=None
    with pytest.raises(RuntimeError,match="missing complete"):
        opt.accumulate(phi,8)
    assert opt.mc_taken==0
    assert all(not torch.any(l.avg_g) for l in opt.layers)
    put_grad(opt,.01)
    opt.accumulate(phi,8)
    before={l.name:l.mean.clone() for l in opt.layers}
    opt.layers[-1].a.zero_()
    with pytest.raises(ValueError,match="positive definite"):
        opt.step()
    assert opt.mc_taken==1
    for l in opt.layers:
        torch.testing.assert_close(l.mean,before[l.name])


def test_real_small_cross_entropy_training_checkpoint_replay():
    model,opt=pair()
    x=torch.randn(6,3,generator=torch.Generator().manual_seed(30))
    y=torch.randint(0,2,(6,),generator=torch.Generator().manual_seed(31))
    def train(m,o,rng):
        for _ in range(2):
            phi=o.sample_into_model(rng)
            m.zero_grad(set_to_none=True)
            F.cross_entropy(m(x),y).backward()
            o.accumulate(phi,len(y))
        o.step()
    rng=torch.Generator().manual_seed(101)
    train(model,opt,rng)
    state=copy.deepcopy(opt.state_dict())
    rng_state=rng.get_state().clone()
    train(model,opt,rng)
    final=opt.copy_posterior()
    new_model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.ReLU(),
                                  torch.nn.Linear(4,2))
    restored=MatrixFOOVB(new_model,mc_samples=2)
    restored.load_state_dict(state)
    replay=torch.Generator().manual_seed(1)
    replay.set_state(rng_state)
    train(new_model,restored,replay)
    for name in final:
        for field in ("mean","a","b"):
            torch.testing.assert_close(final[name][field],
                                       restored.copy_posterior()[name][field],
                                       rtol=1e-6,atol=1e-6)


def test_unsupported_non_matrix_layer_is_rejected():
    with pytest.raises(ValueError):
        MatrixFOOVB(torch.nn.Linear(3,2,bias=False))



def test_matrix_normal_kl_zero_and_mean_shift():
    model, opt = pair(k=1)
    old=opt.copy_posterior()
    assert opt.kl_from(old,per_parameter=False) == pytest.approx(0,abs=1e-7)
    layer=opt.layers[0]
    delta=torch.full_like(layer.mean,0.02)
    layer.mean.add_(delta)
    # Covariances equal: KL = 1/2 || B^-1 Delta A^-T ||_F^2
    d64=delta.double()
    expected=0.5*torch.linalg.solve(
        layer.a.double(),
        torch.linalg.solve(layer.b.double(),d64).T).T.square().sum().item()
    assert opt.kl_from(old,per_parameter=False)==pytest.approx(expected,abs=2e-6)


def test_matrix_normal_kl_matches_explicit_dense_kronecker_gaussian():
    torch.manual_seed(22)
    model=torch.nn.Linear(3,2)
    opt=MatrixFOOVB(model,mc_samples=1)
    layer=opt.layers[0]
    before=opt.copy_posterior()
    def positive_matrix(n):
        t=torch.randn(n,n,dtype=torch.float64)
        return (t@t.T+torch.eye(n,dtype=torch.float64)).float()
    layer.a.copy_(positive_matrix(layer.a.shape[0]))
    layer.b.copy_(positive_matrix(layer.b.shape[0]))
    layer.mean.add_(0.1*torch.randn_like(layer.mean))
    old=before[layer.name]
    ma=old["mean"].double()
    na=layer.mean.double()
    ao,bo=old["a"].double(),old["b"].double()
    an,bn=layer.a.double(),layer.b.double()
    covariance_old=torch.kron(ao@ao.T,bo@bo.T)
    covariance_new=torch.kron(an@an.T,bn@bn.T)
    vec_delta=(ma-na).T.contiguous().reshape(-1)
    k=vec_delta.numel()
    expected=0.5*(
        torch.trace(torch.linalg.solve(covariance_new,covariance_old)) +
        torch.dot(vec_delta,torch.linalg.solve(covariance_new,vec_delta)) -
        k +
        torch.linalg.slogdet(covariance_new).logabsdet -
        torch.linalg.slogdet(covariance_old).logabsdet)
    assert opt.kl_from(before,per_parameter=False)==pytest.approx(
        float(expected),rel=1e-5,abs=1e-5)
    assert opt.kl_from(before)==pytest.approx(float(expected)/k,rel=1e-5)


def test_matrix_normal_kl_rejects_bad_posterior_factors():
    _,opt=pair()
    before=opt.copy_posterior()
    name=opt.layers[0].name
    before[name]["a"].zero_()
    with pytest.raises((ValueError,torch.linalg.LinAlgError)):
        opt.kl_from(before)
