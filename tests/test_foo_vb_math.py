"""Core matrix FOO-VB identities; no claimed end-to-end baseline."""
import pytest
import torch
from drift_aware_bgd.foo_vb_math import (
    solve_matrix_equation, matrix_normal_sample,
    matrix_normal_mean_update, relative_fixed_point_residual,
)


@pytest.mark.parametrize("n", [2,3,8,16])
def test_fixed_point_residual(n):
    g = torch.Generator().manual_seed(100+n)
    r = torch.randn(n,n,dtype=torch.double,generator=g)
    v = r@r.T + 0.2*torch.eye(n,dtype=torch.double)
    e = torch.randn(n,n,dtype=torch.double,generator=g)*0.2
    x = solve_matrix_equation(v,e,preserve_input_dtype=True)
    assert relative_fixed_point_residual(x,v,e)<1e-9
    assert solve_matrix_equation(v.float(),e.float()).dtype==torch.float32


def test_matrix_normal_sampling_matches_original_formula():
    mean=torch.ones(2,3)
    a=torch.diag(torch.tensor([0.2,0.3,0.4]))
    b=torch.diag(torch.tensor([0.5,0.6]))
    noise=torch.arange(6,dtype=torch.float32).reshape(2,3)
    torch.testing.assert_close(matrix_normal_sample(mean,a,b,noise),
                               mean+b@noise@a.T,atol=0,rtol=0)


def test_mean_update_matches_original_covariance_rule():
    m=torch.ones(2,3)
    a=torch.diag(torch.tensor([0.2,0.3,0.4]))
    b=torch.diag(torch.tensor([0.5,0.6]))
    g=torch.ones_like(m)*0.1
    torch.testing.assert_close(matrix_normal_mean_update(m,a,b,g),
                               m-(b@b.T)@g@(a@a.T),atol=0,rtol=0)


def test_solver_rejects_singular_and_nonsymmetric_matrices():
    with pytest.raises(ValueError,match="positive definite"):
        solve_matrix_equation(torch.diag(torch.tensor([1.,0.])),torch.eye(2))
    with pytest.raises(ValueError,match="symmetric"):
        solve_matrix_equation(torch.tensor([[1.,2.],[0.,1.]]),torch.eye(2))


def test_solver_accepts_roundoff_asymmetric_float32_gram_matrix():
    torch.manual_seed(18)
    factor=torch.randn(8,8)
    v=factor@factor.T
    # Model the last-bit asymmetry observed in float32 Gram products on two
    # supported fleet hosts.  It is within the input-dtype rounding envelope.
    v[0,1]+=2*torch.finfo(v.dtype).eps*max(1.,float(v.abs().max()))
    e=torch.zeros_like(v)
    x=solve_matrix_equation(v,e)
    assert torch.isfinite(x).all()
    assert relative_fixed_point_residual(x,v,e)<1e-5
