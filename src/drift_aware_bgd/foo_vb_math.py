"""Modern double-precision numerical primitives for source-original matrix FOO-VB.

These implement the original equations without modifying its MIT-licensed
source. NOT a complete optimizer or a validated baseline implementation.
"""
from __future__ import annotations
import math
import os
import torch


@torch.no_grad()
def solve_matrix_equation(v_mat, e_mat, *, preserve_input_dtype=False):
    """Solve X X^T + V E X^T - V = 0 by symmetric roots and SVD polar factor."""
    if (v_mat.ndim != 2 or v_mat.shape[0] != v_mat.shape[1] or
            e_mat.shape != v_mat.shape):
        raise ValueError("V and E must be identically shaped square matrices")
    if not (torch.isfinite(v_mat).all() and torch.isfinite(e_mat).all()):
        raise FloatingPointError("Nonfinite matrix fixed-point input")
    # Consumer GPUs run float64 eigendecompositions many times slower than the
    # CPU. Setting DRIFT_BGD_FOO_SOLVER_DEVICE=cpu moves only this solve.
    solver = os.environ.get("DRIFT_BGD_FOO_SOLVER_DEVICE", "").strip()
    if solver not in {"", "cpu"}:
        raise ValueError("DRIFT_BGD_FOO_SOLVER_DEVICE must be unset or 'cpu'")
    v = v_mat.double()
    e = e_mat.double()
    if solver:
        v, e = v.cpu(), e.cpu()
    # V is formed as A @ A.T in the optimizer.  A float32 GEMM may leave
    # roundoff-sized antisymmetric residue, which must not be judged using a
    # float64 tolerance after conversion.  Admit only a dimension-scaled
    # bound from the input dtype, then project that residue back to the exact
    # symmetric covariance represented by the Gram matrix.
    input_eps = torch.finfo(v_mat.dtype).eps
    scale = v.abs().amax().clamp_min(1.0)
    symmetry_tol = scale * (4 * max(1, v.shape[0]) * input_eps)
    if bool((v-v.T).abs().amax() > symmetry_tol):
        raise ValueError("V must be symmetric")
    v = 0.5*(v+v.T)
    eigv, _ = torch.linalg.eigh(v)
    if bool((eigv <= 0).any()):
        raise ValueError("V must be positive definite")
    ve = v @ e
    b = v + 0.25*(ve @ ve.T)
    lam, u = torch.linalg.eigh(0.5*(b+b.T))
    if bool((lam <= 0).any()):
        raise ValueError("B must be positive definite")
    sqrt = lam.sqrt()
    l = (u*sqrt.unsqueeze(0)) @ u.T
    invl = (u*sqrt.reciprocal().unsqueeze(0)) @ u.T
    uu, _, vh = torch.linalg.svd(invl @ ve, full_matrices=False)
    x = l @ (uu @ vh) - 0.5*ve
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite matrix-equation output")
    return x.to(device=v_mat.device,
                dtype=v_mat.dtype if preserve_input_dtype else torch.float32)


@torch.no_grad()
def matrix_normal_sample(mean, a, b, noise):
    """Sample matrix-normal W = M + B Phi A^T."""
    if mean.ndim != 2 or noise.shape != mean.shape:
        raise ValueError("FOO-VB matrix/noise shape mismatch")
    rows, cols = mean.shape
    if a.shape != (cols, cols) or b.shape != (rows, rows):
        raise ValueError("FOO-VB covariance-factor shape mismatch")
    return mean + b @ noise @ a.T


@torch.no_grad()
def matrix_normal_mean_update(mean, a, b, expected_gradient, eta=1.0):
    """Original FOO-VB M+ = M - eta*(B B^T)*E[grad]*(A A^T)."""
    if mean.ndim != 2 or expected_gradient.shape != mean.shape:
        raise ValueError("FOO-VB matrix/gradient shape mismatch")
    rows, cols = mean.shape
    if a.shape != (cols, cols) or b.shape != (rows, rows):
        raise ValueError("FOO-VB factor shape mismatch")
    if not math.isfinite(float(eta)) or eta <= 0:
        raise ValueError("FOO-VB eta must be positive finite")
    return mean - eta*(b@b.T)@expected_gradient@(a@a.T)


@torch.no_grad()
def relative_fixed_point_residual(x, v, e):
    """Dimensionless norm of XX^T+VEX^T-V, using float64 diagnostics."""
    x,v,e=x.double(),v.double(),e.double()
    return float(torch.linalg.matrix_norm(x@x.T+(v@e)@x.T-v) /
                 torch.linalg.matrix_norm(v).clamp_min(1e-30))
