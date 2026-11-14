"""Fail-before-allocation feasibility checks for experimental matrix FOO-VB.

A matrix-normal posterior uses two dense square factors per trainable
Linear layer (augmented input and output). SVD/fixed-point solves scale
roughly cubically with factor dimension. These guards protect experiments
from accidental massive allocations; they are not measured GPU runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
from torch import nn


MAX_FACTOR_DIM = 2048
MAX_FACTOR_ELEMENTS = 8_000_000


@dataclass(frozen=True)
class MatrixFactorFeasibility:
    linear_layers: int
    parameter_elements: int
    factor_elements: int
    largest_factor_dimension: int
    cubic_solve_proxy: int
    fp32_factor_bytes: int
    safe: bool
    problems: tuple[str,...]


def assess_foo_vb_model(
    model: nn.Module,
    *, max_factor_dim: int=MAX_FACTOR_DIM,
    max_factor_elements: int=MAX_FACTOR_ELEMENTS,
) -> MatrixFactorFeasibility:
    if (not isinstance(max_factor_dim,int) or isinstance(max_factor_dim,bool) or
            max_factor_dim<2 or
            not isinstance(max_factor_elements,int) or
            isinstance(max_factor_elements,bool) or max_factor_elements<1):
        raise ValueError("Invalid FOO-VB feasibility bounds")
    active={name:p for name,p in model.named_parameters() if p.requires_grad}
    supported=set()
    linear_count,element_count,largest,cubic=0,0,0,0
    problems=[]
    for name,module in model.named_modules():
        if not isinstance(module,nn.Linear):
            continue
        weight,bias=module.weight,module.bias
        if (bias is None or not weight.requires_grad or
                not bias.requires_grad):
            problems.append(f"Linear layer {name!r} lacks trainable weight/bias")
            continue
        prefix=name+"." if name else ""
        supported.update((prefix+"weight",prefix+"bias"))
        if weight.dtype not in (torch.float32,torch.float64):
            problems.append(f"Unsupported FOO-VB tensor dtype in {name!r}")
        rows,cols=weight.shape
        dimension=cols+1
        largest=max(largest,dimension,rows)
        linear_count+=1
        element_count+=(dimension*dimension+rows*rows)
        cubic+=(dimension**3+rows**3)
    if not linear_count:
        problems.append("No supported trainable dense Linear layers")
    if supported != set(active):
        problems.append(
            "Trainable non-linear parameters unsupported: " +
            ", ".join(sorted(set(active)-supported)))
    if largest>max_factor_dim:
        problems.append(f"Factor dimension {largest} exceeds {max_factor_dim}")
    if element_count>max_factor_elements:
        problems.append(
            f"Factor elements {element_count} exceed {max_factor_elements}")
    return MatrixFactorFeasibility(
        linear_layers=linear_count,
        parameter_elements=sum(p.numel() for p in active.values()),
        factor_elements=element_count,
        largest_factor_dimension=largest,
        cubic_solve_proxy=cubic,
        fp32_factor_bytes=4*element_count,
        safe=not problems,
        problems=tuple(problems),
    )


def require_foo_vb_feasible(model: nn.Module) -> MatrixFactorFeasibility:
    report=assess_foo_vb_model(model)
    if not report.safe:
        raise ValueError("Matrix FOO-VB feasibility preflight failed: " +
                         "; ".join(report.problems))
    return report
