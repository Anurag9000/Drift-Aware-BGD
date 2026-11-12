"""Source-consistent VBS stay/jump hypothesis scores and diversified pruning.

Matches the neural VBS helper's candidate order:
[stay(parent0), jump(parent0), stay(parent1), jump(parent1), ...]
The source-inspired score is a conditional Bernoulli probability obtained
from each ELBO difference, NOT a raw likelihood ranking or a CUSUM.
"""
from __future__ import annotations
import itertools
import math
import numpy as np


def _logsigmoid(x: float) -> float:
    if not math.isfinite(x):
        raise ValueError("Nonfinite VBS change-model log odds")
    return -math.log1p(math.exp(-x)) if x >= 0 else x-math.log1p(math.exp(x))


def branch_log_scores(
    parent_log_scores: list[float], candidate_elbos: list[float],
    *, jump_bias: float = 0.0,
) -> list[float]:
    """Return source-equivalent cumulative score for each stay/jump child."""
    if not math.isfinite(jump_bias):
        raise ValueError("VBS bias must be finite")
    if (not parent_log_scores or
            len(candidate_elbos) != 2*len(parent_log_scores)):
        raise ValueError("Expected two candidate ELBOs per VBS parent")
    scores=[]
    for i,parent in enumerate(parent_log_scores):
        stay,jump = candidate_elbos[2*i:2*i+2]
        if not all(math.isfinite(x) for x in (parent,stay,jump)):
            raise ValueError("Nonfinite VBS source scores or ELBO")
        odds=jump-stay+jump_bias
        scores.extend((parent+_logsigmoid(-odds),
                       parent+_logsigmoid(odds)))
    return scores


def diverse_beam_indices(
    scores: list[float], *, beam_size: int,
    discard_fraction: float=1.0/3.0,
) -> list[int]:
    """Same combinatorial parent-diversity policy as authors' VBS.

    The scores contain interleaved child pairs, with each pair sharing one
    parent. The original code first keeps top scores up to a configurable
    fraction, then maximizes the number of represented parents, then chooses
    the maximum-scoring subset under that diversity constraint.
    """
    if (isinstance(beam_size,bool) or not isinstance(beam_size,int)
            or beam_size<1 or not (0<discard_fraction<0.5)):
        raise ValueError("Invalid VBS beam size or discard fraction")
    values=np.asarray(scores,dtype=np.float64)
    if values.ndim!=1 or len(values)==0 or len(values)%2:
        raise ValueError("VBS selection needs interleaved candidate pairs")
    if len(values)//2 > beam_size:
        raise ValueError("Number of parents exceeds beam capacity")
    if not np.isfinite(values).all():
        raise ValueError("VBS hypothesis scores must be finite")
    if beam_size>=len(values):
        return list(range(len(values)))
    keep=min(len(values),round((1-discard_fraction)*(2*beam_size)))
    candidates=np.argsort(-values)[:keep].tolist()
    n=min(beam_size,len(candidates))
    max_parents=min(beam_size,len({i//2 for i in candidates}))
    best=None
    best_score=-math.inf
    for combo in itertools.combinations(candidates,n):
        if len({i//2 for i in combo})==max_parents:
            total=sum(scores[i] for i in combo)
            if total>best_score:
                best_score=total
                best=list(combo)
    if best is None:
        raise RuntimeError("No feasible VBS diversified beam")
    return best


def normalized_beam_weights(scores: list[float]) -> list[float]:
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("Invalid VBS beam weights")
    z=max(scores)
    weights=[math.exp(x-z) for x in scores]
    denominator=sum(weights)
    return [value/denominator for value in weights]
