"""Algebraic feasibility limits for exact two-sided paired sign-flip tests.

The smallest attainable two-sided p value with n nonzero paired observations
is 2^(1-n): both the all-positive and all-negative sign assignments are
necessarily at least as extreme as the observed absolute signed sum.

A minimum attainable p value is a test resolution bound, NOT statistical
power; the required seeds for convincing evidence may be substantially larger.
"""
from __future__ import annotations

import math


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def min_two_sided_signflip_p(pairs: int) -> float:
    """Sharp lower bound for exact absolute-sum sign-flip p values."""
    _positive_int(pairs, "pairs")
    return math.ldexp(1.0, 1-pairs)


def _minimum_pairs_for_threshold(alpha: float, factor: int) -> int:
    # Avoid rounding near power-of-two boundaries by verifying each candidate.
    n = 1
    while factor * min_two_sided_signflip_p(n) > alpha:
        n += 1
    return n


def signflip_resolution(pairs: int, family_size: int, *,
                        alpha: float = 0.05,
                        mc_iterations: int = 50000,
                        exact_max_n: int = 18) -> dict:
    """Check reachability of nominal and first Holm-adjusted significance.

    family_size counts actual confirmatory hypotheses, not seed-by-method
    execution cells. For S independent settings, K outcomes each, family_size
    is S*K (if those are all the prespecified hypotheses).
    """
    _positive_int(pairs, "pairs")
    _positive_int(family_size, "family_size")
    _positive_int(mc_iterations, "mc_iterations")
    if (isinstance(exact_max_n,bool) or not isinstance(exact_max_n,int)
            or not 1<=exact_max_n<=18):
        raise ValueError("exact_max_n must be an integer in [1,18]")
    if isinstance(alpha, bool) or not isinstance(alpha, (int,float)) or not (
            math.isfinite(alpha) and 0 < alpha < 1):
        raise ValueError("alpha must be strictly between zero and one")
    alpha=float(alpha)
    p_min=min_two_sided_signflip_p(pairs)
    # Holm's smallest adjusted p is at least m*min_i(p_i), capped at one.
    holm_floor=min(1.0,family_size*p_min)
    estimator_mode=("exact" if pairs<=exact_max_n else "monte_carlo")
    estimator_floor=(p_min if estimator_mode=="exact"
                     else max(p_min,1/(mc_iterations+1)))
    estimator_holm_floor=min(1.0,family_size*estimator_floor)
    return {
        "status": "mathematically_unreachable" if p_min > alpha
                  else "nominally_reachable_not_power_verified",
        "paired_seed_count":pairs,
        "hypothesis_family_size":family_size,
        "alpha":alpha,
        "minimal_two_sided_exact_p":p_min,
        "minimal_first_holm_adjusted_p":holm_floor,
        "estimator_mode":estimator_mode,
        "estimator_status":(
            "holm_resolution_reachable_not_power_verified"
            if family_size*estimator_floor<=alpha
            else "holm_rejection_impossible_at_current_resolution"),
        "exact_enumeration_max_pairs":exact_max_n,
        "minimal_estimator_p":estimator_floor,
        "minimal_estimator_first_holm_adjusted_p":estimator_holm_floor,
        "estimator_nominal_significance_possible":estimator_floor<=alpha,
        "estimator_holm_any_rejection_possible":family_size*estimator_floor<=alpha,
        "minimum_mc_iterations_first_holm":max(
            1,math.ceil(family_size/alpha)-1),
        "nominal_significance_possible":p_min <= alpha,
        "holm_any_rejection_possible":family_size*p_min <= alpha,
        "minimum_pairs_nominal":_minimum_pairs_for_threshold(alpha,1),
        "minimum_pairs_first_holm":_minimum_pairs_for_threshold(
            alpha,family_size),
        "smallest_mc_add_one_p":1/(mc_iterations+1),
        "mc_add_one_iterations":mc_iterations,
        "warning":(
            "These bounds describe mathematical p-value resolution, not "
            "statistical power or guaranteed significance. The Holm bound "
            "assumes this many hypotheses and exact two-sided sign-flip "
            "tests; the Monte Carlo estimator must never report below the "
            "exact minimum for its number of pairs. For Monte Carlo runs, "
            "the add-one p-value resolution can make a mathematically "
            "reachable Holm rejection computationally unattainable "
            "at the specified iteration count."),
    }
