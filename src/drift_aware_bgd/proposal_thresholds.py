"""Offline, source-independent false-alarm calibration for three-signal CUSUM.

Normalizer parameters and alarm thresholds must be selected on disjoint
stationary-validation streams. This module NEVER reads hidden task labels or
scientific test outcomes. The predeclared candidate grid favors the least
conservative threshold that meets the stationary alarm budget.
"""
from __future__ import annotations
from dataclasses import replace
import math

from .config import DetectorConfig
from .proposal_detector import ThreeSignalCUSUM


DEFAULT_KAPPAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
DEFAULT_HIGHS = (3.0, 5.0, 10.0, 20.0, 40.0, 80.0, 100.0)


def one_sided_binomial_upper(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact binomial upper confidence limit, conditional on IID alarms.

    This is DESCRIPTIVE ONLY: CUSUM alarms may be temporally dependent. The
    bound does not certify a real-world false alarm rate. Report it alongside
    empirical per-run counts; do not use test data to select thresholds.
    """
    if (isinstance(k, bool) or isinstance(n, bool) or
            not isinstance(k, int) or not isinstance(n, int) or
            not 0 <= k <= n or n < 1 or
            not math.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("Invalid binomial confidence calculation")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(alpha) / n)
    target = math.log(alpha)
    lower, upper = k/n, 1.0
    for _ in range(65):
        p = (lower + upper)/2
        if p >= 1.0:
            upper = p
            continue
        logs = [
            math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)
            + i*math.log(p)+(n-i)*math.log1p(-p)
            for i in range(k+1)
        ]
        peak = max(logs)
        log_cdf = peak + math.log(sum(math.exp(v-peak) for v in logs))
        if log_cdf > target:
            lower = p
        else:
            upper = p
    return upper


def _uncertainty_label(k: int, n: int) -> dict:
    return {
        "iid_binomial_95pct_upper_per_1000":
            1000*one_sided_binomial_upper(k, n),
        "confidence_interpretation":
            "IID-Bernoulli benchmark only; dependent CUSUM alarms invalidate a "
            "distribution-free coverage guarantee. Empirical holdout rate "
            "is not a population false-alarm guarantee.",
    }


def replay_stationary_alarm_rate(rows: list[dict], cfg: DetectorConfig) -> dict:
    """Replay exactly the production detector's observe() on lagged diagnostics."""
    if not rows:
        raise ValueError("No stationary validation observations")
    cfg.validate()
    if cfg.mode != "proposal_cusum" or not cfg.enabled:
        raise ValueError("Replay requires enabled proposal CUSUM and frozen normalizers")
    eligible_steps = len(rows)-cfg.warmup_steps
    if eligible_steps < 1:
        raise ValueError("Stationary replay needs post-warmup observations")
    detector = ThreeSignalCUSUM(cfg)
    alarms = 0
    active_steps = 0
    total_volatility = 0.0
    longest_active = 0
    active_streak = 0
    for expected_step, row in enumerate(rows, 1):
        if row.get("step") != expected_step:
            raise ValueError("Non-contiguous replay steps")
        kl = row.get("lagged_posterior_kl")
        conflict = row.get("lagged_gradient_conflict")
        if kl is not None:
            if not math.isfinite(float(kl)) or float(kl) < -1e-7:
                raise ValueError("Invalid lagged KL")
            detector.last_kl = float(kl)
        else:
            detector.last_kl = None
        if conflict is not None:
            if not math.isfinite(float(conflict)):
                raise ValueError("Invalid lagged gradient conflict")
            detector.last_conflict = float(conflict)
        else:
            detector.last_conflict = None
        observed = detector.observe(float(row["prequential_nll"]))
        alarms += int(observed.alarm)
        active_steps += int(observed.active)
        total_volatility += float(observed.volatility)
        active_streak = active_streak+1 if observed.active else 0
        longest_active = max(longest_active, active_streak)
    return {"alarms": alarms, "steps": len(rows),
            "excluded_warmup_steps": cfg.warmup_steps,
            "eligible_steps": eligible_steps,
            "false_alarms_per_1000": alarms * 1000.0 / eligible_steps,
            "active_steps": active_steps,
            "active_fraction": active_steps / eligible_steps,
            "mean_volatility": total_volatility / eligible_steps,
            "longest_active_streak": longest_active,
            **_uncertainty_label(alarms, eligible_steps)}


def select_stationary_cusum_thresholds(
    rows: list[dict], calibration: dict, base: DetectorConfig,
    target_false_alarms_per_1000: float = 1.0,
    max_stationary_active_fraction: float = 0.05,
    kappas: tuple[float, ...] = DEFAULT_KAPPAS,
    highs: tuple[float, ...] = DEFAULT_HIGHS,
) -> dict:
    """Prespecified search sorted from permissive to conservative controls.

    Selection optimizes the *stationary false-alarm constraint*, not a
    scientific held-out test metric or an adaptation outcome.
    """
    if not math.isfinite(target_false_alarms_per_1000) or not (
            0 <= target_false_alarms_per_1000 <= 1000):
        raise ValueError("Invalid false-alarm budget")
    if not math.isfinite(max_stationary_active_fraction) or not (
            0 <= max_stationary_active_fraction <= 1):
        raise ValueError("Invalid stationary detector occupancy budget")
    if not kappas or not highs:
        raise ValueError("CUSUM calibration grid cannot be empty")
    tested = []
    for kappa in sorted(set(float(x) for x in kappas)):
        for high in sorted(set(float(x) for x in highs)):
            if not (0 <= kappa < base.cusum_max and
                    base.cusum_low < high <= base.cusum_max):
                raise ValueError("Candidate violates CUSUM allowed parameter bounds")
            candidate = replace(base, enabled=True, mode="proposal_cusum",
                                calibration=calibration, cusum_kappa=kappa,
                                cusum_high=high, thresholds_calibrated=False)
            observation = replay_stationary_alarm_rate(rows, candidate)
            tested.append({"cusum_kappa": kappa, "cusum_low": base.cusum_low,
                           "cusum_high": high, **observation})
    feasible = [v for v in tested
                if (v["false_alarms_per_1000"] <= target_false_alarms_per_1000 and
                    v["active_fraction"] <= max_stationary_active_fraction)]
    if not feasible:
        raise ValueError("No CUSUM candidate meets stationary alarm and occupancy budgets")
    chosen = min(feasible, key=lambda v: (v["cusum_kappa"], v["cusum_high"]))
    return {
        "calibrated": True,
        "claim_scope": "Empirical stationary holdout threshold selection only",
        "target_false_alarms_per_1000": target_false_alarms_per_1000,
        "max_stationary_active_fraction": max_stationary_active_fraction,
        "selected": chosen,
        "selection_rule": "smallest kappa, then smallest high among feasible candidates",
        "candidate_count": len(tested),
        "candidate_grid": {"kappa": list(kappas), "high": list(highs)},
        "all_candidates": tested,
    }



def fit_disjoint_cusum_thresholds(
    runs: list[list[dict]], calibration: dict, base: DetectorConfig,
    target_false_alarms_per_1000: float = 1.0,
    max_stationary_active_fraction: float = 0.05,
    kappas: tuple[float, ...] = DEFAULT_KAPPAS,
    highs: tuple[float, ...] = DEFAULT_HIGHS,
) -> dict:
    """Reset the detector on every independent validation replicate."""
    if not runs or not all(runs):
        raise ValueError("No disjoint stationary threshold runs")
    if not math.isfinite(max_stationary_active_fraction) or not (
            0 <= max_stationary_active_fraction <= 1):
        raise ValueError("Invalid stationary detector occupancy budget")
    if not math.isfinite(target_false_alarms_per_1000) or not (
            0 <= target_false_alarms_per_1000 <= 1000):
        raise ValueError("Invalid stationary false-alarm budget")
    tested = []
    total_steps = sum(len(run) for run in runs)
    total_eligible = total_steps - len(runs)*base.warmup_steps
    if total_eligible < 1 or any(len(run) <= base.warmup_steps for run in runs):
        raise ValueError("Each stationary holdout needs post-warmup observations")
    for kappa in sorted(set(kappas)):
        for high in sorted(set(highs)):
            if not (0 <= kappa < base.cusum_max and
                    base.cusum_low < high <= base.cusum_max):
                raise ValueError("Invalid CUSUM threshold grid")
            candidate = replace(base, enabled=True, mode="proposal_cusum",
                                calibration=calibration, cusum_kappa=kappa,
                                cusum_high=high, thresholds_calibrated=False)
            per_run = [replay_stationary_alarm_rate(run, candidate)
                       for run in runs]
            n_alarms = sum(row["alarms"] for row in per_run)
            n_active = sum(row["active_steps"] for row in per_run)
            tested.append({"cusum_kappa": float(kappa), "cusum_low": base.cusum_low,
                           "cusum_high": float(high), "alarms": n_alarms,
                           "steps": total_steps, "eligible_steps": total_eligible,
                           "false_alarms_per_1000": n_alarms*1000.0/total_eligible,
                           "active_steps": n_active,
                           "active_fraction": n_active/total_eligible,
                           "per_run": per_run,
                           **_uncertainty_label(n_alarms, total_eligible)})
    feasible = [r for r in tested
                if (r["false_alarms_per_1000"] <= target_false_alarms_per_1000 and
                    r["active_fraction"] <= max_stationary_active_fraction)]
    if not feasible:
        raise ValueError("No stationary CUSUM candidate meets alarm and occupancy budgets")
    chosen = min(feasible, key=lambda r: (r["cusum_kappa"], r["cusum_high"]))
    return {"calibrated": True,
            "claim_scope": "Empirical stationary holdout threshold selection only",
            "stationary_holdout_run_count": len(runs),
            "stationary_holdout_total_steps": total_steps,
            "stationary_holdout_eligible_steps": total_eligible,
            "target_false_alarms_per_1000": target_false_alarms_per_1000,
            "max_stationary_active_fraction": max_stationary_active_fraction,
            "selected": chosen, "candidate_count": len(tested),
            "candidate_grid": {"kappa": list(kappas), "high": list(highs)},
            "selection_rule": "smallest kappa, then smallest high meeting holdout alarm constraint",
            "all_candidates": tested}
