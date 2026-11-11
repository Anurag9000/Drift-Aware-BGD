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


def replay_stationary_alarm_rate(rows: list[dict], cfg: DetectorConfig) -> dict:
    """Replay exactly the production detector's observe() on lagged diagnostics."""
    if not rows:
        raise ValueError("No stationary validation observations")
    cfg.validate()
    if cfg.mode != "proposal_cusum" or not cfg.enabled:
        raise ValueError("Replay requires enabled proposal CUSUM and frozen normalizers")
    detector = ThreeSignalCUSUM(cfg)
    alarms = 0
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
    return {"alarms": alarms, "steps": len(rows),
            "false_alarms_per_1000": alarms * 1000.0 / len(rows)}


def select_stationary_cusum_thresholds(
    rows: list[dict], calibration: dict, base: DetectorConfig,
    target_false_alarms_per_1000: float = 1.0,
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
                if v["false_alarms_per_1000"] <= target_false_alarms_per_1000]
    if not feasible:
        raise ValueError("No CUSUM threshold candidate meets stationary false-alarm budget")
    chosen = min(feasible, key=lambda v: (v["cusum_kappa"], v["cusum_high"]))
    return {
        "calibrated": True,
        "target_false_alarms_per_1000": target_false_alarms_per_1000,
        "selected": chosen,
        "selection_rule": "smallest kappa, then smallest high among feasible candidates",
        "candidate_count": len(tested),
        "candidate_grid": {"kappa": list(kappas), "high": list(highs)},
        "all_candidates": tested,
    }



def fit_disjoint_cusum_thresholds(
    runs: list[list[dict]], calibration: dict, base: DetectorConfig,
    target_false_alarms_per_1000: float = 1.0,
    kappas: tuple[float, ...] = DEFAULT_KAPPAS,
    highs: tuple[float, ...] = DEFAULT_HIGHS,
) -> dict:
    """Reset the detector on every independent validation replicate."""
    if not runs or not all(runs):
        raise ValueError("No disjoint stationary threshold runs")
    if not math.isfinite(target_false_alarms_per_1000) or not (
            0 <= target_false_alarms_per_1000 <= 1000):
        raise ValueError("Invalid stationary false-alarm budget")
    tested = []
    total_steps = sum(len(run) for run in runs)
    for kappa in sorted(set(kappas)):
        for high in sorted(set(highs)):
            if not (0 <= kappa < base.cusum_max and
                    base.cusum_low < high <= base.cusum_max):
                raise ValueError("Invalid CUSUM threshold grid")
            candidate = replace(base, enabled=True, mode="proposal_cusum",
                                calibration=calibration, cusum_kappa=kappa,
                                cusum_high=high, thresholds_calibrated=False)
            n_alarms = sum(replay_stationary_alarm_rate(run, candidate)["alarms"]
                           for run in runs)
            tested.append({"cusum_kappa": float(kappa), "cusum_low": base.cusum_low,
                           "cusum_high": float(high), "alarms": n_alarms,
                           "steps": total_steps,
                           "false_alarms_per_1000": n_alarms*1000.0/total_steps})
    feasible = [r for r in tested
                if r["false_alarms_per_1000"] <= target_false_alarms_per_1000]
    if not feasible:
        raise ValueError("No stationary CUSUM candidate meets the declared alarm budget")
    chosen = min(feasible, key=lambda r: (r["cusum_kappa"], r["cusum_high"]))
    return {"calibrated": True,
            "target_false_alarms_per_1000": target_false_alarms_per_1000,
            "selected": chosen, "candidate_count": len(tested),
            "candidate_grid": {"kappa": list(kappas), "high": list(highs)},
            "selection_rule": "smallest kappa, then smallest high meeting holdout alarm constraint",
            "all_candidates": tested}
