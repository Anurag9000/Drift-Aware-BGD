"""No-retuning *closed-loop* stationary VG-BGD safety audit.

Unlike passive CUSUM replay, these traces arise from active proposal-selective
variance diffusion. Never fit thresholds, use hidden environment labels, or
claim that a short stationary audit proves population-level calibration.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import math

from .config import RunConfig, DetectorConfig
from .proposal_detector import ThreeSignalCUSUM
from .proposal_calibration import stationary_reference_protocol
from .provenance import source_fingerprint
from .seed_splits import assert_reserved_seed_separation


def _verified_file(path: str | Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def audit_closed_loop_stationarity(
    calibration_path: str, passive_audit_path: str, run_dirs: list[str],
    output: str, *, min_runs: int = 2, min_steps: int = 2000,
    max_normalized_q: float = 0.05,
) -> dict:
    """Fail-closed empirical audit of ACTUAL stationary posterior feedback.

    Calibrated thresholds and passive audit are immutable inputs. The primary
    stationary safety criteria are:
      (1) alarm events / eligible minibatches <= frozen FPR budget,
      (2) detector active-time fraction <= frozen occupancy budget,
      (3) mean injected Q / (sigma0^2 * min(alpha,qmax)) <= max_normalized_q.
    (3) catches sub-alarm diffusion even if detector.active remains false.
    """
    if (not run_dirs or min_runs < 2 or min_steps < 1 or
            not math.isfinite(max_normalized_q) or
            not 0 <= max_normalized_q <= 1):
        raise ValueError("Invalid closed-loop audit requirements")
    frozen, frozen_sha = _verified_file(calibration_path)
    passive, passive_sha = _verified_file(passive_audit_path)
    fingerprint = source_fingerprint()
    if (frozen.get("method") != "proposal_cusum" or
            frozen.get("code_fingerprint") != fingerprint):
        raise ValueError("Frozen CUSUM source revision mismatch")
    if (passive.get("method") != "independent_cusum_stationary_audit" or
            passive.get("passed") is not True or
            passive.get("frozen_calibration_sha256") != frozen_sha or
            passive.get("code_fingerprint") != fingerprint):
        raise ValueError("Closed-loop audit requires a matching PASSED passive audit")
    selected = frozen.get("threshold_calibration") or {}
    if not selected.get("calibrated"):
        raise ValueError("Closed-loop detector must have calibrated thresholds")
    rate_budget = float(selected.get("target_false_alarms_per_1000", -1))
    occupancy_budget = float(selected.get("max_stationary_active_fraction", -1))
    if (not math.isfinite(rate_budget) or not 0 <= rate_budget <= 1000 or
            not math.isfinite(occupancy_budget) or
            not 0 <= occupancy_budget <= 1):
        raise ValueError("Missing frozen stationary alarm/occupancy budgets")
    threshold = selected.get("selected") or {}
    if not all(k in threshold for k in ("cusum_kappa","cusum_low","cusum_high")):
        raise ValueError("Frozen CUSUM threshold selection missing")
    source_protocol = frozen.get("stationary_reference_protocol")
    if not isinstance(source_protocol, dict):
        raise ValueError("Missing stationary source protocol provenance")
    signal_policy = frozen.get("signal_policy")
    if not isinstance(signal_policy, dict):
        raise ValueError("Missing frozen CUSUM signal policy")
    detector_cfg = replace(
        DetectorConfig(**{k: v for k,v in signal_policy.items() if v is not None}),
        enabled=True, mode="proposal_cusum", calibration=frozen["calibration"],
        cusum_kappa=threshold["cusum_kappa"],
        cusum_low=threshold["cusum_low"],
        cusum_high=threshold["cusum_high"])
    detector_cfg.validate()

    reserved_seeds = {41,42,43,44,45,901,9702,9710,9711}
    for proof in (frozen.get("sources",[]),
                  selected.get("sources",[]),passive.get("sources",[])):
        for item in proof:
            if "seed" not in item or "training_seed" not in item:
                raise ValueError("Calibration/audit seed provenance incomplete")
            reserved_seeds.update((int(item["seed"]),int(item["training_seed"])))
    seen_paths, sources = set(), []
    total_steps, eligible_steps = 0, 0
    alarms, active_steps, total_q, q_cap_sum = 0, 0, 0.0, 0.0
    first_diffusion_policy = None
    for directory in run_dirs:
        root = Path(directory)
        path = str(root.resolve())
        if path in seen_paths:
            raise ValueError("Repeated closed-loop audit source directory")
        seen_paths.add(path)
        manifest = json.loads((root/"manifest.json").read_text())
        summary = json.loads((root/"summary.json").read_text())
        cfg = RunConfig.from_dict(manifest["config"])
        source_digest = cfg.digest()
        if (manifest.get("config_digest") != source_digest or
                manifest.get("status") != "completed" or
                summary.get("status") != "completed" or
                summary.get("completed_steps") != cfg.stream.total_steps or
                manifest.get("evaluation_split") != "validation" or
                manifest.get("code_fingerprint") != fingerprint or
                summary.get("code_fingerprint") != fingerprint):
            raise ValueError("Closed-loop reference must be complete, current and validated")
        if (cfg.stream.scenario != "stationary" or
                cfg.bgd.backend != "original" or cfg.bgd.optimizer != "bgd" or
                cfg.diffusion.mode != "proposal_selective" or
                cfg.detector.mode != "proposal_cusum" or
                not cfg.detector.enabled):
            raise ValueError("Closed-loop source must use active selective VG-BGD")
        if stationary_reference_protocol(cfg) != source_protocol:
            raise ValueError("Closed-loop source changed the stationary model/data protocol")
        if (cfg.detector.calibration != frozen.get("calibration") or
                cfg.detector.calibration_sha256 != frozen_sha or
                cfg.detector.audit_sha256 != passive_sha or
                cfg.detector.audit_empirically_passed is not True or
                cfg.detector.thresholds_calibrated is not True or
                any(getattr(cfg.detector,k) != threshold[k]
                    for k in ("cusum_kappa","cusum_low","cusum_high"))):
            raise ValueError("Closed-loop source uses different frozen detector evidence")
        from .proposal_calibration import complete_signal_policy
        for key,val in complete_signal_policy(frozen.get("signal_policy")).items():
            actual = getattr(cfg.detector,key)
            if isinstance(actual,tuple):
                actual = list(actual)
            if actual != val:
                raise ValueError("Closed-loop source uses different CUSUM signal policy")
        diffusion_policy = asdict(cfg.diffusion)
        for key in ("mode", "constant_budget_sha256",
                    "constant_budget_source_steps","constant_budget_source_runs"):
            diffusion_policy.pop(key,None)
        if first_diffusion_policy is None:
            first_diffusion_policy = diffusion_policy
        elif first_diffusion_policy != diffusion_policy:
            raise ValueError("Closed-loop sources changed diffusion hyperparameters")
        assert_reserved_seed_separation(
            cfg.seed, cfg.stream.training_seed, role="closed_loop")
        if cfg.seed in reserved_seeds or cfg.stream.training_seed in reserved_seeds:
            raise ValueError("Closed-loop source reused calibration/scientific RNG seed")
        reserved_seeds.update((cfg.seed,cfg.stream.training_seed))
        blob=(root/"prequential.jsonl").read_bytes()
        rows=[json.loads(r) for r in blob.splitlines() if r.strip()]
        if len(rows) != cfg.stream.total_steps:
            raise ValueError("Closed-loop source has an incomplete prequential trace")
        eligible = 0
        n_alarm = 0
        n_active = 0
        q_sum = 0.0
        # G_i <= 1, V_t <= 1, so the *reachable* maximum selective Q
        # per parameter is sigma0² * min(alpha, qmax), NOT sigma0²*qmax.
        # For default alpha=.001, qmax=.5 those differ by 500x.
        max_q = (cfg.bgd.std_init**2 *
                 min(cfg.diffusion.strength,
                     cfg.diffusion.max_added_variance_ratio))
        if max_q <= 0:
            raise ValueError("Closed-loop process-variance cap is not positive")
        prior_active = False
        replay_detector = ThreeSignalCUSUM(detector_cfg)
        for index,row in enumerate(rows,1):
            if row.get("step") != index:
                raise ValueError("Noncontiguous closed-loop prequential steps")
            active=row.get("alarm_active")
            alarm=row.get("alarm")
            if not isinstance(alarm,bool) or not isinstance(active,bool):
                raise ValueError("Invalid closed-loop alarm/occupancy trace")
            v=float(row["volatility"])
            q=float(row["added_variance_mean"])
            if (not math.isfinite(v) or not math.isfinite(q) or
                    not 0 <= v <= 1 or q < -1e-12 or
                    q > max_q + max(1e-10,1e-5*max_q)):
                raise ValueError("Invalid/cap-exceeding closed-loop volatility or injected Q")
            if alarm != (active and not prior_active):
                raise ValueError("Inconsistent CUSUM event versus active-state transition")
            prior_active=active
            # Independently reconstruct the *causal* detector output, rather
            # than trusting alarm/volatility fields copied from the learner.
            # Training logs diagnostics from the completed previous update
            # before calling observe() on the current minibatch surprise.
            lag_kl = row.get("lagged_posterior_kl")
            lag_conflict = row.get("lagged_gradient_conflict")
            if lag_kl is not None and (
                    not math.isfinite(float(lag_kl)) or float(lag_kl) < -1e-7):
                raise ValueError("Invalid closed-loop lagged posterior KL")
            if lag_conflict is not None and not math.isfinite(float(lag_conflict)):
                raise ValueError("Invalid closed-loop lagged gradient conflict")
            replay_detector.last_kl = (
                None if lag_kl is None else float(lag_kl))
            replay_detector.last_conflict = (
                None if lag_conflict is None else float(lag_conflict))
            observed = replay_detector.observe(float(row["prequential_nll"]))
            if (alarm != observed.alarm or active != observed.active or
                    not math.isclose(v, observed.volatility,
                                     rel_tol=1e-7, abs_tol=1e-9)):
                raise ValueError(
                    "Closed-loop detector replay disagrees with reported "
                    "causal alarm/active/volatility")
            applied = float(row.get("applied_volatility", v))
            if (not math.isfinite(applied) or
                    not math.isclose(applied, observed.volatility,
                                     rel_tol=1e-7, abs_tol=1e-9)):
                raise ValueError("Selective VG-BGD applied volatility differs from detector")
            # Per-parameter G_i <= 1. Injection therefore cannot exceed the
            # active volatility-scaled process variance on this very step.
            per_step_bound = cfg.bgd.std_init**2 * min(
                cfg.diffusion.max_added_variance_ratio,
                cfg.diffusion.strength*observed.volatility)
            if q > per_step_bound + max(1e-15, per_step_bound*1e-6):
                raise ValueError(
                    "Injected process variance exceeds causal volatility-scaled bound")
            # If a positive volatility enters proposal_selective, G_i >=
            # min_gate for every parameter, so it must inject a positive
            # minimum variance. Otherwise a no-op model could masquerade
            # as the intended adaptive algorithm and pass the safety audit.
            lower_q = cfg.bgd.std_init**2 * min(
                cfg.diffusion.max_added_variance_ratio,
                cfg.diffusion.strength*observed.volatility*
                cfg.diffusion.min_gate)
            if q + max(1e-15, lower_q*1e-6) < lower_q:
                raise ValueError(
                    "Injected process variance is below the selective gate floor")
            # In the uncapped regime, source prior_dynamics.py reports
            # mean_gate = mean(G_i), and all initial variances equal
            # std_init². This gives an exact check on reported injected Q
            # without accessing posterior tensors or task metadata.
            if cfg.diffusion.strength*observed.volatility < (
                    cfg.diffusion.max_added_variance_ratio):
                mean_gate = row.get("mean_gate")
                if mean_gate is None:
                    raise ValueError("Missing source-selective posterior mean gate")
                gate = float(mean_gate)
                if not math.isfinite(gate):
                    raise ValueError("Nonfinite posterior plasticity gate")
                if observed.volatility > 0:
                    if not (cfg.diffusion.min_gate-1e-7 <= gate <= 1+1e-7):
                        raise ValueError("Posterior mean gate outside configured range")
                    expected_q = (cfg.bgd.std_init**2 *
                                  cfg.diffusion.strength *
                                  observed.volatility*gate)
                    if not math.isclose(q, expected_q,
                                        rel_tol=2e-5, abs_tol=1e-13):
                        raise ValueError(
                            "Injected Q is inconsistent with the reported "
                            "posterior plasticity mean gate")
                elif gate != 0:
                    raise ValueError("Nonzero plasticity mean gate at zero volatility")
            if index <= cfg.detector.warmup_steps:
                if alarm or active or v != 0 or q != 0:
                    raise ValueError("Closed-loop source adapted inside detector warmup")
                continue
            eligible+=1
            n_alarm+=int(alarm)
            n_active+=int(active)
            q_sum+=q
        if eligible < 1:
            raise ValueError("Closed-loop source has no post-warmup evidence")
        total_steps+=len(rows)
        eligible_steps+=eligible
        alarms+=n_alarm
        active_steps+=n_active
        total_q+=q_sum
        q_cap_sum+=eligible*max_q
        sources.append({
            "run_dir":path, "seed":cfg.seed,
            "training_seed":cfg.stream.training_seed,
            "config_digest":source_digest,
            "trace_sha256":hashlib.sha256(blob).hexdigest(),
            "steps":len(rows),"eligible_steps":eligible,
            "alarms":n_alarm,"active_steps":n_active,
            "mean_injected_variance":q_sum/eligible,
            "normalized_mean_Q":q_sum/(eligible*max_q)
        })
    if len(sources) < min_runs or total_steps < min_steps:
        raise ValueError("Insufficient complete closed-loop stationary replicates")
    false_rate=1000*alarms/eligible_steps
    occupancy=active_steps/eligible_steps
    normalized_q=total_q/q_cap_sum
    passed=(false_rate <= rate_budget and
            occupancy <= occupancy_budget and
            normalized_q <= max_normalized_q)
    result={
        "method":"closed_loop_stationary_vg_bgd_audit",
        "passed":bool(passed),
        "scope":"Empirical stationary source-original VG-BGD feedback only; not a population guarantee",
        "code_fingerprint":fingerprint,
        "frozen_calibration_sha256":frozen_sha,
        "passive_audit_sha256":passive_sha,
        "target_alarms_per_1000":rate_budget,
        "max_active_fraction":occupancy_budget,
        "max_normalized_mean_Q":max_normalized_q,
        "alarms":alarms,
        "total_steps":total_steps,
        "eligible_steps":eligible_steps,
        "audited_run_count":len(sources),
        "empirical_alarms_per_1000":false_rate,
        "stationary_active_fraction":occupancy,
        "mean_added_variance":total_q/eligible_steps,
        "normalized_mean_Q":normalized_q,
        "sources":sources,
    }
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as handle:
        handle.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return result
