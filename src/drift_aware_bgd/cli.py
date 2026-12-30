"""Command-line workflow: download, plan, train, resume, validate, aggregate, plot."""
from __future__ import annotations
import argparse
import json
from dataclasses import replace
from pathlib import Path
from .config import RunConfig
from .data import make_synthetic
from .experiments import planned_configs, write_plan, read_plan, validate_run, aggregate
from .training import train_run
from .evaluation_targets import canonical_targets


def _require_target_identity(manifest: dict, targets, num_domains: int) -> None:
    """Reject silent reuse after evaluator-only adaptation targets change.

    Targets affect published adaptation measurements even when weights and
    original training streams do not change. They are part of a run's report
    identity and must match before returning a reusable completed result.
    """
    values, digest = canonical_targets(targets, num_domains)
    if (manifest.get("adaptation_targets_sha256") != digest or
            manifest.get("adaptation_target_values") != values):
        raise ValueError("Existing run has different frozen adaptation reference targets")



def _base_config(args) -> RunConfig:
    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    stream = cfg.stream
    model = cfg.model
    diffusion = cfg.diffusion
    if getattr(args, "input_dim", None) is not None:
        model = replace(model, input_dim=args.input_dim)
    if getattr(args, "backbone", None) is not None:
        model = replace(model, backbone=args.backbone)
    changed = {}
    bgd = cfg.bgd
    if getattr(args, "optimizer", None) is not None:
        kind = args.optimizer
        bgd = replace(bgd, optimizer=kind,
                      mc_samples=1 if kind in {"sgd","adam"} else cfg.bgd.mc_samples,
                      prediction_samples=1 if kind in {"sgd","adam"} else cfg.bgd.prediction_samples)
    if getattr(args, "bgd_backend", None) is not None:
        bgd = replace(bgd, backend=args.bgd_backend)
    if getattr(args, "point_lr", None) is not None:
        bgd = replace(bgd, point_lr=args.point_lr)
    for name in ("foo_alpha","foo_eta","mc_samples","prediction_samples"):
        val=getattr(args,name,None)
        if val is not None:
            bgd=replace(bgd,**{name:val})
    for key, attr in (("steps", "total_steps"), ("transition", "transition_steps"),
                      ("batch_size", "batch_size"), ("severity", "severity"),
                      ("ramp", "ramp"), ("dataset", "name"),
                      ("scenario", "scenario"), ("pulse_steps", "pulse_steps"),
                      ("switch_count", "switch_count"),
                      ("paper_beta", "paper_beta"),
                      ("stationary_domain", "stationary_domain"),
                      ("chunk_steps", "chunk_steps"),
                      ("fixed_hold_steps", "fixed_hold_steps"),
                      ("stationary_noise_std", "stationary_noise_std")):
        value = getattr(args, key, None)
        if value is not None:
            changed[attr] = value
    raw_angles=getattr(args,"rotation_angles",None)
    if raw_angles is not None:
        changed["rotation_angles"]=tuple(float(v.strip())
                                         for v in raw_angles.split(",") if v.strip())
    for option in ("visit_domains", "visit_holds"):
        raw = getattr(args, option, None)
        if raw is not None:
            changed[option] = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    for name in ("cifar_corruption","cifar_severity_scale"):
        value=getattr(args,name,None)
        if value is not None:
            changed[name]=value
    if changed:
        stream = replace(stream, **changed)
    method = getattr(args, "method", None)
    if method is not None:
        diffusion = replace(diffusion, mode=method)
    changes = {"stream": stream, "diffusion": diffusion, "bgd": bgd, "model":model}
    if getattr(args, "output", None) is not None:
        changes["output_dir"] = args.output
    if getattr(args, "seed", None) is not None:
        changes["seed"] = args.seed
    if getattr(args, "device", None) is not None:
        changes["device"] = args.device
    if getattr(args, "eval_every", None) is not None:
        changes["evaluation_interval"] = args.eval_every
    if getattr(args, "checkpoint_every", None) is not None:
        changes["checkpoint_interval"] = args.checkpoint_every
    cfg = replace(cfg, **changes)
    calibration_file = getattr(args, "detector_calibration", None)
    if calibration_file is not None:
        from .detector_calibration import load_detector_calibration
        cfg = replace(cfg, detector=load_detector_calibration(calibration_file,cfg))
    cusum_path = getattr(args, "cusum_calibration", None)
    if cusum_path is not None:
        if calibration_file is not None:
            raise ValueError("Cannot combine EMA and proposal CUSUM calibrations")
        import hashlib
        from .provenance import source_fingerprint
        frozen_bytes = Path(cusum_path).read_bytes()
        frozen = json.loads(frozen_bytes)
        if frozen.get("code_fingerprint") != source_fingerprint():
            raise ValueError("CUSUM calibration belongs to a different code revision")
        if frozen.get("method") != "proposal_cusum":
            raise ValueError("Wrong detector calibration method")
        from dataclasses import asdict
        stationary_protocol = frozen.get("stationary_reference_protocol")
        if not isinstance(stationary_protocol, dict):
            raise ValueError("CUSUM calibration lacks frozen source model/stream protocol")
        # Compare the canonical serialized BGD config. ``asdict`` includes
        # dataclass fields that older frozen protocol receipts intentionally
        # omit when those fields were introduced with backward-compatible
        # defaults.
        if (stationary_protocol.get("model") != asdict(cfg.model) or
                stationary_protocol.get("bgd") != cfg.as_dict()["bgd"]):
            raise ValueError("Frozen CUSUM source model/BGD protocol mismatch")
        stream_protocol = stationary_protocol.get("stream")
        if not isinstance(stream_protocol, dict):
            raise ValueError("Frozen CUSUM source stream protocol missing")
        # Scenario, drift severity, transition rate and RNG seeds change
        # intentionally in proposal sweeps; do not constrain those.
        for field in ("name", "num_domains", "batch_size",
                      "validation_size", "max_eval_examples"):
            if stream_protocol.get(field) != getattr(cfg.stream, field):
                raise ValueError(f"Frozen CUSUM source stream protocol mismatch: {field}")
        if stationary_protocol.get("prediction_interval") != cfg.prediction_interval:
            raise ValueError("Frozen CUSUM prediction interval mismatch")
        from .proposal_calibration import complete_signal_policy
        signal_policy = complete_signal_policy(frozen.get("signal_policy"))
        for field, expected in signal_policy.items():
            if expected is not None:
                actual = getattr(cfg.detector, field)
                actual = list(actual) if isinstance(actual, tuple) else actual
                if actual != expected:
                    raise ValueError(f"Frozen CUSUM signal policy mismatch: {field}")
        threshold = frozen.get("threshold_calibration") or {}
        calibrated = threshold.get("calibrated", False)
        selected = threshold.get("selected", {}) if calibrated else {}
        cfg = replace(cfg, detector=replace(cfg.detector, mode="proposal_cusum",
                        enabled=True, calibration=frozen["calibration"],
                        calibration_sha256=hashlib.sha256(frozen_bytes).hexdigest(),
                        thresholds_calibrated=bool(calibrated),
                        threshold_holdout_runs=int(threshold.get(
                            "stationary_holdout_run_count", 0)) if calibrated else 0,
                        threshold_holdout_steps=int(threshold.get(
                            "stationary_holdout_total_steps", 0)) if calibrated else 0,
                        cusum_kappa=selected.get("cusum_kappa", cfg.detector.cusum_kappa),
                        cusum_low=selected.get("cusum_low", cfg.detector.cusum_low),
                        cusum_high=selected.get("cusum_high", cfg.detector.cusum_high)))
    audit_path = getattr(args, "cusum_audit", None)
    if audit_path is not None:
        if cusum_path is None:
            raise ValueError("Independent CUSUM audit requires frozen calibration")
        import hashlib
        from .provenance import source_fingerprint
        raw_audit = Path(audit_path).read_bytes()
        audit = json.loads(raw_audit)
        if audit.get("method") != "independent_cusum_stationary_audit":
            raise ValueError("Wrong independent CUSUM audit type")
        if (audit.get("code_fingerprint") != source_fingerprint() or
                audit.get("frozen_calibration_sha256") !=
                    cfg.detector.calibration_sha256):
            raise ValueError("Independent CUSUM audit does not match calibration")
        if not audit.get("passed", False):
            raise ValueError("Independent stationary CUSUM audit failed")
        if (audit.get("audited_run_count", 0) < 2 or
                audit.get("steps", 0) < 2000):
            raise ValueError("Independent CUSUM audit has insufficient evidence")
        cfg = replace(cfg, detector=replace(cfg.detector,
                audit_sha256=hashlib.sha256(raw_audit).hexdigest(),
                audit_empirically_passed=True))
    closed_loop_path = getattr(args, "closed_loop_audit", None)
    if closed_loop_path is not None:
        if cusum_path is None or audit_path is None:
            raise ValueError("Closed-loop proof needs frozen CUSUM and passive audit")
        import hashlib
        from .provenance import source_fingerprint
        loop_bytes = Path(closed_loop_path).read_bytes()
        loop = json.loads(loop_bytes)
        if loop.get("method") != "closed_loop_stationary_vg_bgd_audit":
            raise ValueError("Wrong VG-BGD closed-loop audit document")
        if (loop.get("code_fingerprint") != source_fingerprint() or
                loop.get("frozen_calibration_sha256") !=
                    cfg.detector.calibration_sha256 or
                loop.get("passive_audit_sha256") != cfg.detector.audit_sha256):
            raise ValueError("Closed-loop audit does not match frozen detector evidence")
        if loop.get("passed") is not True:
            raise ValueError("Closed-loop stationary feedback audit failed")
        if (loop.get("audited_run_count",0) < 2 or
                loop.get("total_steps",0) < 2000 or
                loop.get("eligible_steps",0) < 1):
            raise ValueError("Closed-loop stationary audit has insufficient evidence")
        cfg = replace(cfg, detector=replace(
            cfg.detector,
            closed_loop_audit_sha256=hashlib.sha256(loop_bytes).hexdigest(),
            closed_loop_empirically_passed=True))
    budget_file = getattr(args, "constant_budget", None)
    if budget_file is not None:
        from .constant_budget import load_proposal_constant_budget
        cfg = replace(cfg, diffusion=load_proposal_constant_budget(budget_file, cfg))
    cfg.validate()
    return cfg


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="drift-bgd",
        description="Task-free drift-aware Bayesian gradient descent research")
    parser.add_argument("--config", help="Run configuration JSON")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defaults", help="Print default validated configuration")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="Run configuration JSON")
    common.add_argument("--bgd-backend", choices=("independent", "original"))
    common.add_argument("--cusum-calibration", help="Frozen proposal CUSUM calibration file")
    common.add_argument("--cusum-audit", help="Frozen independent no-retuning CUSUM audit")
    common.add_argument("--closed-loop-audit",
                        help="Frozen active VG-BGD stationary feedback audit")
    common.add_argument("--constant-budget", help="Frozen injected-variance budget document")
    common.add_argument("--detector-calibration",
                        help="Independent stationary validation-derived detector settings")
    common.add_argument("--output")
    common.add_argument("--seed", type=int)
    common.add_argument("--device", choices=("auto", "cpu", "cuda"))
    common.add_argument("--method", choices=("none","constant","uniform","selective","rate_selective","oracle",
                        "proposal_constant","proposal_global","proposal_selective"))
    common.add_argument("--optimizer", choices=("bgd","sgd","adam","foo_vb"))
    common.add_argument("--foo-alpha", type=float, help="FOO-VB matrix-normal init alpha (0,1)")
    common.add_argument("--foo-eta", type=float, help="FOO-VB matrix-normal mean update eta")
    common.add_argument("--mc-samples", type=int, help="Training posterior MC draws")
    common.add_argument("--prediction-samples", type=int, help="Prequential/evaluation MC draws")
    common.add_argument("--point-lr", type=float)
    common.add_argument("--steps", type=int)
    common.add_argument("--transition", type=int)
    common.add_argument("--batch-size", type=int)
    common.add_argument("--severity", choices=("mild","medium","strong"))
    common.add_argument("--ramp", choices=("linear","cosine","power"))
    common.add_argument("--dataset", choices=("permuted","rotated","continuous_rotation","synthetic","synthetic_rotation","gaussian","cifar10"))
    common.add_argument("--input-dim", type=int)
    common.add_argument("--backbone", choices=("mlp","small_cnn"))
    common.add_argument("--cifar-corruption", choices=("brightness","contrast","blur","color_shift","fixed_noise","none"))
    common.add_argument("--cifar-severity-scale", type=float)
    common.add_argument("--scenario", choices=("balanced","stationary","stationary_chunks","recurrence","pulse","rapid_switch","trajectory","paper_profile","fixed_hold","custom_visits","stationary_noise"))
    common.add_argument("--paper-beta", type=float)
    common.add_argument("--stationary-domain", type=int)
    common.add_argument("--chunk-steps", type=int)
    common.add_argument("--pulse-steps", type=int)
    common.add_argument("--switch-count", type=int)
    common.add_argument("--fixed-hold-steps", type=int)
    common.add_argument("--stationary-noise-std", type=float)
    common.add_argument("--visit-domains", help="Comma-separated domain visit IDs")
    common.add_argument("--visit-holds", help="Comma-separated stable visit durations")
    common.add_argument("--rotation-angles",
        help="Explicit comma-separated per-domain rotation angles in degrees")
    common.add_argument("--eval-every", type=int)
    common.add_argument("--checkpoint-every", type=int)
    vbs_neural=sub.add_parser("vbs-neural",
        help="Independent experimental PyTorch online neural VBS run (not BGD)")
    vbs_neural.add_argument("--config",required=True)
    vbs_neural.add_argument("--device",choices=("auto","cpu","cuda"))
    vbs_neural.add_argument("--eval-split",
                            choices=("validation","test"),default="validation")
    vbs_neural.add_argument("--data-root",default="data")
    vbs_neural.add_argument("--no-download",action="store_true")
    vbs_neural.add_argument("--resume",action="store_true")
    vbs_neural.add_argument("--ensure",action="store_true",
        help="Reuse fully validated completed result or resume matching checkpoint")
    vbs_neural.add_argument("--stop-after",type=int)
    vbs_verify=sub.add_parser("vbs-validate",
        help="Independently audit a completed experimental neural VBS run")
    vbs_verify.add_argument("output")
    vbs_verify.add_argument("--replay-heldout",action="store_true",
        help="Reload dataset without downloading and independently reproduce saved heldout predictions")
    vbs_verify.add_argument("--data-root",default="data")
    sub.add_parser("download", parents=[common], help="Download and prepare official MNIST")
    run = sub.add_parser("run", parents=[common], help="Train and evaluate a single full job")
    run.add_argument("--data-root", default="data")
    run.add_argument("--adaptation-targets", default=None,
                     help="Evaluator-only validation-derived independent thresholds")
    run.add_argument("--no-download", action="store_true")
    run.add_argument("--eval-split", choices=("validation","test"), default="validation")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--stop-after", type=int, help="Explicitly partial test run")
    ensured = sub.add_parser("ensure-run", parents=[common],
        help="Reuse valid same-source results or resume matching checkpoints")
    ensured.add_argument("--data-root", default="data")
    ensured.add_argument("--adaptation-targets", default=None)
    ensured.add_argument("--no-download", action="store_true")
    ensured.add_argument("--eval-split", choices=("validation","test"), default="validation")
    ensured.add_argument("--resume", action="store_true")
    smoke = sub.add_parser("smoke", help="Synthetic 10-update local end-to-end test")
    smoke.add_argument("--output", default="results/smoke")
    smoke.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    detector_plan = sub.add_parser("plan-detector-calibration", parents=[common],
        help="Plan independent stationary sources for seven causal CUSUM signal subsets")
    detector_plan.add_argument("--stage", required=True,
        choices=("normalizer","threshold","passive_audit"))
    detector_plan.add_argument("--variants", default="all")
    detector_plan.add_argument("--seeds", default=None)
    detector_plan.add_argument("--plan-path", required=True)
    bgd_control_plan = sub.add_parser("plan-bgd-controls", parents=[common],
        help="Plan BGD with no detector versus passive detector controls")
    bgd_control_plan.add_argument("--methods",default="bgd_plain,bgd_passive_ema")
    bgd_control_plan.add_argument("--seeds",default="901")
    bgd_control_plan.add_argument("--plan-path",required=True)
    gate_plan = sub.add_parser("plan-gate-study", parents=[common],
        help="Plan frozen-CUSUM exploratory VG-BGD parameter gate studies")
    gate_plan.add_argument("--study",required=True,
        choices=("gate_shapes","gate_floor","gate_strength","gate_power",
                 "gate_threshold","temporal_gating"))
    gate_plan.add_argument("--seeds",default="901")
    gate_plan.add_argument("--plan-path",required=True)
    persistence_plan = sub.add_parser("plan-persistence-calibration", parents=[common],
        help="Plan independent stationary CUSUM versus instantaneous calibrations")
    persistence_plan.add_argument("--stage",required=True,
        choices=("normalizer","threshold","passive_audit"))
    persistence_plan.add_argument("--variants",default="persistent,instantaneous")
    persistence_plan.add_argument("--seeds",default=None)
    persistence_plan.add_argument("--plan-path",required=True)
    study_list = sub.add_parser("study-list", help="List independent RQ1 focused suites")
    study_plan = sub.add_parser("study-plan", parents=[common],
        help="Generate focused RQ1 study jobs without executing training")
    study_plan.add_argument("--study", required=True,
                            choices=("ramp_shapes","fixed_hold","recurrence","transients","gaussian_magnitude","cifar_corruption","rotation_magnitude","stationary_noise","switch_frequency","transient_recovery","multi_pulse_recovery"))
    study_plan.add_argument("--seeds", default="901")
    study_plan.add_argument("--methods", default="none,constant,uniform,selective")
    study_plan.add_argument("--plan-path", required=True)
    plan = sub.add_parser("plan", parents=[common], help="Write planned JSONL job manifest")
    plan.add_argument("--stage", choices=("main","pilot","baseline","baselines","stress","mc_ablation","batch_ablation","rate_policy","proposal","proposal_pilot"), default="main")
    plan.add_argument("--plan-path", default="results/plans/main.jsonl")
    plan.add_argument("--seeds", default="41,42,43,44,45")
    preflight = sub.add_parser("preflight-plan",
        help="Validate stream/evaluator designs without training or downloading data")
    preflight.add_argument("--plan-path",required=True)
    preflight.add_argument("--expected-jobs",type=int,default=None)
    preflight.add_argument("--output",default=None)
    suite_audit = sub.add_parser("audit-plan",
        help="Audit paired treatment coverage and validation status of a job plan")
    suite_audit.add_argument("--plan-path", required=True)
    suite_audit.add_argument("--required-methods", default=None,
        help="Comma-separated complete treatment set")
    suite_audit.add_argument("--method-dimension", choices=("diffusion","detector","matched_q"),
                             default="diffusion")
    suite_audit.add_argument("--expected-jobs", type=int, default=None)
    suite_audit.add_argument("--expected-strata", type=int, default=None)
    suite_audit.add_argument("--plan-only", action="store_true",
        help="Inspect planning coverage without claiming executed results")
    suite_audit.add_argument("--output", default=None)
    suite = sub.add_parser("run-plan", help="Execute selected planned jobs sequentially")
    suite.add_argument("--plan-path", required=True)
    suite.add_argument("--limit", type=int, default=0)
    suite.add_argument("--job-index", type=int, default=None,
                       help="Run exactly one zero-based plan job (for GPU dispatch)")
    suite.add_argument("--data-root", default="data")
    suite.add_argument("--no-download", action="store_true",
                       help="Never download datasets while executing planned jobs")
    suite.add_argument("--eval-split", choices=("validation","test"), default="validation")
    suite.add_argument("--resume", action="store_true")
    suite.add_argument("--adaptation-targets", default=None,
        help="Target document, or a directory with one document per stream seed")
    audit = sub.add_parser("validate", help="Validate scientific results for one run")
    audit.add_argument("output")
    audit.add_argument("--replay-heldout", action="store_true")
    audit.add_argument("--data-root", default="data")
    audit.add_argument("--replay-atol", type=float, default=1e-6)
    agg = sub.add_parser("aggregate", help="Aggregate only scientifically valid runs")
    agg.add_argument("--plan-path", required=True)
    agg.add_argument("--output", default="results/aggregated")
    detectors = sub.add_parser("detectors", help="Replay passive detectors on committed prequential traces")
    detectors.add_argument("--run-dir", required=True)
    detectors.add_argument("--detector", choices=("page_hinkley","adwin","volatility","bocpd"), default="volatility")
    detectors.add_argument("--bocpd-hazard",type=float,default=.01)
    detectors.add_argument("--bocpd-threshold",type=float,default=.5)
    detectors.add_argument("--bocpd-prior-mean",type=float,default=1.)
    detectors.add_argument("--bocpd-prior-beta",type=float,default=1.)
    detectors.add_argument("--bocpd-max-hypotheses",type=int,default=256)
    detectors.add_argument("--output", default=None)
    adaptation_analysis = sub.add_parser(
        "analyze-adaptation",
        help="Censor-aware, seed-matched adaptation recovery analysis")
    adaptation_analysis.add_argument(
        "--csv", default="results/aggregated/adaptation_events.csv")
    adaptation_analysis.add_argument(
        "--output", default="results/analysis/adaptation_survival.json")
    adaptation_analysis.add_argument(
        "--tau", type=float, help="Shared restricted-mean horizon in completed updates")
    adaptation_analysis.add_argument(
        "--allow-incomplete", action="store_true",
        help="Explicit exploratory override for missing/incomplete paired seeds")
    adaptation_analysis.add_argument("--paired-control",
        help="Control method for paired whole-seed recovery uncertainty")
    adaptation_analysis.add_argument("--paired-treatment",
        help="Treatment method for paired whole-seed recovery uncertainty")
    adaptation_analysis.add_argument("--bootstrap-samples",type=int,default=2000)
    adaptation_analysis.add_argument("--bootstrap-seed",type=int,default=17)
    analysis = sub.add_parser("analyze", help="Bootstrap paired comparisons and Pareto trade-offs")
    analysis.add_argument("--csv", default="results/aggregated/all_validated_runs.csv")
    analysis.add_argument("--output", default="results/analysis")
    detector_calibration = sub.add_parser(
        "calibrate-detector", help="Choose thresholds from stationary VALIDATION traces only")
    detector_calibration.add_argument("--run-dir", action="append", required=True)
    detector_calibration.add_argument("--target-fpr", type=float, default=1.0)
    detector_calibration.add_argument("--min-observations", type=int, default=1000)
    detector_calibration.add_argument("--output", required=True)
    proposal_cal = sub.add_parser("calibrate-cusum",
        help="Fit proposal CUSUM from independent stationary validation diagnostics")
    proposal_cal.add_argument("--run-dir", action="append", required=True)
    proposal_cal.add_argument("--min-observations", type=int, default=500)
    proposal_cal.add_argument("--threshold-run-dir", action="append",
                              help="Independent stationary holdout for alarm thresholds")
    proposal_cal.add_argument("--target-fpr", type=float, default=1.0,
                              help="Maximum stationary false alarms per 1000 minibatches")
    proposal_cal.add_argument("--output", required=True)
    proposal_cal.add_argument("--reuse-if-valid", action="store_true",
                        help="Recompute and reuse an existing artifact only if byte-identical")
    detector_audit = sub.add_parser("audit-cusum",
        help="Audit frozen CUSUM on new stationary streams without retuning")
    detector_audit.add_argument("--calibration", required=True)
    detector_audit.add_argument("--run-dir", action="append", required=True)
    detector_audit.add_argument("--min-runs", type=int, default=2)
    detector_audit.add_argument("--min-steps", type=int, default=2000)
    detector_audit.add_argument("--output", required=True)
    detector_audit.add_argument("--reuse-if-valid", action="store_true",
                        help="Recompute and reuse an existing artifact only if byte-identical")
    closed_loop = sub.add_parser("audit-closed-loop",
        help="Audit no-retuning CUSUM under active posterior variance feedback")
    closed_loop.add_argument("--calibration", required=True)
    closed_loop.add_argument("--passive-audit", required=True)
    closed_loop.add_argument("--run-dir", action="append", required=True)
    closed_loop.add_argument("--min-runs", type=int, default=2)
    closed_loop.add_argument("--min-steps", type=int, default=2000)
    closed_loop.add_argument("--max-normalized-q", type=float, default=0.05)
    closed_loop.add_argument("--output", required=True)
    closed_loop.add_argument("--reuse-if-valid", action="store_true",
                        help="Recompute and reuse an existing artifact only if byte-identical")
    reference_targets = sub.add_parser("calibrate-adaptation", parents=[common],
        help="Train independent stationary-domain validation references")
    reference_targets.add_argument("--reference-steps", type=int, default=4000)
    reference_targets.add_argument("--data-root", default="data")
    reference_targets.add_argument("--targets-output", required=True)
    reference = sub.add_parser("external-reference", help="Fetch pinned official source")
    reference.add_argument("--method", choices=("bgd","foo_vb"), required=True)
    reference.add_argument("--directory", default="third_party")
    reference.add_argument("--describe", action="store_true")
    budget_cal = sub.add_parser("calibrate-proposal-constant",
        help="Match mean added variance using completed independent validation runs")
    budget_cal.add_argument("--run-dir", action="append", required=True)
    budget_cal.add_argument("--min-steps", type=int, default=100)
    budget_cal.add_argument("--output", required=True)
    budget_cal.add_argument("--reuse-if-valid", action="store_true",
                        help="Recompute and reuse an existing artifact only if byte-identical")
    calibrate = sub.add_parser("calibrate-constant", help="Freeze mean volatility on validation ONLY")
    calibrate.add_argument("--run-dir", required=True)
    calibrate.add_argument("--output", required=True)
    plots = sub.add_parser("plots", help="Generate figures from validated aggregate CSV")
    plots.add_argument("--csv", default="results/aggregated/all_validated_runs.csv")
    plots.add_argument("--output", default="results/plots")
    policy_trials = sub.add_parser("plan-cusum-treatments", parents=[common],
        help="Generate frozen-policy CUSUM rate/severity treatment trials")
    policy_trials.add_argument("--variant",required=True)
    policy_trials.add_argument("--seeds",default="901")
    policy_trials.add_argument("--rates",default="0,50,200,800,3200")
    policy_trials.add_argument("--severities",default="mild,medium,strong")
    policy_trials.add_argument("--methods",default="none,proposal_selective")
    policy_trials.add_argument("--plan-path",required=True)
    resolution = sub.add_parser(
        "signflip-resolution",
        help="Preflight exact two-sided sign-flip p-value resolution before GPU training")
    resolution.add_argument("--paired-seeds",type=int,required=True)
    resolution.add_argument("--hypotheses",type=int,required=True,
        help="Number of hypotheses, excluding replicated seeds and method cells")
    resolution.add_argument("--alpha",type=float,default=.05)
    resolution.add_argument("--iterations",type=int,default=50000)
    resolution.add_argument("--exact-max-n",type=int,default=18)
    resolution.add_argument("--strict-holm",action="store_true",
        help="Fail when no rejection is mathematically reachable under Holm")
    plan_resolution = sub.add_parser(
        "signflip-plan-preflight",
        help="Infer hypothesis-family size and exact p resolution from frozen plan")
    plan_resolution.add_argument("--plan-path",required=True)
    plan_resolution.add_argument("--control",default="none")
    plan_resolution.add_argument(
        "--treatments",default="proposal_constant,proposal_global,proposal_selective")
    plan_resolution.add_argument(
        "--metrics",default="prequential_nll,final_mean_accuracy")
    plan_resolution.add_argument("--expected-jobs",type=int)
    plan_resolution.add_argument("--expected-conditions",type=int)
    plan_resolution.add_argument("--expected-hypotheses",type=int)
    plan_resolution.add_argument("--alpha",type=float,default=.05)
    plan_resolution.add_argument("--iterations",type=int,default=50000)
    plan_resolution.add_argument("--exact-max-n",type=int,default=18)
    plan_resolution.add_argument("--allow-unbalanced-seeds",action="store_true")
    plan_resolution.add_argument("--strict-holm",action="store_true")
    multitest = sub.add_parser("analyze-paired-multitest",
        help="Exact paired permutation inference with bootstrap and multiplicity corrections")
    multitest.add_argument("--csv",required=True)
    multitest.add_argument("--output",required=True)
    multitest.add_argument("--control",default="none")
    multitest.add_argument("--treatment",default="proposal_selective")
    multitest.add_argument("--treatments",
        help="Comma-separated full treatment family; jointly Holm/BH-adjust all contrasts")
    multitest.add_argument("--metrics",default="prequential_nll,final_mean_accuracy")
    multitest.add_argument("--bootstrap-samples",type=int,default=5000)
    multitest.add_argument("--permutations",type=int,default=50000)
    multitest.add_argument("--seed",type=int,default=17)
    multitest.add_argument("--allow-incomplete-pairs",action="store_true")
    multitest.add_argument("--confirmatory-plan",
        help="Require full run and exact CSV audit against a frozen plan")
    multitest.add_argument("--expected-jobs",type=int)
    multitest.add_argument("--expected-strata",type=int)
    multitest.add_argument("--required-methods",
        default="none,proposal_constant,proposal_global,proposal_selective")
    multitest.add_argument("--output-root",
        help="Root for relative run paths within the frozen plan")
    diagnose_parser = sub.add_parser("diagnose-run",
        help="Integrity-first stagewise predictive/detector/diffusion/compute diagnostics")
    diagnose_parser.add_argument("--run-dir",required=True)
    diagnose_parser.add_argument("--output",required=True)
    diagnose_parser.add_argument("--targets",
        help="Optional JSON file of explicitly specified acceptance thresholds")
    suite_diagnostic = sub.add_parser("diagnose-suite",
        help="Refuse partial scientific matrices; retain all valid jobs despite warnings")
    suite_diagnostic.add_argument("--plan-path",required=True)
    suite_diagnostic.add_argument("--output",required=True)
    suite_diagnostic.add_argument("--output-root",default=".")
    suite_diagnostic.add_argument("--expected-jobs",type=int,default=300)
    suite_diagnostic.add_argument("--expected-strata",type=int,default=75)
    suite_diagnostic.add_argument("--required-methods",
        default="none,proposal_constant,proposal_global,proposal_selective")
    suite_diagnostic.add_argument("--targets",default=None)
    passive_cal = sub.add_parser("calibrate-passive",
        help="Freeze Page-Hinkley/ADWIN/Bayesian alarm settings from stationary validation")
    passive_cal.add_argument("--run-dir",action="append",required=True)
    passive_cal.add_argument("--detector",required=True,
                             choices=("page_hinkley","adwin","bocpd"))
    passive_cal.add_argument("--candidates",required=True)
    passive_cal.add_argument("--target-fpr",type=float,default=1.0)
    passive_cal.add_argument("--min-runs",type=int,default=3)
    passive_cal.add_argument("--min-steps",type=int,default=3000)
    passive_cal.add_argument("--ph-delta",type=float,default=.01)
    passive_cal.add_argument("--bocpd-hazard",type=float,default=.01)
    passive_cal.add_argument("--bocpd-prior-mean",type=float,default=1.)
    passive_cal.add_argument("--bocpd-prior-kappa",type=float,default=1.)
    passive_cal.add_argument("--bocpd-prior-alpha",type=float,default=2.)
    passive_cal.add_argument("--bocpd-prior-beta",type=float,default=1.)
    passive_cal.add_argument("--bocpd-max-hypotheses",type=int,default=256)
    passive_cal.add_argument("--cooldown",type=int,default=30)
    passive_cal.add_argument("--output",required=True)
    passive_audit=sub.add_parser("audit-passive",
        help="No-retuning stationary audit of a frozen passive alarm threshold")
    passive_audit.add_argument("--calibration",required=True)
    passive_audit.add_argument("--run-dir",action="append",required=True)
    passive_audit.add_argument("--min-runs",type=int,default=2)
    passive_audit.add_argument("--min-steps",type=int,default=2000)
    passive_audit.add_argument("--output",required=True)
    environment_report=sub.add_parser("environment-report",
        help="Record pinned Python/wheel/CUDA/hardware research environment")
    environment_report.add_argument("--root",default=".")
    environment_report.add_argument("--output",required=True)
    bundle = sub.add_parser("bundle-research",
        help="Freeze analysis/proof files with SHA256 references to raw experiment evidence")
    bundle.add_argument("--root",default=".")
    bundle.add_argument("--plan-path",default="results/plans/proposal.jsonl")
    bundle.add_argument("--output",required=True)
    bundle.add_argument("--draft",action="store_true",
                        help="Explicitly label missing evidence; strict is the default")
    bundle_verify=sub.add_parser("verify-research-bundle",
        help="Verify completion stamp and all copied research-evidence SHA256 hashes")
    bundle_verify.add_argument("--bundle",required=True)
    parallel = sub.add_parser("dispatch-parallel",
        help="Bounded parallel CPU/GPU execution of predeclared plan jobs")
    parallel.add_argument("--plan-path",required=True)
    parallel.add_argument("--output",required=True)
    parallel.add_argument("--device",choices=("cpu","cuda"),required=True)
    parallel.add_argument("--gpu-ids",default="",
        help="Comma-separated CUDA indices; required for CUDA dispatch")
    parallel.add_argument("--max-jobs-per-device",type=int,default=1)
    parallel.add_argument("--expected-jobs",type=int,default=None)
    parallel.add_argument("--data-root",default="data")
    parallel.add_argument("--dataset-receipt",default=None,
        help="Prepared data receipt bound to plan, dataset fingerprints and source")
    parallel.add_argument("--schedule-receipt",default=None,
        help="Exact per-step nominal environmental drift schedule receipt")
    parallel.add_argument("--eval-split",choices=("validation","test"),
                          default="validation")
    parallel.add_argument("--timeout-seconds",type=int,default=None)
    parallel.add_argument("--dry-run",action="store_true")
    gate_q_plan = sub.add_parser("plan-gate-q", parents=[common],
        help="Create independent matched-Q source jobs for VG-BGD allocation controls")
    gate_q_plan.add_argument("--role",required=True,choices=("gate_budget_fit","gate_budget_audit"))
    gate_q_plan.add_argument("--methods",default="proposal_global,proposal_gate_power,proposal_gate_inverse,proposal_gate_threshold,proposal_gate_tensorwise")
    gate_q_plan.add_argument("--strengths",default=".00025,.0005,.001,.002,.004")
    gate_q_plan.add_argument("--seeds",default=None)
    gate_q_plan.add_argument("--plan-path",required=True)
    gate_q_plan.add_argument("--calibration",default=None,
        help="Required for the audit role; emits only frozen selected strengths")
    gate_q_fit = sub.add_parser("freeze-gate-q",
        help="Select gate strengths from paired, validated source runs only")
    gate_q_fit.add_argument("--reference-run-dir",action="append",required=True)
    gate_q_fit.add_argument("--candidate-run-dir",action="append",required=True)
    gate_q_fit.add_argument("--methods",default="proposal_global,proposal_gate_power,proposal_gate_inverse,proposal_gate_threshold,proposal_gate_tensorwise")
    gate_q_fit.add_argument("--strengths",default=".00025,.0005,.001,.002,.004")
    gate_q_fit.add_argument("--min-seeds",type=int,default=3)
    gate_q_fit.add_argument("--min-steps",type=int,default=6000)
    gate_q_fit.add_argument("--max-mean-gap",type=float,default=.15)
    gate_q_fit.add_argument("--max-worst-gap",type=float,default=.30)
    gate_q_fit.add_argument("--output",required=True)
    gate_q_audit = sub.add_parser("audit-gate-q",
        help="No-retuning matched-process-variance audit on reserved held-out validation seeds")
    gate_q_audit.add_argument("--calibration",required=True)
    gate_q_audit.add_argument("--reference-run-dir",action="append",required=True)
    gate_q_audit.add_argument("--candidate-run-dir",action="append",required=True)
    gate_q_audit.add_argument("--min-seeds",type=int,default=2)
    gate_q_audit.add_argument("--min-steps",type=int,default=4000)
    gate_q_audit.add_argument("--output",required=True)
    variance_audit_parser = sub.add_parser("audit-variance",
        help="Independently reconcile injected-Q traces with optimizer totals")
    variance_audit_parser.add_argument("--run-dir",required=True)
    variance_audit_parser.add_argument("--output",required=True)
    variance_audit_parser.add_argument("--relative-tolerance",type=float,default=1e-5)
    matched_q_plan = sub.add_parser("plan-matched-gate-q",parents=[common],
        help="Plan gate treatment trials only from passed frozen matched-Q independent audit")
    matched_q_plan.add_argument("--calibration",required=True)
    matched_q_plan.add_argument("--audit",required=True)
    matched_q_plan.add_argument("--seeds",default="901,902")
    matched_q_plan.add_argument("--plan-path",required=True)
    hierarchy_parser = sub.add_parser("analyze-hierarchical",
        help="Full-factorial random-seed MixedLM rate-by-method and severity effects")
    hierarchy_parser.add_argument("--csv",required=True)
    hierarchy_parser.add_argument("--output",required=True)
    hierarchy_parser.add_argument("--methods",default="none,proposal_selective")
    hierarchy_parser.add_argument("--metrics",default="prequential_nll,final_mean_accuracy")
    hierarchy_parser.add_argument("--rates",default="0,50,200,800,3200")
    hierarchy_parser.add_argument("--severities",default="mild,medium,strong")
    hierarchy_parser.add_argument("--seeds",default="41,42,43,44,45")
    hierarchy_parser.add_argument("--no-severity-interactions",action="store_true")
    hierarchy_parser.add_argument("--allow-fit-failures",action="store_true")
    operating_curve_parser=sub.add_parser("audit-detector-curve",
        help="Predeclared post-hoc causal signal threshold/delay/false-alarm curves")
    operating_curve_parser.add_argument("--run-dir",required=True)
    operating_curve_parser.add_argument("--signal",required=True,
        choices=("volatility","rate_proxy","positive_surprise_z",
                 "applied_volatility","lagged_posterior_kl"))
    operating_curve_parser.add_argument("--thresholds",required=True)
    operating_curve_parser.add_argument("--onset-tolerances",default="0,25,100,200")
    operating_curve_parser.add_argument("--warmup",type=int,default=0)
    operating_curve_parser.add_argument("--cooldown",type=int,default=0)
    operating_curve_parser.add_argument("--output",required=True)
    sequential_parity=sub.add_parser("audit-bgd-parity",
        help="Compare repeated diagonal BGD posterior updates against pinned author source")
    sequential_parity.add_argument("--output",required=True)
    sequential_parity.add_argument("--backbone",
        choices=("toy","original_mnist_mlp"),default="toy")
    sequential_parity.add_argument("--seed",type=int,default=43)
    sequential_parity.add_argument("--updates",type=int,default=8)
    sequential_parity.add_argument("--mc-samples",type=int,default=3)
    sequential_parity.add_argument("--batch-size",type=int,default=7)
    sequential_parity.add_argument("--atol",type=float,default=2e-6)
    sequential_parity.add_argument("--rtol",type=float,default=2e-5)
    prepare_dataset=sub.add_parser("prepare-plan-data",
        help="Prepare and fingerprint all unique source datasets before parallel runs")
    prepare_dataset.add_argument("--plan-path",required=True)
    prepare_dataset.add_argument("--data-root",default="data")
    prepare_dataset.add_argument("--output",required=True)
    prepare_dataset.add_argument("--no-download",action="store_true")
    verify_dataset=sub.add_parser("verify-plan-data",
        help="Verify source, plan, split and data-root evidence before workers")
    verify_dataset.add_argument("--plan-path",required=True)
    verify_dataset.add_argument("--data-root",default="data")
    verify_dataset.add_argument("--receipt",required=True)
    freeze_schedules=sub.add_parser("freeze-schedules",
        help="Freeze full per-step nominal drift truth for every planned scientific condition")
    freeze_schedules.add_argument("--plan-path",required=True)
    freeze_schedules.add_argument("--output",required=True)
    freeze_schedules.add_argument("--expected-jobs",type=int,default=None)
    verify_schedules=sub.add_parser("verify-schedules",
        help="Recompute exact frozen drift trajectory hashes before scientific dispatch")
    verify_schedules.add_argument("--plan-path",required=True)
    verify_schedules.add_argument("--receipt",required=True)
    verify_schedules.add_argument("--expected-jobs",type=int,default=None)
    factorial=sub.add_parser("audit-factorial",
        help="Audit every predeclared R x severity x seed x method cell")
    factorial.add_argument("--plan-path",required=True)
    factorial.add_argument("--output",required=True)
    factorial.add_argument("--reuse-if-valid",action="store_true",
        help="Reuse only identical source-and-plan factorial audit evidence")
    factorial.add_argument("--rates",default="0,50,200,800,3200")
    factorial.add_argument("--severities",default="mild,medium,strong")
    factorial.add_argument("--seeds",default="41,42,43,44,45")
    factorial.add_argument("--methods",
        default="none,proposal_constant,proposal_global,proposal_selective")
    factorial.add_argument("--allow-exploratory-model",action="store_true")
    factorial.add_argument("--allow-unbalanced-schedule",action="store_true")
    historical_inference=sub.add_parser("audit-historical-inference",
        help="Compare all five original author BGD test inference rules")
    historical_inference.add_argument("--run-dir",required=True)
    historical_inference.add_argument("--data-root",default="data")
    historical_inference.add_argument("--output",required=True)
    historical_inference.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    historical_inference.add_argument(
        "--modes",default="map,test_mc,committee,agg_softmax,init_std")
    historical_inference.add_argument("--mc-samples",type=int,default=10)
    historical_inference.add_argument("--committee-size",type=int,default=10)
    historical_inference.add_argument("--batch-size",type=int,default=256)
    requirements_parser=sub.add_parser("audit-requirements",
        help="Audit all 181 requirements against code, tests and docs")
    requirements_parser.add_argument("--root",default=".")
    requirements_parser.add_argument("--output",required=True)
    requirements_parser.add_argument("--strict",action="store_true",
        help="Require every requirement mapped and independently verified")
    requirements_parser.add_argument("--reuse-if-valid",action="store_true",
        help="Reuse only an identical requirement audit for current roadmap")
    pipeline_status_parser = sub.add_parser(
        "pipeline-status", help="Audit source-first research stage receipts without execution")
    pipeline_status_parser.add_argument("--root", default=".")
    pipeline_status_parser.add_argument("--device", choices=("auto","cpu","cuda"),
                                        default="auto")
    pipeline_run_parser = sub.add_parser(
        "pipeline-run", help="Execute one explicitly selected source-first stage")
    pipeline_run_parser.add_argument("--stage", required=True,
        choices=("verify","calibrate","pilot","primary","diagnose","aggregate","analyze"))
    pipeline_run_parser.add_argument("--root", default=".")
    pipeline_run_parser.add_argument("--device", choices=("auto","cpu","cuda"),
                                     default="auto")
    pipeline_run_parser.add_argument("--no-reuse", action="store_true",
                                     help="Refuse even a valid existing stage receipt")
    args = parser.parse_args(argv)

    if args.command == "plan-cusum-treatments":
        from .detector_treatment_plans import (
            plan_cusum_treatments,detector_policy_label)
        parse_ints=lambda raw:tuple(int(x.strip()) for x in raw.split(",") if x.strip())
        parse_strs=lambda raw:tuple(x.strip() for x in raw.split(",") if x.strip())
        base=_base_config(args)
        jobs=plan_cusum_treatments(base,variant=args.variant,
             seeds=parse_ints(args.seeds),rates=parse_ints(args.rates),
             severities=parse_strs(args.severities),
             methods=parse_strs(args.methods))
        write_plan(jobs,args.plan_path)
        print(json.dumps({"variant":args.variant,"jobs":len(jobs),
              "policy":detector_policy_label(base),
              "plan":args.plan_path,"training_executed":False},indent=2))
        return
    if args.command == "signflip-resolution":
        from .signflip_resolution import signflip_resolution
        result=signflip_resolution(
            args.paired_seeds,args.hypotheses,
            alpha=args.alpha,mc_iterations=args.iterations,
            exact_max_n=args.exact_max_n)
        print(json.dumps(result,indent=2,sort_keys=True))
        if args.strict_holm and not result["estimator_holm_any_rejection_possible"]:
            raise RuntimeError(
                "Prespecified exact paired sign-flip design cannot attain "
                "Holm-corrected significance for any outcome")
        return
    if args.command == "signflip-plan-preflight":
        from .signflip_plan_preflight import preflight_signflip_plan
        report=preflight_signflip_plan(
            args.plan_path,control=args.control,
            treatments=tuple(
                p.strip() for p in args.treatments.split(",") if p.strip()),
            metrics=tuple(p.strip() for p in args.metrics.split(",") if p.strip()),
            expected_jobs=args.expected_jobs,
            expected_conditions=args.expected_conditions,
            expected_hypotheses=args.expected_hypotheses,
            same_seeds_across_conditions=not args.allow_unbalanced_seeds,
            alpha=args.alpha,mc_iterations=args.iterations,
            exact_max_n=args.exact_max_n)
        print(json.dumps(report,indent=2,sort_keys=True))
        if args.strict_holm and not report["all_conditions_estimator_holm_reachable"]:
            raise RuntimeError(
                "Frozen research plan cannot attain Holm-corrected "
                "two-sided exact sign-flip significance for every condition")
        return
    if args.command == "analyze-paired-multitest":
        from .paired_multitest import analyze_multitest_csv
        metrics=tuple(x.strip() for x in args.metrics.split(",") if x.strip())
        result=analyze_multitest_csv(args.csv,args.output,
            control=args.control,treatment=args.treatment,metrics=metrics,
            bootstrap_samples=args.bootstrap_samples,
            iterations=args.permutations,seed=args.seed,
            allow_incomplete_pairs=args.allow_incomplete_pairs,
            confirmatory_plan=args.confirmatory_plan,
            expected_total_jobs=args.expected_jobs,
            expected_pairing_strata=args.expected_strata,
            required_methods=tuple(
                part.strip() for part in args.required_methods.split(",")
                if part.strip()),
            output_root=args.output_root,
            treatments=(tuple(x.strip() for x in args.treatments.split(",")
                              if x.strip())
                        if args.treatments is not None else None))
        print(json.dumps({"output":args.output,
                          "hypothesis_family_size":result["hypothesis_family_size"],
                          "missing_pairs":len(result["missing_pairs"]),
                          "evidence_status":result["evidence_gate"]["status"]},indent=2))
        return
    if args.command == "diagnose-run":
        from .stagewise_diagnostics import export_diagnostics
        targets=(json.loads(Path(args.targets).read_text())
                 if args.targets else None)
        report=export_diagnostics(args.run_dir,args.output,targets)
        print(json.dumps({"output":args.output,
                          "artifact_valid":report["artifact_valid"],
                          "ready_for_scientific_aggregation":
                              report["ready_for_scientific_aggregation"],
                          "flags":len(report["flags"])},indent=2))
        return
    if args.command == "diagnose-suite":
        from .suite_diagnostics import diagnose_suite
        methods=tuple(x.strip() for x in args.required_methods.split(",")
                      if x.strip())
        targets=(json.loads(Path(args.targets).read_text()) if args.targets
                 else None)
        result=diagnose_suite(args.plan_path,args.output,
            output_root=args.output_root,expected_jobs=args.expected_jobs,
            expected_strata=args.expected_strata,
            required_methods=methods,acceptance_targets=targets)
        print(json.dumps({"output":args.output,
                          "evaluated_jobs":result["evaluated_job_count"],
                          "warning_counts":result["warning_counts"],
                          "integrity_failures":0},indent=2))
        return
    if args.command == "calibrate-passive":
        from .passive_alarm_calibration import freeze_passive_alarm_threshold
        params=(
            {"ph_delta":args.ph_delta,"cooldown":args.cooldown}
            if args.detector=="page_hinkley" else
            {"hazard":args.bocpd_hazard,"prior_mean":args.bocpd_prior_mean,
             "prior_kappa":args.bocpd_prior_kappa,
             "prior_alpha":args.bocpd_prior_alpha,
             "prior_beta":args.bocpd_prior_beta,
             "max_hypotheses":args.bocpd_max_hypotheses,
             "cooldown":args.cooldown}
            if args.detector=="bocpd" else {})
        candidates=tuple(float(x.strip()) for x in args.candidates.split(",")
                         if x.strip())
        result=freeze_passive_alarm_threshold(args.run_dir,args.output,
            detector=args.detector,candidates=candidates,parameters=params,
            target_fpr=args.target_fpr,minimum_runs=args.min_runs,
            minimum_steps=args.min_steps)
        print(json.dumps({"output":args.output,
                          "selected":result["selected"],
                          "source_count":result["source_count"],
                          "independent_audit_passed":False},indent=2))
        return
    if args.command == "audit-passive":
        from .passive_alarm_calibration import audit_passive_alarm_threshold
        result=audit_passive_alarm_threshold(
            args.calibration,args.run_dir,args.output,
            minimum_runs=args.min_runs,minimum_steps=args.min_steps)
        print(json.dumps({"output":args.output,
                          "independent_audit_passed":
                              result["independent_audit_passed"],
                          "false_alarms_per_1000":
                              result["false_alarms_per_1000"]},indent=2))
        return
    if args.command == "environment-report":
        from .runtime_manifest import save_environment
        report=save_environment(args.root,args.output)
        print(json.dumps({"output":args.output,
                          "runtime_sha256":report["runtime_sha256"],
                          "cuda_available":report["cuda_available"]},indent=2))
        return
    if args.command == "bundle-research":
        from .research_bundle import export_research_bundle
        result=export_research_bundle(args.root,args.plan_path,
                                      args.output,draft=args.draft)
        print(json.dumps(result,indent=2))
        return
    if args.command == "verify-research-bundle":
        from .research_bundle import validate_research_bundle
        print(json.dumps(validate_research_bundle(args.bundle),indent=2))
        return
    if args.command == "dispatch-parallel":
        from .parallel_dispatch import run_parallel_dispatch
        ids=tuple(int(v.strip()) for v in args.gpu_ids.split(",") if v.strip())
        result=run_parallel_dispatch(
            args.plan_path,output=args.output,device=args.device,
            gpu_ids=ids,max_jobs_per_device=args.max_jobs_per_device,
            expected_jobs=args.expected_jobs,data_root=args.data_root,
            eval_split=args.eval_split,timeout_seconds=args.timeout_seconds,
            dry_run=args.dry_run,dataset_receipt=args.dataset_receipt,
            schedule_receipt=args.schedule_receipt)
        print(json.dumps(result,indent=2))
        return
    if args.command == "plan-gate-q":
        from .gate_q_calibration import (
            plan_gate_budget_sources,plan_frozen_gate_budget_audit)
        modes=tuple(x.strip() for x in args.methods.split(",") if x.strip())
        strengths=tuple(float(x.strip()) for x in args.strengths.split(",") if x.strip())
        seeds=(None if args.seeds is None else
               tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()))
        if args.role == "gate_budget_audit":
            if args.calibration is None:
                raise ValueError("Independent gate-Q audit requires frozen --calibration")
            jobs=plan_frozen_gate_budget_audit(_base_config(args),
                frozen_calibration=args.calibration,
                seeds=(9750,9751) if seeds is None else seeds)
        else:
            if args.calibration is not None:
                raise ValueError("Calibration document cannot be reused for fit plan")
            jobs=plan_gate_budget_sources(_base_config(args),role=args.role,
                 methods=modes,strengths=strengths,seeds=seeds)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"role":args.role,"jobs":len(jobs),
            "plan":args.plan_path,"training_executed":False},indent=2))
        return
    if args.command == "freeze-gate-q":
        from .gate_q_calibration import freeze_gate_budget
        result=freeze_gate_budget(args.reference_run_dir,
            args.candidate_run_dir,args.output,
            methods=tuple(x.strip() for x in args.methods.split(",") if x.strip()),
            strengths=tuple(float(x.strip()) for x in args.strengths.split(",") if x.strip()),
            minimum_seeds=args.min_seeds,minimum_steps=args.min_steps,
            maximum_mean_gap=args.max_mean_gap,maximum_worst_gap=args.max_worst_gap)
        print(json.dumps({"output":args.output,
            "selected_strengths":result["selected_strengths"],
            "independent_audit_passed":False},indent=2))
        return
    if args.command == "audit-gate-q":
        from .gate_q_calibration import audit_gate_budget
        result=audit_gate_budget(args.calibration,args.reference_run_dir,
            args.candidate_run_dir,args.output,minimum_seeds=args.min_seeds,
            minimum_steps=args.min_steps)
        print(json.dumps({"output":args.output,
            "independent_audit_passed":result["independent_audit_passed"],
            "audited_gaps":result["selected_audit_gaps"]},indent=2))
        return
    if args.command == "audit-variance":
        from .variance_audit import audit_completed_run_variance
        report=audit_completed_run_variance(args.run_dir,
            output=args.output,relative_tolerance=args.relative_tolerance)
        print(json.dumps({"output":args.output,
                          "cumulative_accounting_passed":
                              report["cumulative_accounting_passed"],
                          "cumulative_injected_q_per_parameter":
                              report["cumulative_injected_q_per_parameter"],
                          "phase_q":report["phase_q"]},indent=2))
        return
    if args.command == "plan-matched-gate-q":
        from .gate_q_calibration import plan_frozen_gate_q_treatments
        seeds=tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        jobs=plan_frozen_gate_q_treatments(_base_config(args),
             calibration=args.calibration,audit=args.audit,seeds=seeds)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"jobs":len(jobs),"seeds":seeds,
                          "plan":args.plan_path,
                          "evidence_status":"independently_audited",
                          "training_executed":False},indent=2))
        return
    if args.command == "analyze-hierarchical":
        from .hierarchical_rate import export_hierarchical_rq1
        strings=lambda raw:tuple(x.strip() for x in raw.split(",") if x.strip())
        integers=lambda raw:tuple(int(x) for x in strings(raw))
        result=export_hierarchical_rq1(args.csv,args.output,
            methods=strings(args.methods),metrics=strings(args.metrics),
            rates=integers(args.rates),severities=strings(args.severities),
            seeds=integers(args.seeds),
            severity_interactions=not args.no_severity_interactions)
        print(json.dumps({"output":args.output,
                          "models":result["model_count"],
                          "converged":result["converged_count"],
                          "multiplicity_family":result["statistical_family_size"]},
                         indent=2))
        if (not args.allow_fit_failures and
                result["converged_count"]!=result["model_count"]):
            raise RuntimeError("Some mixed-effects fits failed; report is not a validated inference artifact")
        return
    if args.command == "audit-detector-curve":
        from .detector_operating_curve import audit_completed_detector_curve
        thresholds=tuple(float(x.strip()) for x in
                         args.thresholds.split(",") if x.strip())
        tolerances=tuple(int(x.strip()) for x in
                         args.onset_tolerances.split(",") if x.strip())
        result=audit_completed_detector_curve(args.run_dir,args.output,
            score=args.signal,thresholds=thresholds,
            onset_tolerances=tolerances,warmup=args.warmup,
            cooldown=args.cooldown)
        print(json.dumps({"output":args.output,
                          "signal":result["signal"],
                          "operating_points":len(result["operating_points"]),
                          "threshold_selection_allowed":False},indent=2))
        return
    if args.command == "audit-bgd-parity":
        from .bgd_sequential_parity import export_sequential_bgd_parity
        report=export_sequential_bgd_parity(args.output,
            seed=args.seed,updates=args.updates,mc_samples=args.mc_samples,
            batch_size=args.batch_size,backbone=args.backbone,
            atol=args.atol,rtol=args.rtol)
        print(json.dumps({"output":args.output,
                          "status":report["status"],
                          "all_steps_passed":report["all_steps_passed"],
                          "updates":report["updates"],
                          "backbone":report["backbone"]},indent=2))
        return
    if args.command == "prepare-plan-data":
        from .dataset_preparation import prepare_plan_datasets
        receipt=prepare_plan_datasets(
            args.plan_path,data_root=args.data_root,output=args.output,
            download=not args.no_download)
        print(json.dumps({"output":args.output,
                          "job_count":receipt["plan_job_count"],
                          "prepared_groups":receipt["prepared_group_count"],
                          "training_executed":False},indent=2))
        return
    if args.command == "verify-plan-data":
        from .dataset_preparation import verify_dataset_preparation
        result=verify_dataset_preparation(
            args.plan_path,args.receipt,data_root=args.data_root)
        print(json.dumps(result,indent=2))
        return
    if args.command == "freeze-schedules":
        from .schedule_bundle import freeze_schedule_bundle
        report=freeze_schedule_bundle(args.plan_path,output=args.output,
                                      expected_jobs=args.expected_jobs)
        print(json.dumps({"output":args.output,
                          "job_count":report["job_count"],
                          "unique_schedules":report["unique_schedule_count"],
                          "training_executed":False},indent=2))
        return
    if args.command == "verify-schedules":
        from .schedule_bundle import verify_schedule_bundle
        report=verify_schedule_bundle(args.plan_path,args.receipt,
                                      expected_jobs=args.expected_jobs)
        print(json.dumps(report,indent=2))
        return
    if args.command == "audit-factorial":
        from .factorial_audit import audit_predeclared_factorial
        strings=lambda raw:tuple(item.strip()
            for item in raw.split(",") if item.strip())
        ints=lambda raw:tuple(int(value) for value in strings(raw))
        audit_args={
            "rates":ints(args.rates),"severities":strings(args.severities),
            "seeds":ints(args.seeds),"methods":strings(args.methods),
            "require_source_original":not args.allow_exploratory_model,
            "require_balanced":not args.allow_unbalanced_schedule,
        }
        if args.reuse_if_valid and Path(args.output).exists():
            result=audit_predeclared_factorial(args.plan_path,**audit_args)
            previous=json.loads(Path(args.output).read_text())
            if previous!=result:
                raise ValueError("Existing RQ1 factorial audit is stale or altered")
        else:
            result=audit_predeclared_factorial(
                args.plan_path,output=args.output,**audit_args)
        print(json.dumps({"output":args.output,
            "complete":result["complete"],
            "expected_jobs":result["expected_jobs"],
            "observed_jobs":result["observed_jobs"],
            "normalized_protocol_sha256":
                result["normalized_protocol_sha256"]},indent=2))
        return
    if args.command == "audit-historical-inference":
        from .historical_inference import audit_completed_original_inference
        modes=tuple(x.strip() for x in args.modes.split(",") if x.strip())
        result=audit_completed_original_inference(
            args.run_dir,data_root=args.data_root,output=args.output,
            device=args.device,modes=modes,mc_samples=args.mc_samples,
            committee_size=args.committee_size,batch_size=args.batch_size)
        print(json.dumps({
            "output":args.output,
            "modes":result["inference_rules"],
            "run":result["run_dir"],
            "training_performed":False,
        },indent=2))
        return
    if args.command == "audit-requirements":
        from .requirement_audit import export_requirement_coverage
        report=export_requirement_coverage(
            args.root,args.output,strict=args.strict,
            reuse_if_valid=args.reuse_if_valid)
        print(json.dumps({
            "output":args.output,
            "structurally_valid":report["structurally_valid"],
            "all_requirement_coverage_complete":
                report["all_requirement_coverage_complete"],
            "mapped_source":report["mapped_source_requirements"],
            "mapped_tests":report["mapped_test_requirements"],
            "mapping_gaps":report["mapping_gap_count"],
            "missing_paths":report["missing_path_count"],
            "test_execution_verified":False,
        },indent=2))
        return
    if args.command == "pipeline-status":
        from .research_pipeline import pipeline_status
        print(json.dumps(pipeline_status(args.root, device=args.device),indent=2))
        return
    if args.command == "pipeline-run":
        from .research_pipeline import run_stage
        stage=run_stage(args.root,args.stage,device=args.device,
                        resume_valid=not args.no_reuse)
        print(json.dumps(stage,indent=2))
        return
    if args.command == "plan-detector-calibration":
        from .detector_ablation_plans import (
            plan_detector_calibration, SIGNAL_VARIANTS)
        variants = (tuple(SIGNAL_VARIANTS) if args.variants == "all" else
                    tuple(v.strip() for v in args.variants.split(",") if v.strip()))
        seeds = (None if args.seeds is None else
                 tuple(int(v.strip()) for v in args.seeds.split(",") if v.strip()))
        jobs=plan_detector_calibration(_base_config(args),stage=args.stage,
                                       variants=variants,seeds=seeds)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"stage":args.stage,"variants":variants,
                          "jobs":len(jobs),"plan":args.plan_path},indent=2))
        return
    if args.command == "plan-bgd-controls":
        from .bgd_control_plans import plan_bgd_controls
        seeds=tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        methods=tuple(x.strip() for x in args.methods.split(",") if x.strip())
        jobs=plan_bgd_controls(_base_config(args),seeds=seeds,methods=methods)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"methods":methods,"seeds":seeds,
                          "jobs":len(jobs),"plan":args.plan_path},indent=2))
        return
    if args.command == "plan-gate-study":
        from .gate_study_planner import plan_gate_study
        seeds=tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        jobs=plan_gate_study(_base_config(args),study=args.study,seeds=seeds)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"study":args.study,"seeds":seeds,
                          "jobs":len(jobs),"plan":args.plan_path},indent=2))
        return
    if args.command == "plan-persistence-calibration":
        from .detector_ablation_plans import plan_persistence_calibration
        modes=tuple(v.strip() for v in args.variants.split(",") if v.strip())
        seeds=(None if args.seeds is None else
               tuple(int(v.strip()) for v in args.seeds.split(",") if v.strip()))
        jobs=plan_persistence_calibration(_base_config(args),stage=args.stage,
                                          variants=modes,seeds=seeds)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"stage":args.stage,"variants":modes,
                          "jobs":len(jobs),"plan":args.plan_path},indent=2))
        return
    if args.command == "study-list":
        from .study_planner import STUDIES
        print(json.dumps(STUDIES, indent=2))
        return
    if args.command == "study-plan":
        from .study_planner import plan_study
        seeds = tuple(int(v.strip()) for v in args.seeds.split(",") if v.strip())
        methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
        jobs = plan_study(_base_config(args),study=args.study,
                          seeds=seeds,methods=methods)
        write_plan(jobs,args.plan_path)
        print(json.dumps({"study":args.study,"jobs":len(jobs),
                          "plan":args.plan_path},indent=2))
        return
    if args.command == "defaults":
        print(json.dumps(RunConfig().as_dict(), indent=2))
        return
    if args.command == "vbs-neural":
        from .vbs_experiment import (
            VBSRunConfig,run_vbs_experiment,validate_vbs_experiment)
        from .provenance import source_fingerprint
        cfg=VBSRunConfig.load(args.config)
        if args.device is not None:
            cfg=replace(cfg,device=args.device)
        resume=args.resume
        if args.ensure:
            out=Path(cfg.output_dir)
            manifest_file=out/"vbs_manifest.json"
            summary_file=out/"vbs_summary.json"
            checkpoint_file=out/"vbs_checkpoint.pt"
            if manifest_file.is_file():
                manifest=json.loads(manifest_file.read_text())
                if (manifest.get("config_digest")!=cfg.digest() or
                        manifest.get("eval_split")!=args.eval_split or
                        manifest.get("code_fingerprint")!=source_fingerprint()):
                    raise ValueError("Existing neural VBS artifact has different configuration/split/source")
                if summary_file.is_file():
                    existing=json.loads(summary_file.read_text())
                    if existing.get("status")=="completed":
                        audit=validate_vbs_experiment(out)
                        if not audit["valid"]:
                            raise ValueError(
                                f"Completed neural VBS artifact fails validation: {audit['problems']}")
                        print(json.dumps({"status":"reused_valid_completed",
                                          "output":str(out),"config_digest":cfg.digest()}))
                        return
                    if existing.get("status")!="partial":
                        raise ValueError("Invalid neural VBS existing summary status")
                if not checkpoint_file.is_file():
                    raise RuntimeError("Neural VBS cannot resume without full checkpoint")
                resume=True
            elif any(p.exists() for p in (
                    summary_file,checkpoint_file,
                    out/"vbs_prequential.jsonl",out/"vbs_environment_truth.jsonl")):
                raise RuntimeError("Unverifiable neural VBS artifacts without manifest")
        result=run_vbs_experiment(
            cfg,data_root=args.data_root,download=not args.no_download,
            eval_split=args.eval_split,resume=resume,
            stop_after=args.stop_after)
        if result.get("status")=="completed":
            audit=validate_vbs_experiment(cfg.output_dir)
            if not audit["valid"]:
                raise RuntimeError(
                    f"Completed neural VBS result failed validation: {audit['problems']}")
        print(json.dumps(result,indent=2))
        return
    if args.command == "vbs-validate":
        from .vbs_experiment import validate_vbs_experiment
        result=validate_vbs_experiment(
            args.output,replay_heldout=args.replay_heldout,
            data_root=args.data_root)
        print(json.dumps(result,indent=2))
        if not result["valid"]:
            raise SystemExit(2)
        return
    if args.command == "validate":
        verdict = validate_run(args.output)
        if args.replay_heldout and verdict["valid"]:
            from .replay_main import replay_final_evaluation
            try:
                replay = replay_final_evaluation(args.output,
                    data_root=args.data_root,atol=args.replay_atol)
                verdict["heldout_replay"]=replay
                verdict["valid"] = verdict["valid"] and replay["valid"]
            except (ValueError, RuntimeError, FileNotFoundError) as exc:
                verdict["heldout_replay"]={"valid":False,"error":str(exc)}
                verdict["valid"]=False
        print(json.dumps(verdict, indent=2))
        if not verdict["valid"]:
            raise SystemExit(2)
        return
    if args.command == "preflight-plan":
        from .plan_preflight import preflight_plan
        report=preflight_plan(args.plan_path,expected_jobs=args.expected_jobs)
        if args.output:
            destination=Path(args.output)
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({"plan":report["plan"],"job_count":report["job_count"],
                          "scenario_counts":report["scenario_counts"],
                          "dataset_counts":report["dataset_counts"],
                          "method_counts":report["method_counts"],
                          "hardware_execution":False},indent=2))
        return
    if args.command == "audit-plan":
        from .suite_audit import audit_suite
        methods = (tuple(m.strip() for m in args.required_methods.split(",") if m.strip())
                   if args.required_methods is not None else None)
        result = audit_suite(args.plan_path, required_methods=methods,
                             check_results=not args.plan_only,
                             expected_total_jobs=args.expected_jobs,
                             expected_pairing_strata=args.expected_strata,
                             method_dimension=args.method_dimension)
        if args.output:
            out=Path(args.output)
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
        if not result["complete"]:
            raise SystemExit(2)
        return
    if args.command == "aggregate":
        print(json.dumps(aggregate(args.plan_path, args.output), indent=2))
        return
    if args.command == "detectors":
        from .passive_detectors import replay_passive
        value = replay_passive(args.run_dir, detector=args.detector,
            bocpd_hazard=args.bocpd_hazard,
            bocpd_threshold=args.bocpd_threshold,
            bocpd_prior_mean=args.bocpd_prior_mean,
            bocpd_prior_beta=args.bocpd_prior_beta,
            bocpd_max_hypotheses=args.bocpd_max_hypotheses)
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(value, indent=2)+"\n")
        print(json.dumps(value, indent=2))
        return
    if args.command == "analyze-adaptation":
        from .adaptation_event_analysis import analyze_adaptation_events
        result=analyze_adaptation_events(
            args.csv,output=args.output,tau=args.tau,
            allow_incomplete=args.allow_incomplete,
            paired_control=args.paired_control,
            paired_treatment=args.paired_treatment,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed)
        print(json.dumps({"strata":result["num_strata"],
                          "output":args.output},indent=2))
        return
    if args.command == "analyze":
        from .analysis import export_analysis
        print(json.dumps(export_analysis(args.csv, args.output), indent=2))
        return
    if args.command == "external-reference":
        from .reference_sources import fetch_reference
        print(json.dumps(fetch_reference(args.method, args.directory,
                    run_git=not args.describe), indent=2))
        return
    if args.command == "calibrate-detector":
        from .detector_calibration import fit_stationary_detector
        print(json.dumps(fit_stationary_detector(
            args.run_dir, output=args.output,
            target_false_alarms_per_1000=args.target_fpr,
            min_observations=args.min_observations), indent=2))
        return
    if args.command == "calibrate-cusum":
        from .proposal_calibration import fit_cusum_calibration
        from .frozen_artifacts import write_or_revalidate
        result=write_or_revalidate(
            lambda target: fit_cusum_calibration(
                args.run_dir, target,
                min_observations=args.min_observations,
                threshold_run_dirs=args.threshold_run_dir,
                target_fpr=args.target_fpr),
            args.output, reuse_if_valid=args.reuse_if_valid)
        print(json.dumps(result, indent=2))
        return
    if args.command == "audit-cusum":
        from .proposal_audit import audit_frozen_cusum
        from .frozen_artifacts import write_or_revalidate
        report = write_or_revalidate(
            lambda target: audit_frozen_cusum(
                args.calibration, args.run_dir, target,
                min_runs=args.min_runs, min_steps=args.min_steps),
            args.output, reuse_if_valid=args.reuse_if_valid)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(2)
        return
    if args.command == "audit-closed-loop":
        from .proposal_closed_loop import audit_closed_loop_stationarity
        from .frozen_artifacts import write_or_revalidate
        result = write_or_revalidate(
            lambda target: audit_closed_loop_stationarity(
                args.calibration, args.passive_audit, args.run_dir, target,
                min_runs=args.min_runs, min_steps=args.min_steps,
                max_normalized_q=args.max_normalized_q),
            args.output, reuse_if_valid=args.reuse_if_valid)
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit(2)
        return
    if args.command == "calibrate-adaptation":
        from .reference_targets import run_stationary_targets
        print(json.dumps(run_stationary_targets(
              _base_config(args), output=args.targets_output,
              reference_steps=args.reference_steps,
              data_root=args.data_root), indent=2))
        return
    if args.command == "calibrate-proposal-constant":
        from .constant_budget import freeze_proposal_constant_budget
        from .frozen_artifacts import write_or_revalidate
        result=write_or_revalidate(
            lambda target: freeze_proposal_constant_budget(
                args.run_dir, target, minimum_steps=args.min_steps),
            args.output, reuse_if_valid=args.reuse_if_valid)
        print(json.dumps(result, indent=2))
        return
    if args.command == "calibrate-constant":
        from .calibration import freeze_constant_level_from_validation
        print(json.dumps(freeze_constant_level_from_validation(
                    args.run_dir, args.output), indent=2))
        return
    if args.command == "plots":
        from .plots import create_plots
        print(json.dumps(create_plots(args.csv, args.output), indent=2))
        return
    if args.command == "run-plan":
        if args.limit < 0:
            raise ValueError("--limit must be nonnegative (0 means all jobs)")
        jobs = read_plan(args.plan_path)
        if args.job_index is not None:
            if args.job_index < 0 or args.job_index >= len(jobs):
                raise ValueError("--job-index is outside the planned job ledger")
            if args.limit:
                raise ValueError("--limit cannot be combined with --job-index")
            jobs = [jobs[args.job_index]]
        elif args.limit > 0:
            jobs = jobs[:args.limit]
        for i, job in enumerate(jobs, 1):
            # Load the requested targets BEFORE examining reusable results.
            # A different target document changes the scientific outcome
            # even if the optimizer's weights and config are identical.
            targets = None
            if args.adaptation_targets is not None:
                from .reference_targets import load_adaptation_targets
                targets = load_adaptation_targets(args.adaptation_targets, job)
            out = Path(job.output_dir)
            manifest_path = out / "manifest.json"
            if manifest_path.exists():
                existing_manifest = json.loads(manifest_path.read_text())
                if existing_manifest.get("config_digest") != job.digest():
                    raise ValueError(
                        f"Run directory {out} belongs to a DIFFERENT planned "
                        "configuration; never reuse, resume, or overwrite it")
                _require_target_identity(existing_manifest, targets,
                                         job.stream.num_domains)
            if (out/"summary.json").exists():
                recorded_summary = json.loads((out/"summary.json").read_text())
                audit = validate_run(out)
                if recorded_summary.get("status") == "completed":
                    if not audit["valid"]:
                        raise ValueError(
                            f"Completed planned result {out} fails scientific "
                            f"validation; never resume or overwrite it: "
                            f"{audit['problems']}")
                    existing = json.loads((out/"manifest.json").read_text())
                    if existing["evaluation_split"] != args.eval_split:
                        raise ValueError(
                            f"Existing result {out} uses {existing['evaluation_split']} "
                            f"rather than requested {args.eval_split}; use a fresh output directory")
                    if not audit.get("source_code_matches_current", False):
                        raise ValueError(
                            f"Existing result {out} comes from a different source revision; "
                            "do not silently reuse historical results")
                    print(f"[{i}/{len(jobs)}] Reusing valid {out}")
                    continue
                if recorded_summary.get("status") != "partial":
                    raise ValueError(
                        f"Planned result {out} has invalid summary status; "
                        "only incomplete partial jobs may be resumed")
            print(f"[{i}/{len(jobs)}] {out}", flush=True)
            checkpoint_exists = (out/"training_checkpoint.pt").exists()
            manifest_exists = (out/"manifest.json").exists()
            auto_resume = checkpoint_exists and manifest_exists
            if manifest_exists and not checkpoint_exists:
                raise RuntimeError(f"Interrupted job without checkpoint: {out}")
            result = train_run(job, data_root=args.data_root,
                               download=not args.no_download,
                               eval_split=args.eval_split,
                               resume=args.resume or auto_resume,
                               adaptation_targets=targets)
            if result.get("status") != "completed":
                raise RuntimeError(
                    f"Planned job did not complete all stream steps: {out}, "
                    f"status={result.get('status')!r}")
            verified = validate_run(out)
            if not verified["valid"] or not verified["source_code_matches_current"]:
                raise RuntimeError(
                    f"Planned job completed but FAILED source-matched scientific "
                    f"validation: {out}, problems={verified['problems']}")
            if verified["config_digest"] != job.digest():
                raise RuntimeError(
                    f"Planned job has a different configuration SHA256: {out}")
            print(json.dumps({"job": str(out), "status": "completed_validated",
                              "config_digest": job.digest()}))
        return
    if args.command == "smoke":
        cfg = RunConfig()
        cfg = replace(cfg, stream=replace(cfg.stream, name="synthetic",
                      num_domains=2, total_steps=10, transition_steps=2,
                      batch_size=8, validation_size=0, max_eval_examples=20),
                      bgd=replace(cfg.bgd, mc_samples=2, prediction_samples=2),
                      detector=replace(cfg.detector, warmup_steps=2),
                      diffusion=replace(cfg.diffusion, mode="selective"),
                      output_dir=args.output, device=args.device,
                      evaluation_interval=5, checkpoint_interval=5)
        print(json.dumps(train_run(cfg, eval_split="test"), indent=2))
        return
    cfg = _base_config(args)
    if args.command == "download":
        if cfg.stream.name != "synthetic":
            from .replay_main import _dataset
            pools = _dataset(cfg, "data", True)
            print(json.dumps({"train": len(pools[0][1]), "validation": len(pools[1][1]),
                              "test": len(pools[2][1])}))
        else:
            print("Synthetic dataset requires no download")
        return
    if args.command == "plan":
        seeds = tuple(int(s) for s in args.seeds.split(","))
        jobs = planned_configs(cfg, stage=args.stage, seeds=seeds)
        write_plan(jobs, args.plan_path)
        print(json.dumps({"planned": len(jobs), "manifest": args.plan_path}, indent=2))
        return
    if args.command in {"run", "ensure-run"}:
        targets = None
        if args.adaptation_targets is not None:
            from .reference_targets import load_adaptation_targets
            targets = load_adaptation_targets(args.adaptation_targets, cfg)
        if args.command == "ensure-run":
            from .provenance import source_fingerprint
            out = Path(cfg.output_dir)
            manifest_path = out/"manifest.json"
            summary_path = out/"summary.json"
            checkpoint_path = out/"training_checkpoint.pt"
            has_manifest = manifest_path.exists()
            has_summary = summary_path.exists()
            has_checkpoint = checkpoint_path.exists()
            if has_manifest:
                manifest = json.loads(manifest_path.read_text())
                if (manifest.get("config_digest") != cfg.digest() or
                        manifest.get("evaluation_split") != args.eval_split):
                    raise ValueError(
                        "ensure-run found existing output with a different "
                        "configuration or evaluation split")
                if manifest.get("code_fingerprint") != source_fingerprint():
                    raise ValueError("ensure-run source code revision mismatch")
                _require_target_identity(manifest, targets,
                                         cfg.stream.num_domains)
            elif has_summary or has_checkpoint:
                raise RuntimeError("ensure-run found artifacts without a manifest")
            if has_summary:
                summary = json.loads(summary_path.read_text())
                if summary.get("status") == "completed":
                    verdict = validate_run(out)
                    if not verdict["valid"] or not verdict["source_code_matches_current"]:
                        raise ValueError(
                            f"ensure-run completed artifact is invalid: {verdict['problems']}")
                    print(json.dumps({"status":"reused_valid_completed",
                                      "config_digest":cfg.digest(),
                                      "output":str(out)}))
                    return
                if summary.get("status") != "partial":
                    raise ValueError("ensure-run refuses unknown or failed summary status")
            if has_manifest and not has_checkpoint:
                raise RuntimeError("ensure-run cannot recover without a matching checkpoint")
            auto_resume = has_manifest and has_checkpoint
            result = train_run(
                cfg, data_root=args.data_root, download=not args.no_download,
                eval_split=args.eval_split, resume=args.resume or auto_resume,
                adaptation_targets=targets)
            if result["status"] != "completed":
                raise RuntimeError("ensure-run did not complete all planned stream steps")
            verdict = validate_run(out)
            if not verdict["valid"] or not verdict["source_code_matches_current"]:
                raise RuntimeError(
                    f"ensure-run completed but fails scientific validation: {verdict['problems']}")
            print(json.dumps({"status":"completed_validated",
                              "config_digest":cfg.digest(),
                              "output":str(out)}))
            return
        print(json.dumps(train_run(cfg, data_root=args.data_root,
                      download=not args.no_download, eval_split=args.eval_split,
                      resume=args.resume, stop_after=args.stop_after,
                      adaptation_targets=targets), indent=2))
        return
    raise AssertionError("Unreachable CLI command")


if __name__ == "__main__":
    main()
