"""Deterministic job matrix, aggregation, and fail-closed scientific artifact checks."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import csv
import hashlib
import json
import math
from .config import RunConfig
from .schedule import make_schedule
from .evaluation_schedule import required_evaluation_steps
from .provenance import source_fingerprint
from .trace_integrity import prefix_record, file_record
from .scientific_identity import (
    scientific_condition_id, stochastic_run_id, execution_artifact_id,
)
from .metrics import (detection_metrics, evaluate_retention, adaptation_delay_metrics,
                      recurrence_metrics, rate_tracking_metrics,
                      gaussian_population_rate_tracking, stable_false_alarm_rate)
from .drift_truth import DriftTruth
from .drift_rate_diagnostics import rate_response_diagnostics
from .evaluation_targets import canonical_targets, load_canonical_targets
from .adaptation_survival import adaptation_survival
from .comparison_protocol import comparison_protocol_sha256,rate_severity_protocol_sha256
from .exposure_validation import audit_exposure_trace, expected_training_pool_size
from .metric_integrity import audit_metric_consistency
from .temporal_audit import audit_temporal_volatility


def _rescale_detector(det, step_ratio: int):
    """Keep detector memory and dwell fixed in observed examples, not updates."""
    def decay(value: float) -> float:
        return value ** (1.0/step_ratio)
    return replace(
        det,
        warmup_steps=det.warmup_steps*step_ratio,
        cooldown_steps=det.cooldown_steps*step_ratio,
        alarm_consecutive=det.alarm_consecutive*step_ratio,
        quiet_consecutive=det.quiet_consecutive*step_ratio,
        fast_decay=decay(det.fast_decay),
        persistent_decay=decay(det.persistent_decay),
        gradient_decay=decay(det.gradient_decay),
        reference_rate=1.0-decay(1.0-det.reference_rate),
    )


def planned_configs(base: RunConfig, *, stage: str = "main",
                    seeds=(41, 42, 43, 44, 45)) -> list[RunConfig]:
    """No jobs run from planning. Main matrix: 5 rates x 3 severities x
    5 seeds x 4 implemented BGD variants = 300 physical jobs.
    FOO-VB/external Bayesian methods require separately verified adapters.
    """
    from .seed_splits import SEED_ROLES, assert_reserved_seed_separation
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Experiment seeds must be nonempty and unique")
    rates = (0, 50, 200, 800, 3200) if stage == "main" else (0, 200, 3200)
    severities = ("mild", "medium", "strong") if stage == "main" else ("strong",)
    methods = ("none", "constant", "uniform", "selective")
    if stage in {"proposal", "proposal_pilot"}:
        # The scientific seed partition is a stage invariant. Check it before
        # calibration prerequisites so role-confused seeds fail explicitly.
        if stage == "proposal":
            for seed in seeds:
                assert_reserved_seed_separation(seed, seed, role="confirmatory")
                if seed not in SEED_ROLES["confirmatory"]:
                    raise ValueError(
                        "Confirmatory proposal must use predeclared scientific seeds 41-45; "
                        "use proposal_pilot for engineering or exploratory seeds")
        if (base.bgd.optimizer != "bgd" or base.bgd.backend != "original" or
                base.model.source_architecture != "original" or
                base.model.initialization != "legacy_xavier" or
                base.model.hidden_dim != 200 or
                base.detector.mode != "proposal_cusum" or
                not base.detector.enabled or not base.detector.calibration):
            raise ValueError(
                "Proposal matrix requires original BGD, original 200x200 MLP "
                "with legacy Xavier init and frozen CUSUM")
        rates = (0, 50, 200, 800, 3200) if stage == "proposal" else (0, 200, 3200)
        severities = ("mild", "medium", "strong") if stage == "proposal" else ("strong",)
        methods = ("none", "proposal_constant", "proposal_global", "proposal_selective")
        if stage == "proposal" and not base.diffusion.constant_budget_sha256:
            raise ValueError("Confirmatory proposal stage needs frozen added-variance budget")
        if stage == "proposal" and not base.detector.calibration_sha256:
            raise ValueError("Confirmatory proposal stage needs frozen detector provenance")
        if stage == "proposal" and not base.detector.thresholds_calibrated:
            raise ValueError("Confirmatory proposal stage needs independent stationary FPR calibration")
        if stage == "proposal" and (
                base.detector.threshold_holdout_runs < 3 or
                base.detector.threshold_holdout_steps < 3000):
            raise ValueError(
                "Confirmatory proposal needs >=3 independent stationary "
                "threshold holdouts totaling >=3000 minibatches")
        if stage == "proposal" and not (
                base.detector.audit_empirically_passed and
                base.detector.audit_sha256):
            raise ValueError(
                "Confirmatory proposal requires a frozen, independently "
                "passed stationary CUSUM audit")
        if stage == "proposal" and not (
                base.detector.closed_loop_empirically_passed and
                base.detector.closed_loop_audit_sha256):
            raise ValueError(
                "Confirmatory proposal requires passed closed-loop "
                "stationary feedback audit")
        if stage == "proposal" and (
                base.diffusion.constant_budget_source_runs < 3 or
                base.diffusion.constant_budget_source_steps < 6000):
            raise ValueError(
                "Confirmatory proposal needs >=3 independent injected-Q "
                "budget validation runs totaling >=6000 minibatches")
    if stage == "baseline":
        methods = ("none",)
    if stage == "baselines":
        methods = ("sgd", "adam")
    if stage == "rate_policy":
        methods = ("none", "selective", "rate_selective")
    if stage not in {"main", "pilot", "baseline", "baselines", "stress",
                      "mc_ablation", "batch_ablation", "rate_policy",
                      "proposal", "proposal_pilot"}:
        raise ValueError("Unknown stage")
    if stage == "proposal_pilot":
        for seed in seeds:
            if seed in SEED_ROLES["confirmatory"]:
                raise ValueError("Engineering pilots cannot use frozen scientific seeds 41-45")
            assert_reserved_seed_separation(seed, seed, role="engineering")
    if (stage == "batch_ablation" and base.detector.enabled
            and base.detector.mode == "proposal_cusum"):
        raise ValueError(
            "Frozen CUSUM statistics hold for one batch size; "
            "a batch size sweep needs its own calibration per size")
    jobs = []
    scenarios = ("balanced",) if stage != "stress" else (
        "stationary", "stationary_chunks", "recurrence", "pulse", "rapid_switch", "trajectory", "paper_profile")
    if stage == "stress":
        rates, severities = (200,), ("strong",)
    if stage == "rate_policy":
        rates, severities = (0, 50, 200, 800, 3200), ("strong",)
    if stage in {"mc_ablation", "batch_ablation"}:
        rates, severities, methods = (200,), ("strong",), ("none", "selective")
    for seed in seeds:
        for severity in severities:
            for rate in rates:
                for scenario in scenarios:
                  for method in methods:
                    sweep_values = ((1, 5, 10, 20) if stage == "mc_ablation" else
                                    (16, 32, 128) if stage == "batch_ablation" else
                                    (None,))
                    for sweep in sweep_values:
                        name = (("synthetic_rotation" if base.stream.name == "synthetic"
                                 else "continuous_rotation")
                                if scenario == "trajectory" else base.stream.name)
                        batch = sweep if stage == "batch_ablation" else base.stream.batch_size
                        if stage == "batch_ablation" and base.stream.batch_size % batch:
                            raise ValueError("Batch ablation requires an integral stream-batch ratio")
                        total = (base.stream.total_steps*base.stream.batch_size//batch
                                 if stage == "batch_ablation" else base.stream.total_steps)
                        duration = (rate*base.stream.batch_size//batch
                                    if stage == "batch_ablation" else rate)
                        stream = replace(base.stream, total_steps=total, batch_size=batch,
                                         transition_steps=duration, severity=severity,
                                         training_seed=seed,
                                         transformation_seed=100000+seed,
                                         scenario=scenario, name=name)
                        if method in {"sgd", "adam"}:
                            bgd = replace(base.bgd, optimizer=method,
                                          mc_samples=1, prediction_samples=1)
                            diffusion = replace(base.diffusion, mode="none")
                        else:
                            bgd = replace(base.bgd, optimizer="bgd",
                                          mc_samples=sweep if stage == "mc_ablation"
                                          else base.bgd.mc_samples)
                            diffusion = replace(base.diffusion, mode=method)
                        if stage == "batch_ablation":
                            # Match evaluation and calibration by observed
                            # examples, not by optimizer-step count.
                            step_ratio = base.stream.batch_size // batch
                            eval_interval = base.evaluation_interval * step_ratio
                            checkpoint_interval = base.checkpoint_interval * step_ratio
                            det = _rescale_detector(base.detector, step_ratio)
                            diffusion = replace(
                                diffusion, strength=diffusion.strength/step_ratio)
                        else:
                            eval_interval = base.evaluation_interval
                            checkpoint_interval = base.checkpoint_interval
                            det = base.detector
                        cfg = replace(base, stream=stream, bgd=bgd,
                                      detector=det, diffusion=diffusion,
                                      evaluation_interval=eval_interval,
                                      checkpoint_interval=checkpoint_interval, seed=seed)
                        path_key = (f"{stage}-S{seed}-{severity}-R{duration}-{scenario}-"
                                    f"{method}-X{sweep if sweep is not None else 0}")
                        if bgd.optimizer == "bgd" and bgd.backend == "original":
                            path_key += "-Boriginal"
                        cfg = replace(cfg, output_dir=str(Path(base.output_dir)/path_key))
                        cfg.validate()
                        jobs.append(cfg)
    if len(set(x.digest() for x in jobs)) != len(jobs):
        raise AssertionError("Duplicate job configurations in plan")
    return jobs


def write_plan(configs: list[RunConfig], path: str | Path) -> None:
    """Freeze the exact job ledger; never silently replace existing science.

    An identical predeclared plan is safe to reuse after an interrupted
    execution, but a changed row, seed, output path or calibration token
    at the same path is a hard error. Serialize before creating the file.
    """
    path = Path(path)
    payload="".join(
        json.dumps({"job_id":config.digest()[:16],
                    "config":config.as_dict()},
                   sort_keys=True,allow_nan=False)+"\n"
        for config in configs)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8")==payload:
            return
        raise FileExistsError(
            f"Frozen experiment plan would be overwritten with different jobs: {path}")
    try:
        with path.open("x",encoding="utf-8") as file:
            file.write(payload)
    except FileExistsError:
        # A concurrent writer may create the same path after the initial
        # existence check; only identical bytes can be safely reused.
        if path.read_text(encoding="utf-8")==payload:
            return
        raise FileExistsError(
            f"Another writer installed conflicting frozen experiment plan: {path}")


def read_plan(path: str | Path) -> list[RunConfig]:
    result = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            cfg = RunConfig.from_dict(item["config"])
            if item["job_id"] != cfg.digest()[:16]:
                raise ValueError("Job manifest hash mismatch")
            result.append(cfg)
    if len(set(x.digest() for x in result)) != len(result):
        raise ValueError("Duplicate manifests or jobs claim the same output directory")
    return result


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]


def validate_run(path: str | Path) -> dict:
    """Scientific integrity, not just process exit code."""
    path = Path(path)
    problems = []
    try:
        manifest = json.loads((path/"manifest.json").read_text())
        cfg = RunConfig.from_dict(manifest["config"])
        expected_digest = cfg.digest()
        if manifest["config_digest"] != expected_digest:
            problems.append("Configuration SHA256 mismatch")
        code_hash = manifest.get("code_fingerprint")
        if not isinstance(code_hash, str) or len(code_hash) != 64:
            problems.append("Missing or invalid source-code fingerprint")
        if manifest["status"] != "completed":
            problems.append("Run has not completed")
        summary = json.loads((path/"summary.json").read_text())
        checkpoint_attestation=manifest.get("completed_checkpoint_record")
        if (not isinstance(checkpoint_attestation,dict) or
                set(checkpoint_attestation)!={"sha256","bytes"} or
                not isinstance(checkpoint_attestation.get("sha256"),str) or
                len(checkpoint_attestation["sha256"])!=64 or
                any(c not in "0123456789abcdef"
                    for c in checkpoint_attestation["sha256"]) or
                type(checkpoint_attestation.get("bytes")) is not int or
                checkpoint_attestation["bytes"]<1 or
                summary.get("completed_checkpoint_record")!=checkpoint_attestation):
            problems.append("Missing or conflicting final checkpoint SHA256/length evidence")
        else:
            try:
                if file_record(path/"training_checkpoint.pt")!=checkpoint_attestation:
                    problems.append("Final checkpoint SHA256/length mismatch")
            except (OSError,ValueError) as exc:
                problems.append("Final checkpoint inaccessible or invalid: "+str(exc))
        dataset_hashes = manifest.get("dataset_fingerprints")
        if (not isinstance(dataset_hashes, dict) or
                set(dataset_hashes) != {"train", "validation", "test"} or
                any(not isinstance(v, str) or len(v) != 64 or
                    any(c not in "0123456789abcdef" for c in v)
                    for v in dataset_hashes.values())):
            problems.append("Missing or invalid dataset-content fingerprints")
        else:
            if summary.get("dataset_fingerprints") != dataset_hashes:
                problems.append("Summary dataset provenance mismatch")
            expected_condition = scientific_condition_id(cfg)
            expected_run = stochastic_run_id(cfg)
            if manifest.get("scientific_condition_id") != expected_condition or (
                    summary.get("scientific_condition_id") != expected_condition):
                problems.append("Scientific condition identity mismatch")
            if manifest.get("stochastic_run_id") != expected_run or (
                    summary.get("stochastic_run_id") != expected_run):
                problems.append("Stochastic run identity mismatch")
            if isinstance(code_hash, str) and len(code_hash) == 64:
                expected_artifact = execution_artifact_id(
                    cfg, code_fingerprint=code_hash,
                    evaluation_split=manifest["evaluation_split"],
                    dataset_fingerprints=dataset_hashes,
                    resolved_device=summary.get("device", ""))
                if (manifest.get("execution_artifact_id") != expected_artifact or
                        summary.get("execution_artifact_id") != expected_artifact):
                    problems.append("Execution artifact identity mismatch")
        rows = _read_lines(path/"prequential.jsonl")
        evaluations = _read_lines(path/"evaluations.jsonl")
        environment = _read_lines(path/"environment_truth.jsonl")
        recorded_hashes = manifest.get("completed_trace_hashes")
        if (not isinstance(recorded_hashes,dict) or
                set(recorded_hashes) != {
                    "prequential.jsonl","environment_truth.jsonl","evaluations.jsonl"} or
                summary.get("completed_trace_hashes") != recorded_hashes):
            problems.append("Missing or conflicting committed trace SHA256 evidence")
        else:
            for filename, attestation in recorded_hashes.items():
                actual = prefix_record((path/filename).read_bytes())
                if actual != attestation:
                    problems.append(f"Completed trace SHA256/length mismatch: {filename}")
        if len(environment) != cfg.stream.total_steps:
            problems.append("Missing environment-only source exposure trace")
        elif (sum(sum(r["source_domain_counts"]) +
                  int(r.get("continuous_transform_count",0)) for r in environment)
              != cfg.stream.total_steps*cfg.stream.batch_size):
            problems.append("Environment source count mismatch")
        if any((sum(r["source_domain_counts"]) +
                int(r.get("continuous_transform_count", 0))) != cfg.stream.batch_size
               for r in environment):
            problems.append("Per-step environment exposure mismatch")
        if any("true_drift_rate_proxy" not in r or
               "truth_measure" not in r for r in environment):
            problems.append("Missing nominal evaluator-only drift-rate annotation")
        exposure_summary=summary.get("exposure_accounting")
        # Never trust the run summary to specify the capacity against
        # which that same summary is being validated.
        dataset_size=expected_training_pool_size(cfg.stream)
        if len(environment)==cfg.stream.total_steps:
            try:
                exposure_audit=audit_exposure_trace(
                    environment,exposure_summary,
                    batch_size=cfg.stream.batch_size,
                    dataset_size=dataset_size,
                    num_domains=cfg.stream.num_domains)
                problems.extend(exposure_audit["problems"])
            except (ValueError,TypeError,KeyError) as exc:
                problems.append("Invalid evaluator-only sample reuse evidence: "+str(exc))
        if cfg.stream.track_b_label_rate:
            from .track_b_mechanisms import corruption_count
            if any(row.get("track_b_corrupted_labels") !=
                   corruption_count(cfg.stream, i, cfg.stream.batch_size)
                   for i, row in enumerate(environment)):
                problems.append("Track B realized label-corruption counts differ from seeded schedule")
        if len(rows) != cfg.stream.total_steps:
            problems.append("Prequential trace length mismatch")
        else:
            try:
                temporal_result=audit_temporal_volatility(
                    rows,cfg.diffusion,summary)
                problems.extend(temporal_result["problems"])
            except (ValueError,TypeError,KeyError) as exc:
                problems.append(
                    "Invalid causal temporal diffusion replay: "+str(exc))
        if [row["step"] for row in rows] != list(range(1, len(rows)+1)):
            problems.append("Non-contiguous prequential stream steps")
        if not evaluations or evaluations[0]["step"] != 0 or (
                evaluations[-1]["step"] != cfg.stream.total_steps):
            problems.append("Missing initial or final evaluation")
        if len({r["step"] for r in evaluations}) != len(evaluations):
            problems.append("Duplicate evaluation step")
        if [int(r["step"]) for r in evaluations] != sorted(r["step"] for r in evaluations):
            problems.append("Evaluator snapshots are not chronological")
        if summary.get("status") != "completed" or summary.get("completed_steps") != cfg.stream.total_steps:
            problems.append("Run summary claims incomplete or conflicting execution")
        if any(not 0 <= r["prequential_accuracy"] <= 1 or
               not math.isfinite(r["prequential_nll"]) for r in rows):
            problems.append("Invalid accuracy/NLL")
        if any(r["batch_size"] != cfg.stream.batch_size for r in rows):
            problems.append("Stream batch-size mismatch")
        if any(len(row["accuracies"]) != cfg.stream.num_domains for row in evaluations):
            problems.append("Missing per-domain evaluator results")
        for snapshot in evaluations:
            for label, lower, upper in (
                    ("accuracies", 0.0, 1.0), ("nlls", 0.0, math.inf),
                    ("eces", 0.0, 1.0), ("briers", 0.0, 2.0)):
                vec = snapshot.get(label)
                if (not isinstance(vec,list) or len(vec)!=cfg.stream.num_domains
                        or any(not isinstance(v,(int,float)) or not math.isfinite(v)
                               or v < lower-1e-7 or v > upper+1e-7 for v in vec)):
                    problems.append(f"Invalid per-domain {label} at evaluator step {snapshot['step']}")
                    break
        if any(("prequential_brier" not in row or
                not math.isfinite(float(row["prequential_brier"])) or
                (row["prequential_brier"] < -1e-7 or
                 row["prequential_brier"] > 2.0+1e-7)) for row in rows):
            problems.append("Invalid prequential Brier score")
        if summary.get("code_fingerprint") != code_hash:
            problems.append("Run summary and manifest source fingerprints disagree")
        evaluator_targets = load_canonical_targets(
            manifest.get("adaptation_target_values"),cfg.stream.num_domains)
        payload, targets_hash = canonical_targets(
            evaluator_targets,cfg.stream.num_domains)
        if (manifest.get("adaptation_targets_sha256") != targets_hash or
                summary.get("adaptation_targets_sha256") != targets_hash):
            problems.append("Adaptation target provenance/checksum disagreement")
        if evaluations:
            expected_adaptation=adaptation_delay_metrics(
                evaluations,make_schedule(cfg.stream).transitions(),evaluator_targets)
            if summary.get("adaptation")!=expected_adaptation:
                problems.append("Adaptation summary does not match frozen evaluator targets")
            if summary.get("adaptation_survival")!=adaptation_survival(expected_adaptation):
                problems.append("Censor-aware adaptation survival summary mismatch")
        if summary.get("optimizer") != cfg.bgd.optimizer:
            problems.append("Optimizer identity does not match run configuration")
        if cfg.bgd.optimizer == "foo_vb":
            if (summary.get("bgd_backend") != "matrix_foo_vb" or
                    summary.get("posterior",{}).get("kind") != "foo_vb_matrix"):
                problems.append("FOO-VB matrix-normal optimizer identity mismatch")
        if cfg.bgd.backend == "original" and cfg.bgd.optimizer == "bgd":
            for key, required in (
                ("bgd_backend", "original"),
                ("model_source", cfg.model.source_architecture),
                ("model_initialization", cfg.model.initialization),
                ("detector_mode", cfg.detector.mode),
            ):
                if summary.get(key) != required:
                    problems.append(f"Missing or conflicting source-original run identity: {key}")
        if rows:
            for label,summary_key in (
                    ("prequential_nll", "mean_prequential_nll"),
                    ("prequential_accuracy", "mean_prequential_accuracy"),
                    ("prequential_brier", "mean_prequential_brier")):
                mean=sum(float(r[label]) for r in rows)/len(rows)
                saved=summary.get(summary_key)
                if (not isinstance(saved,(int,float)) or not math.isfinite(saved)
                        or not math.isclose(saved,mean,rel_tol=1e-7,abs_tol=1e-8)):
                    problems.append(f"Run summary disagrees with trace: {summary_key}")
        if evaluations and len(evaluations[-1].get("briers",[]))==cfg.stream.num_domains:
            acquired=summary.get("retention",{}).get("acquired_domains",[])
            if not isinstance(acquired,list) or any(
                    isinstance(d,bool) or not isinstance(d,int) or
                    not 0<=d<cfg.stream.num_domains for d in acquired):
                problems.append("Invalid acquired-domain Brier aggregation")
            else:
                for vec,label in (("briers","final_mean_brier"),("eces","final_mean_ece")):
                    expected=(sum(evaluations[-1][vec][d] for d in acquired)/len(acquired)
                              if acquired else None)
                    saved=summary.get(label)
                    if expected is None and saved is None:
                        continue
                    if (not isinstance(saved,(int,float)) or not math.isfinite(saved)
                            or not math.isclose(saved,expected,rel_tol=1e-7,abs_tol=1e-8)):
                        problems.append(f"Final held-out calibration mismatch: {label}")
        if summary["stream_examples"] != cfg.stream.batch_size * cfg.stream.total_steps:
            problems.append("Stream exposure accounting mismatch")
        if summary["training_backwards"] != cfg.stream.total_steps * cfg.bgd.mc_samples:
            problems.append("BGD backward accounting mismatch")
        if summary["training_forwards"] != cfg.stream.total_steps*cfg.bgd.mc_samples:
            problems.append("Training forward accounting mismatch")
        if summary["prediction_forwards"] != (
                cfg.stream.total_steps*cfg.bgd.prediction_samples):
            problems.append("Prequential prediction accounting mismatch")
        if summary["known_task_oracle"] != (cfg.diffusion.mode == "oracle"):
            problems.append("Task-oracle status mismatch")
        if any(key in row for row in rows for key in (
                "task_id", "source_domain", "mixture_weight", "true_rate")):
            problems.append("Learner trace contains source-truth training metadata")
        schedule = make_schedule(cfg.stream)
        if len(schedule) != cfg.stream.total_steps:
            problems.append("Schedule length mismatch")
        reference_steps,required_checkpoints=required_evaluation_steps(
            schedule,num_domains=cfg.stream.num_domains,
            interval=cfg.evaluation_interval)
        if {r["step"] for r in evaluations}!=required_checkpoints:
            problems.append("Missing or unexpected scheduled evaluator checkpoints")
        if (len(rows)==cfg.stream.total_steps and
                len(environment)==cfg.stream.total_steps and
                evaluations and
                all(len(r.get("accuracies",[]))==cfg.stream.num_domains
                    for r in evaluations)):
            try:
                metric_verdict=audit_metric_consistency(
                    summary=summary,prequential=rows,
                    environment=environment,evaluations=evaluations,
                    transitions=schedule.transitions(),
                    hold_reference_steps=reference_steps,
                    num_domains=cfg.stream.num_domains,
                    scenario=cfg.stream.scenario,dataset=cfg.stream.name)
                problems.extend(metric_verdict["problems"])
            except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                problems.append(
                    "Independent metric recomputation failed: "+str(exc))
        if (evaluations and
            all(len(r.get("accuracies", []))==cfg.stream.num_domains for r in evaluations)):
            recomputed=evaluate_retention(evaluations,reference_steps,cfg.stream.num_domains)
            saved=summary.get("retention",{})
            for key in ("final_mean_accuracy", "mean_final_forgetting",
                        "mean_retention_auc", "mean_bwt"):
                reference=recomputed.get(key)
                candidate=saved.get(key) if isinstance(saved,dict) else None
                if reference is None and candidate is None:
                    continue
                if (not isinstance(candidate,(int,float)) or
                        not isinstance(reference,(int,float)) or
                        not math.isfinite(candidate) or
                        not math.isclose(candidate,reference,rel_tol=1e-7,abs_tol=1e-8)):
                    problems.append(f"Run retention summary disagrees with evaluations: {key}")
            for key in ("acquired_domains","unseen_domains","historical_domain_ids"):
                if (isinstance(saved,dict) and key in saved and
                    saved[key]!=recomputed[key]):
                    problems.append(f"Run retention exposure chronology mismatch: {key}")
        # Independent evaluator-only reconstruction of the scheduled latent
        # source-mixture TV / normalized rotation rate. This never enters the
        # learner and is always performed after all training predictions.
        if len(environment) == len(schedule):
            nominal = DriftTruth(cfg.stream, schedule)
            for index, row in enumerate(environment):
                expected = nominal.at(index)
                rate = row.get("true_drift_rate_proxy")
                if (not isinstance(rate,(int,float)) or not math.isfinite(rate)
                        or not math.isclose(rate,expected.rate,rel_tol=1e-8,abs_tol=1e-10)
                        or row.get("truth_measure")!=expected.measure):
                    problems.append(f"Nominal environment drift rate mismatch at step {index+1}")
                    break
                actual_probs = row.get("nominal_domain_probabilities")
                expected_probs = expected.domain_probabilities
                if expected_probs is None:
                    if actual_probs is not None:
                        problems.append(f"Unexpected source probabilities at step {index+1}")
                        break
                elif (not isinstance(actual_probs,list) or
                      len(actual_probs)!=len(expected_probs) or
                      any(not isinstance(a,(int,float)) or
                          not math.isfinite(a) or
                          not math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-9)
                          for a,b in zip(actual_probs,expected_probs))):
                    problems.append(f"Nominal source-mixture mismatch at step {index+1}")
                    break
                truth_joint=row.get("gaussian_population_joint_tv_rate")
                expected_joint=expected.population_joint_tv
                if expected_joint is None:
                    if truth_joint is not None:
                        problems.append(f"Unexpected Gaussian population rate at step {index+1}")
                        break
                elif (not isinstance(truth_joint,(int,float)) or
                      not math.isfinite(truth_joint) or
                      not math.isclose(truth_joint,expected_joint,
                                       rel_tol=1e-7,abs_tol=1e-9)):
                    problems.append(f"Gaussian population TV mismatch at step {index+1}")
                    break
                if (row.get("gaussian_population_truth_measure") !=
                        expected.population_truth_measure):
                    problems.append(f"Gaussian population rate measure mismatch at step {index+1}")
                    break
                angle = row.get("continuous_rotation_degrees")
                if expected.rotation_degrees is None:
                    if angle is not None:
                        problems.append(f"Unexpected rotation truth at step {index+1}")
                        break
                elif (not isinstance(angle,(int,float)) or not math.isfinite(angle)
                      or not math.isclose(angle,expected.rotation_degrees,
                                          rel_tol=1e-7,abs_tol=1e-9)):
                    problems.append(f"Rotation-rate provenance mismatch at step {index+1}")
                    break
        if cfg.stream.scenario == "balanced" and len(set(schedule.exposure_counts())) != 1:
            problems.append("Balanced-schedule exposure mismatch")
        if len(rows)==cfg.stream.total_steps and len(evaluations)>0 and (
                len(environment)==cfg.stream.total_steps):
            alarms=[int(r["step"]) for r in rows if r.get("alarm")]
            true_events=schedule.transitions()
            derived={
                "detection":detection_metrics(alarms,true_events,cfg.stream.total_steps),
                "stable_false_alarms":stable_false_alarm_rate(
                    alarms,true_events,cfg.stream.total_steps),
                "recurrence":recurrence_metrics(evaluations,true_events),
                "rate_tracking":rate_tracking_metrics(
                    rows,environment,scenario=cfg.stream.scenario),
                "latent_rate_diagnostics": rate_response_diagnostics(
                    rows,environment),
                "gaussian_population_rate_tracking": (
                    gaussian_population_rate_tracking(
                        rows,environment,scenario=cfg.stream.scenario)
                    if cfg.stream.name=="gaussian"
                    else {"status":"not_applicable","reason":"non_gaussian_data"}),
                "gaussian_population_rate_diagnostics": (
                    rate_response_diagnostics(
                        rows,environment,
                        truth_key="gaussian_population_joint_tv_rate",
                        measure_key="gaussian_population_truth_measure")
                    if cfg.stream.name=="gaussian"
                    else {"status":"not_applicable","reason":"non_gaussian_data"}),
            }
            for metric,computed in derived.items():
                if summary.get(metric)!=computed:
                    problems.append(f"Reported {metric} differs from evaluator reconstruction")
        if cfg.stream.scenario != "paper_profile" and len(environment) == len(schedule):
            # Verify the EXACT scheduled per-source composition, not only
            # the overall number of examples. This catches mislabeled streams
            # with otherwise plausible total sample accounting.
            for step_index, (record, plan) in enumerate(zip(environment, schedule.steps), 1):
                expected_counts = [0] * cfg.stream.num_domains
                expected_counts[plan.from_domain] += plan.from_count
                expected_counts[plan.to_domain] += plan.to_count
                if cfg.stream.scenario == "trajectory" and plan.phase == "transition":
                    expected_counts = [0] * cfg.stream.num_domains
                    expected_continuous = cfg.stream.batch_size
                else:
                    expected_continuous = 0
                if (record["source_domain_counts"] != expected_counts or
                        int(record.get("continuous_transform_count", 0)) != expected_continuous or
                        record["step"] != step_index):
                    problems.append(f"Source composition differs from schedule at step {step_index}")
                    break
        return {"valid": not problems, "problems": problems,
                "config_digest": expected_digest,
                "source_code_matches_current": code_hash == source_fingerprint(),
                "source_fingerprint": code_hash,
                "steps": len(rows), "evaluations": len(evaluations)}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"valid": False, "problems": problems+[str(exc)]}


def aggregate(plan: str | Path, output: str | Path) -> dict:
    jobs = read_plan(plan)
    rows, failures, adaptation_events = [], [], []
    for cfg in jobs:
        audit = validate_run(cfg.output_dir)
        if audit["valid"]:
            recorded = json.loads(
                (Path(cfg.output_dir)/"manifest.json").read_text())
            if recorded.get("config_digest") != cfg.digest():
                audit = {**audit, "valid": False, "problems": [
                    *audit["problems"],
                    "Valid run belongs to a different planned configuration"]}
        if not audit["valid"]:
            failures.append({"job": cfg.output_dir, "problems": audit["problems"]})
            continue
        summary = json.loads((Path(cfg.output_dir)/"summary.json").read_text())
        retain = summary["retention"]
        run_manifest = json.loads((Path(cfg.output_dir)/"manifest.json").read_text())
        method=(cfg.bgd.optimizer if cfg.bgd.optimizer!="bgd"
                else cfg.diffusion.mode)
        source_sha=hashlib.sha256(json.dumps(
            run_manifest["dataset_fingerprints"],sort_keys=True,
            separators=(",",":"),allow_nan=False
        ).encode("utf-8")).hexdigest()
        for event in summary.get("adaptation",{}).get("events",[]):
            adaptation_events.append({
                "job_id":cfg.digest()[:16],
                "method":method,"seed":cfg.seed,
                "R":cfg.stream.transition_steps,
                "scenario":cfg.stream.scenario,
                "severity":cfg.stream.severity,
                "dataset":cfg.stream.name,
                "evaluation_split":run_manifest["evaluation_split"],
                "comparison_protocol_sha256":comparison_protocol_sha256(cfg),
                "adaptation_targets_sha256":run_manifest.get("adaptation_targets_sha256"),
                "code_fingerprint":run_manifest["code_fingerprint"],
                "dataset_fingerprint_sha256":source_sha,
                "event_index":event.get("transition"),
                "source_domain":event.get("source_domain"),
                "destination_domain":event.get("destination_domain"),
                "status":event.get("status"),
                "onset":event.get("onset"),
                "window_end":event.get("window_end"),
                "target_accuracy":event.get("target_accuracy"),
                "accuracy_before_onset":event.get("accuracy_before_onset"),
                "first_crossing_delay":event.get("adaptation_delay"),
                "confirmation_delay":event.get("confirmation_delay"),
                "measured_followup_updates":event.get("measured_followup_updates"),
                "last_measured_step":event.get("last_measured_step"),
                "observation_count":event.get("observation_count"),
            })
        rows.append({
            "job_id": cfg.digest()[:16],
            "method": (cfg.bgd.optimizer if cfg.bgd.optimizer != "bgd"
                       else cfg.diffusion.mode),
            "evaluation_split": run_manifest["evaluation_split"],
            "adaptation_targets_sha256": run_manifest.get("adaptation_targets_sha256"),
            "comparison_protocol_sha256": comparison_protocol_sha256(cfg),
            "rate_severity_protocol_sha256":
                rate_severity_protocol_sha256(cfg),
            "bgd_backend": (cfg.bgd.backend if cfg.bgd.optimizer == "bgd" else
                            "matrix_foo_vb" if cfg.bgd.optimizer == "foo_vb" else "point"),
            "model_source": cfg.model.source_architecture,
            "model_initialization": cfg.model.initialization,
            "detector_mode": cfg.detector.mode,
            "constant_budget_sha256": cfg.diffusion.constant_budget_sha256,
            "matched_q_calibration_sha256":
                cfg.diffusion.matched_q_calibration_sha256,
            "matched_q_audit_sha256":
                cfg.diffusion.matched_q_audit_sha256,
            "diffusion_strength":cfg.diffusion.strength,
            "gate_floor":cfg.diffusion.min_gate,
            "gate_exponent":cfg.diffusion.exponent,
            "gate_threshold":cfg.diffusion.gate_threshold,
            "detector_calibration_sha256": cfg.detector.calibration_sha256,
            "detector_audit_sha256": cfg.detector.audit_sha256,
            "closed_loop_audit_sha256": cfg.detector.closed_loop_audit_sha256,
            "code_fingerprint": run_manifest["code_fingerprint"],
            "dataset_fingerprint_sha256": hashlib.sha256(json.dumps(
                run_manifest["dataset_fingerprints"],
                sort_keys=True,separators=(",",":"),allow_nan=False
            ).encode("utf-8")).hexdigest(),
            "dataset": cfg.stream.name,
            "scenario": cfg.stream.scenario,
            "ramp": cfg.stream.ramp,
            "severity": cfg.stream.severity,
            "R": cfg.stream.transition_steps,
            "batch_size": cfg.stream.batch_size,
            "total_steps": cfg.stream.total_steps,
            "validation_size": cfg.stream.validation_size,
            "max_eval_examples": cfg.stream.max_eval_examples,
            "mc_samples": cfg.bgd.mc_samples,
            "prediction_samples": cfg.bgd.prediction_samples,
            "foo_alpha": cfg.bgd.foo_alpha if cfg.bgd.optimizer == "foo_vb" else None,
            "foo_eta": cfg.bgd.foo_eta if cfg.bgd.optimizer == "foo_vb" else None,
            "model_hidden": cfg.model.hidden_dim,
            "num_domains": cfg.stream.num_domains,
            "seed": cfg.seed,
            "training_seed": cfg.stream.training_seed,
            "transformation_seed": cfg.stream.transformation_seed,
            "prequential_nll": summary["mean_prequential_nll"],
            "prequential_accuracy": summary["mean_prequential_accuracy"],
            "prequential_brier": summary["mean_prequential_brier"],
            "latent_rate_correlation":summary.get("rate_tracking",{}).get("rate_correlation"),
            "latent_rate_spearman":summary.get("rate_tracking",{}).get("rate_spearman"),
            "latent_true_rate_mean":summary.get("rate_tracking",{}).get("true_rate_proxy_mean"),
            "gaussian_population_rate_mean": (
                summary.get("gaussian_population_rate_tracking",{}).get("true_rate_proxy_mean")),
            "gaussian_population_rate_correlation": (
                summary.get("gaussian_population_rate_tracking",{}).get("rate_correlation")),
            "gaussian_population_rate_spearman": (
                summary.get("gaussian_population_rate_tracking",{}).get("rate_spearman")),
            "latent_rate_average_precision":(
                summary["latent_rate_diagnostics"].get("average_precision")),
            "latent_rate_change_prevalence":(
                summary["latent_rate_diagnostics"].get("positive_truth_fraction")),
            "latent_rate_positive_only_correlation":(
                summary["latent_rate_diagnostics"].get("positive_only_correlation")),
            "latent_rate_exploratory_peak_lag":(
                summary["latent_rate_diagnostics"].get("highest_exploratory_correlation_lag")),
            "gaussian_population_rate_average_precision":(
                summary["gaussian_population_rate_diagnostics"].get("average_precision")),
            "gaussian_population_rate_change_prevalence":(
                summary["gaussian_population_rate_diagnostics"].get("positive_truth_fraction")),
            "adaptation_status":summary.get("adaptation",{}).get("status","unavailable"),
            "adaptation_total_event_count":len(summary.get("adaptation",{}).get("events",[])),
            "adaptation_attained_count":summary.get("adaptation",{}).get("attained_count"),
            "adaptation_censored_count":summary.get("adaptation",{}).get("right_censored_count"),
            "adaptation_unobserved_count":summary.get("adaptation",{}).get("not_observed_count"),
            "adaptation_preexisting_count":summary.get("adaptation",{}).get("already_at_target_count"),
            "pulse_max_damage":summary.get("transient_recovery",{}).get(
                "maximum_transient_damage"),
            "pulse_pre_return_damage":summary.get("transient_recovery",{}).get(
                "pre_return_damage"),
            "pulse_damage_auc":summary.get("transient_recovery",{}).get(
                "mean_time_weighted_transient_damage"),
            "pulse_recovery_delay":summary.get("transient_recovery",{}).get(
                "recovery_delay_after_return_end"),
            "pulse_recovery_status":summary.get("transient_recovery",{}).get(
                "recovery_status"),
            "pulse_already_recovered_before_return":summary.get(
                "transient_recovery",{}).get("already_at_reference_before_return"),
            "multi_pulse_episode_count":summary.get(
                "multi_excursion_recovery",{}).get("excursion_count"),
            "multi_pulse_attained_count":summary.get(
                "multi_excursion_recovery",{}).get("attained_recovery_count"),
            "multi_pulse_censored_count":summary.get(
                "multi_excursion_recovery",{}).get("right_censored_count"),
            "multi_pulse_mean_damage":summary.get(
                "multi_excursion_recovery",{}).get("mean_max_transient_damage"),
            "multi_pulse_mean_observed_delay":summary.get(
                "multi_excursion_recovery",{}).get("mean_observed_recovery_delay"),
            "final_mean_brier": summary["final_mean_brier"],
            "final_mean_ece": summary["final_mean_ece"],
            "final_mean_accuracy": retain["final_mean_accuracy"],
            "final_posterior_variance_mean":summary.get("posterior",{}).get(
                "mean_posterior_variance"),
            "final_plasticity_ratio_mean":summary.get("posterior",{}).get(
                "plasticity_ratio_mean"),
            "final_plasticity_fraction_below_10pct":summary.get(
                "posterior",{}).get("plasticity_fraction_below_10pct"),
            "final_effective_mean_update_coeff":summary.get(
                "posterior",{}).get("effective_mean_update_coeff_mean"),
            "final_posterior_entropy_nats":summary.get(
                "posterior",{}).get("posterior_entropy_nats_per_parameter"),
            "final_gradient_rms":summary.get("posterior",{}).get(
                "last_gradient_rms"),
            "final_forgetting": retain["mean_final_forgetting"],
            "retention_auc": retain["mean_retention_auc"],
            "false_alarms_per_1000": summary["detection"][
                "false_alarms_per_1000_batches"],
            "detection_delay": summary["detection"]["mean_detection_delay"],
            "detection_recall": summary["detection"]["recall"],
            "detection_f1": summary["detection"]["f1"],
            "detection_matched": summary["detection"]["matched"],
            "detection_transition_count": summary["detection"]["transition_count"],
            "wall_seconds": summary["wall_seconds"],
        })
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    keys = ("job_id", "method", "evaluation_split",
            "adaptation_targets_sha256", "comparison_protocol_sha256",
            "rate_severity_protocol_sha256",
            "code_fingerprint", "dataset_fingerprint_sha256",
            "bgd_backend", "model_source", "model_initialization", "detector_mode",
            "constant_budget_sha256",
            "matched_q_calibration_sha256","matched_q_audit_sha256",
            "diffusion_strength","gate_floor","gate_exponent","gate_threshold",
            "detector_calibration_sha256",
            "detector_audit_sha256", "closed_loop_audit_sha256",
            "dataset", "scenario", "ramp", "severity", "R", "batch_size",
            "total_steps", "validation_size", "max_eval_examples",
            "mc_samples", "prediction_samples", "foo_alpha", "foo_eta",
            "model_hidden", "num_domains",
            "seed", "training_seed", "transformation_seed", "prequential_nll", "prequential_accuracy",
            "prequential_brier", "latent_rate_correlation",
            "latent_rate_spearman", "latent_true_rate_mean",
            "gaussian_population_rate_mean",
            "gaussian_population_rate_correlation",
            "gaussian_population_rate_spearman",
            "latent_rate_average_precision", "latent_rate_change_prevalence",
            "latent_rate_positive_only_correlation",
            "latent_rate_exploratory_peak_lag",
            "gaussian_population_rate_average_precision",
            "gaussian_population_rate_change_prevalence",
            "adaptation_status", "adaptation_total_event_count",
            "adaptation_attained_count",
            "adaptation_censored_count", "adaptation_unobserved_count",
            "adaptation_preexisting_count",
            "pulse_max_damage","pulse_pre_return_damage",
            "pulse_damage_auc","pulse_recovery_delay","pulse_recovery_status",
            "pulse_already_recovered_before_return",
            "multi_pulse_episode_count","multi_pulse_attained_count",
            "multi_pulse_censored_count","multi_pulse_mean_damage",
            "multi_pulse_mean_observed_delay",
            "final_mean_brier", "final_mean_ece",
            "final_mean_accuracy", "final_forgetting", "retention_auc",
            "final_posterior_variance_mean","final_plasticity_ratio_mean",
            "final_plasticity_fraction_below_10pct",
            "final_effective_mean_update_coeff",
            "final_posterior_entropy_nats","final_gradient_rms",
            "false_alarms_per_1000", "detection_delay",
            "detection_recall", "detection_f1", "detection_matched",
            "detection_transition_count", "wall_seconds")
    with (out/"all_validated_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    event_keys=(
        "job_id","method","seed","R","scenario","severity","dataset",
        "evaluation_split","comparison_protocol_sha256",
        "adaptation_targets_sha256","code_fingerprint",
        "dataset_fingerprint_sha256","event_index","source_domain",
        "destination_domain","status","onset","window_end",
        "target_accuracy","accuracy_before_onset","first_crossing_delay",
        "confirmation_delay","measured_followup_updates",
        "last_measured_step","observation_count"
    )
    with (out/"adaptation_events.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=event_keys)
        writer.writeheader()
        writer.writerows(adaptation_events)
    plan_path=Path(plan)
    aggregated_csv=out/"all_validated_runs.csv"
    (out/"audit.json").write_text(json.dumps({
        "valid_jobs":len(rows),
        "plan_jobs":len(jobs),
        "planned_manifest_sha256":hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "aggregation_csv_sha256":hashlib.sha256(aggregated_csv.read_bytes()).hexdigest(),
        "adaptation_event_rows":len(adaptation_events),
        "invalid_or_incomplete_jobs":failures,
    },indent=2)+"\n")
    return {"validated": len(rows), "invalid": len(failures),
            "adaptation_events":len(adaptation_events),
            "output": str(out)}
