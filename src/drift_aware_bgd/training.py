"""End-to-end causally ordered BGD/VG-BGD runner, evaluation and exact state saving."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import math
import os
import random
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from .config import RunConfig
from .data import TaskFreeStream, build_eval_sets, load_mnist, load_cifar10, make_synthetic
from .paper_profile import OriginalPaperStream
from .detector import VolatilityDetector
from .proposal_detector import ThreeSignalCUSUM
from .temporal_gate import TemporalVolatilityGate
from .null_detector import NullDetector
from .metrics import (detection_metrics, evaluate_retention, prequential_metrics,
                      adaptation_delay_metrics, recurrence_metrics,
                      rate_tracking_metrics, gaussian_population_rate_tracking,
                      stable_false_alarm_rate)
from .models import MNISTMLP, CIFARSmallCNN, count_parameters
from .optim import DiagonalBGD
from .foo_vb_matrix import MatrixFOOVB
from .upstream_adapter import OriginalBGDAdapter, construct_reference_mlp
from .point import PointOptimizer
from .drift_truth import DriftTruth
from .drift_rate_diagnostics import rate_response_diagnostics
from .evaluation_targets import canonical_targets
from .adaptation_survival import adaptation_survival
from .transient_recovery import transient_recovery_metrics, multi_excursion_recovery_metrics
from .evaluation_schedule import (first_stable_reference_steps,
                                  required_evaluation_steps)
from .provenance import source_fingerprint
from .data_integrity import dataset_fingerprints
from .exposure_accounting import ExposureCounter
from .gaussian_benchmark import load_gaussian
from .trace_integrity import (
    committed_prefix, prefix_record, assert_committed_record,
    restore_committed_prefix, file_record,
)
from .scientific_identity import (
    scientific_condition_id, stochastic_run_id, execution_artifact_id,
)


def resolve_device(request: str) -> torch.device:
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested, but no CUDA device is available")
    return torch.device(request)


def seed_everything(seed: int, strict: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if strict:
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _tensor_tree_to_device(value, device):
    """Move model-side checkpoint tensors without relocating CPU RNG state."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _tensor_tree_to_device(item, device)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_tensor_tree_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_tensor_tree_to_device(item, device) for item in value)
    return value


@torch.no_grad()
def posterior_predict(model: torch.nn.Module, optimizer,
                      x: torch.Tensor, rng: torch.Generator, samples: int) -> torch.Tensor:
    if samples < 1:
        raise ValueError("Prediction MC count must be >=1")
    probabilities = None
    try:
        for _ in range(samples):
            optimizer.sample_into_model(rng)
            p = F.softmax(model(x), dim=1)
            probabilities = p if probabilities is None else probabilities+p
    finally:
        optimizer.set_to_mean()
    return probabilities / samples


def bgd_train_step(model: torch.nn.Module, optimizer,
                   x: torch.Tensor, labels: torch.Tensor,
                   rng: torch.Generator) -> None:
    """One Gaussian-posterior update with K summed-loss MC backpropagations.

    Diagonal BGD and FOO-VB share sampling/accumulation contracts but retain
    their independent posterior and optimizer equations. Never substitute
    FOO-VB factors for diagonal BGD variances.
    """
    n_samples=(optimizer.mc_samples if isinstance(optimizer, MatrixFOOVB)
               else optimizer.cfg.mc_samples)
    from .track_b_mechanisms import training_draw
    previous_eps = None
    for sample_index in range(n_samples):
        eps = training_draw(optimizer, rng, sample_index, previous_eps)
        previous_eps = eps
        model.zero_grad(set_to_none=True)
        outputs = model(x)
        loss = F.cross_entropy(outputs, labels, reduction="mean")
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite BGD training loss")
        loss.backward()
        # Cross-entropy supplies a mean gradient. Multiply by batch size
        # for the original BGD summed-loss convention; the explicit "mean"
        # ablation is a different update and must not be mixed with source BGD.
        use_sum = getattr(getattr(optimizer, "cfg", None),
                          "gradient_reduction", "sum") == "sum"
        optimizer.accumulate(eps, len(labels), gradients_are_means=use_sum)
    optimizer.step()


@torch.no_grad()
def evaluate_all(model, optimizer, eval_sets, generator, mc_samples: int,
                 device: torch.device, batch_size: int = 256) -> dict:
    """Evaluator sees hidden domains; only aggregate scores are saved."""
    result_acc, result_nll, result_ece, result_brier = [], [], [], []
    was_training = model.training
    model.eval()
    try:
        for images, labels in eval_sets:
            count, correct, nll, brier = 0, 0, 0.0, 0.0
            all_probs, all_labels = [], []
            for offset in range(0, len(labels), batch_size):
                x = images[offset:offset+batch_size].to(device=device, dtype=next(model.parameters()).dtype)
                y = labels[offset:offset+batch_size].to(device)
                p = posterior_predict(model, optimizer, x, generator, mc_samples)
                count += len(y)
                correct += int((p.argmax(dim=1)==y).sum().item())
                nll += float(-p.gather(1, y[:, None]).clamp_min(1e-12).log().sum())
                y_onehot = torch.nn.functional.one_hot(
                    y,num_classes=p.size(1)).to(dtype=p.dtype,device=p.device)
                brier += float((p-y_onehot).square().sum(dim=1).sum().item())
                all_probs.append(p.cpu())
                all_labels.append(y.cpu())
            from .metrics import expected_calibration_error
            result_acc.append(correct/count)
            result_nll.append(nll/count)
            result_brier.append(brier/count)
            result_ece.append(expected_calibration_error(
                torch.cat(all_probs), torch.cat(all_labels)))
    finally:
        optimizer.set_to_mean()
        model.train(was_training)
    return {"accuracies": result_acc, "nlls": result_nll,
            "eces": result_ece, "briers": result_brier}


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _truncate_trace(path: Path, max_completed_step: int, *, key: str = "step"):
    rows = [row for row in _read_jsonl(path) if row[key] <= max_completed_step]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False)+"\n")
    os.replace(tmp, path)
    return rows


def _hold_reference_steps(stream: TaskFreeStream):
    """First-visit retention reference, retained for legacy callers."""
    return first_stable_reference_steps(stream.schedule,stream.cfg.num_domains)


def train_run(config: RunConfig, *, data_root: str = "data",
              download: bool = True, eval_split: str = "validation",
              resume: bool = False, stop_after: int | None = None,
              adaptation_targets: dict[int, float] | None = None) -> dict:
    """Execute one complete scientific job or an explicitly partial smoke job.

    Non-oracle methods never use the environment truth within detector/optimizer.
    Evaluation scores do not influence online model decisions.
    """
    config.validate()
    if config.diffusion.matched_q_audit_sha256 is not None:
        from .gate_q_calibration import verify_gate_q_evidence
        verify_gate_q_evidence(config)
    target_payload, target_hash = canonical_targets(
        adaptation_targets, config.stream.num_domains)
    if target_payload is not None:
        adaptation_targets = {int(k):v for k,v in target_payload.items()}
    code_fingerprint = source_fingerprint()
    if eval_split not in {"test", "validation"}:
        raise ValueError("eval_split must be test or validation")
    if (eval_split=="validation" and config.stream.validation_size==0 and
            config.stream.name not in {"synthetic","synthetic_rotation"}):
        raise ValueError(
            "Validation evaluation requested with zero held-out validation examples; "
            "choose a positive validation_size or explicitly request eval_split='test' "
            "for the historical full-training-pool protocol")
    device = resolve_device(config.device)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "training_checkpoint.pt"
    manifest_path = out / "manifest.json"
    solver_record = (
        {"foo_solver_device":
         os.environ.get("DRIFT_BGD_FOO_SOLVER_DEVICE", "").strip() or "default"}
        if config.bgd.optimizer == "foo_vb" else {})
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["config_digest"] != config.digest() or old["evaluation_split"] != eval_split:
            raise ValueError("Existing run manifest does not match configuration/split")
        if old.get("code_fingerprint") != code_fingerprint:
            raise ValueError("Source code changed since run initialization; refuse silent resume")
        if (old.get("adaptation_targets_sha256") != target_hash or
                old.get("adaptation_target_values") != target_payload):
            raise ValueError("Adaptation reference targets differ from original run")
        if any(old.get(key, value) != value for key, value in solver_record.items()):
            raise ValueError("FOO-VB solver device differs from the original run")
    elif resume:
        raise FileNotFoundError("Cannot resume without existing manifest")
    else:
        _atomic_json(manifest_path, {"config": config.as_dict(),
                     "config_digest": config.digest(),
                     "evaluation_split": eval_split, "method": config.diffusion.mode,
                     "code_fingerprint": code_fingerprint,
                     "adaptation_targets_sha256": target_hash,
                     "adaptation_target_values": target_payload,
                     **solver_record,
                     "status": "initialized", "version": "0.1.0"})
    seed_everything(config.seed, config.strict_determinism)
    data = (make_synthetic(config.stream)
            if config.stream.name in {"synthetic", "synthetic_rotation"}
            else load_gaussian(config.stream)
            if config.stream.name == "gaussian"
            else load_cifar10(config.stream, data_root, download=download)
            if config.stream.name == "cifar10"
            else load_mnist(config.stream, data_root, download=download))
    train_data, val_data, test_data = data
    dataset_hashes = dataset_fingerprints(train_data, val_data, test_data)
    condition_id = scientific_condition_id(config)
    run_id = stochastic_run_id(config)
    artifact_id = execution_artifact_id(
        config, code_fingerprint=code_fingerprint, evaluation_split=eval_split,
        dataset_fingerprints=dataset_hashes, resolved_device=str(device))
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text())
        recorded = existing_manifest.get("dataset_fingerprints")
        if recorded is not None and recorded != dataset_hashes:
            raise ValueError("Dataset contents changed since run initialization")
        if resume and recorded is None:
            raise ValueError("Cannot resume without dataset-content provenance")
        if resume and existing_manifest.get("execution_artifact_id") != artifact_id:
            raise ValueError("Execution artifact identity differs from checkpointed run")
        if not resume:
            existing_manifest.update({
                "dataset_fingerprints": dataset_hashes,
                "scientific_condition_id": condition_id,
                "stochastic_run_id": run_id,
                "execution_artifact_id": artifact_id,
            })
            _atomic_json(manifest_path, existing_manifest)
    stream = (OriginalPaperStream(config.stream, *train_data)
              if config.stream.scenario == "paper_profile"
              else TaskFreeStream(config.stream, *train_data))
    exposure_counter = ExposureCounter(
        dataset_size=len(train_data[1]), num_domains=config.stream.num_domains)
    eval_sets = build_eval_sets(config.stream,
                                val_data if eval_split == "validation" else test_data)
    if config.model.source_architecture == "original":
        model = construct_reference_mlp(config.model)
    else:
        model = (CIFARSmallCNN(config.model) if config.model.backbone == "small_cnn"
                 else MNISTMLP(config.model))
        if config.model.initialization == "legacy_xavier":
            from .upstream_adapter import original_initializer, _InitializerLogger
            original_initializer()(model, logger=_InitializerLogger(),
                                   conv_type="xavier", bias_type="xavier", bn_init="01")
    model = model.to(device=device, dtype=(torch.float64 if
                     config.bgd.track_b_precision == "float64" else torch.float32))
    if config.bgd.optimizer == "bgd":
        optimizer_class = (OriginalBGDAdapter if config.bgd.backend == "original"
                           else DiagonalBGD)
        if config.bgd.track_b_variant != "standard":
            from .track_b_mechanisms import TrackBDiagnosticBGD
            optimizer_class = TrackBDiagnosticBGD
        opt = optimizer_class(model, config.bgd)
    elif config.bgd.optimizer == "foo_vb":
        opt = MatrixFOOVB(
            model, mc_samples=config.bgd.mc_samples,
            alpha=config.bgd.foo_alpha, eta=config.bgd.foo_eta)
    else:
        opt = PointOptimizer(model, config.bgd)
    detector = (NullDetector(config.detector)
                if config.detector.mode == "off" else
                ThreeSignalCUSUM(config.detector)
                if config.detector.mode == "proposal_cusum" else
                VolatilityDetector(config.detector))
    temporal_gate=TemporalVolatilityGate(config.diffusion)
    rng_train = _make_generator(device, config.seed + 11003)
    rng_predict = _make_generator(device, config.seed + 22009)
    rng_eval = _make_generator(device, config.seed + 33013)
    traces = out/"prequential.jsonl"
    environment_file = out/"environment_truth.jsonl"
    eval_file = out/"evaluations.jsonl"
    ref_steps,eval_steps = required_evaluation_steps(
        stream.schedule,num_domains=config.stream.num_domains,
        interval=config.evaluation_interval)
    hidden_drift = DriftTruth(config.stream,stream.schedule)
    elapsed_previous = 0.0
    final_eval_rng_start = None
    if resume:
        if not checkpoint.exists():
            raise FileNotFoundError("Cannot resume without checkpoint")
        # Checkpoints contain both model tensors and RNG state for CPU and
        # CUDA generators. Loading every tensor onto `device` moves CPU stream
        # generator states to CUDA, where Generator.set_state rejects them.
        # Model and optimizer loaders copy their tensors to the live device.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config_digest"] != config.digest() or state["evaluation_split"] != eval_split:
            raise ValueError("Checkpoint configuration mismatch")
        if state.get("code_fingerprint") != code_fingerprint:
            raise ValueError("Checkpoint was produced by a different implementation")
        if state.get("adaptation_targets_sha256") != target_hash:
            raise ValueError("Checkpoint used a different evaluator reference target")
        if state.get("dataset_fingerprints") != dataset_hashes:
            raise ValueError("Checkpoint dataset content differs from current splits")
        if state.get("execution_artifact_id") != artifact_id:
            raise ValueError("Checkpoint execution identity mismatch")
        # Attest all three committed trace prefixes before mutating live state.
        cursor = int(state["stream"]["cursor"])
        trace_specs = (
            (traces, range(1,cursor+1)),
            (environment_file, range(1,cursor+1)),
            (eval_file, sorted(t for t in eval_steps if t<=cursor)),
        )
        recovered = []
        for trace_path, required_steps in trace_specs:
            committed = state.get("committed_traces",{}).get(trace_path.name)
            prefix = committed_prefix(trace_path,required_steps)
            assert_committed_record(prefix,committed)
            recovered.append((trace_path,prefix))
        for trace_path,prefix in recovered:
            restore_committed_prefix(trace_path,prefix)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        detector.load_state_dict(_tensor_tree_to_device(
            state["detector"], device))
        temporal_gate.load_state_dict(state["temporal_gate"])
        stream.load_state_dict(state["stream"])
        if temporal_gate.steps!=stream.cursor:
            raise ValueError("Temporal diffusion checkpoint step differs from stream cursor")
        exposure_counter.load_state_dict(state["exposure_counter"])
        if exposure_counter.total_draws != stream.cursor * config.stream.batch_size:
            raise ValueError("Checkpoint sample reuse accounting differs from stream cursor")
        rng_train.set_state(state["rng_train"])
        rng_predict.set_state(state["rng_predict"])
        rng_eval.set_state(state["rng_eval"])
        torch.set_rng_state(state["torch_rng_cpu"].cpu())
        if device.type == "cuda" and state.get("torch_rng_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_rng_cuda"]])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        elapsed_previous = float(state.get("elapsed_seconds", 0))
        final_eval_rng_start = state.get("final_eval_rng_start")
    elif traces.exists() or eval_file.exists() or environment_file.exists() or checkpoint.exists():
        raise FileExistsError("Run contains existing trace/checkpoint; use --resume")
    start = time.monotonic()
    try:
        with traces.open("a") as tp, eval_file.open("a") as ep, \
                environment_file.open("a") as envp:
            already_evaluated = {r["step"] for r in _read_jsonl(eval_file)}
            def do_eval(step: int) -> None:
                nonlocal final_eval_rng_start
                if step not in eval_steps or step in already_evaluated:
                    return
                if step == len(stream.schedule):
                    final_eval_rng_start = rng_eval.get_state().clone()
                vals = evaluate_all(model, opt, eval_sets, rng_eval,
                                    config.bgd.prediction_samples, device)
                vals["step"] = step
                ep.write(json.dumps(vals, allow_nan=False)+"\n")
                ep.flush()
                already_evaluated.add(step)

            def save_checkpoint() -> None:
                state = {
                    "config_digest": config.digest(), "evaluation_split": eval_split,
                    "code_fingerprint": code_fingerprint,
                    "adaptation_targets_sha256": target_hash,
                    "dataset_fingerprints": dataset_hashes,
                    "scientific_condition_id": condition_id,
                    "stochastic_run_id": run_id,
                    "execution_artifact_id": artifact_id,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "detector": detector.state_dict(),
                    "temporal_gate":temporal_gate.state_dict(),
                    "stream": stream.state_dict(),
                    "exposure_counter": exposure_counter.state_dict(),
                    "rng_train": rng_train.get_state(),
                    "rng_predict": rng_predict.get_state(),
                    "rng_eval": rng_eval.get_state(),
                    "final_eval_rng_start": final_eval_rng_start,
                    "torch_rng_cpu": torch.get_rng_state(),
                    "torch_rng_cuda": (torch.cuda.get_rng_state_all()
                                        if device.type == "cuda" else None),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "elapsed_seconds": elapsed_previous + time.monotonic()-start,
                }
                # Ensure all three evidence files are flushed before publication.
                for handle in (tp,ep,envp):
                    handle.flush()
                    os.fsync(handle.fileno())
                state["committed_traces"] = {
                    trace_path.name: prefix_record(
                        committed_prefix(trace_path, required_steps))
                    for trace_path, required_steps in (
                        (traces, range(1,stream.cursor+1)),
                        (environment_file, range(1,stream.cursor+1)),
                        (eval_file, sorted(t for t in eval_steps if t<=stream.cursor)),
                    )
                }
                _atomic_torch_save(checkpoint, state)

            if stream.cursor == 0:
                do_eval(0)
            maximum = len(stream.schedule) if stop_after is None else min(
                len(stream.schedule), stop_after)
            if maximum < stream.cursor:
                raise ValueError("stop_after earlier than checkpoint progress")
            while stream.cursor < maximum:
                envelope = stream.next_batch()
                # Absolutely no domain or transition metadata is supplied
                # to detector/model in the task-free methods.
                x = envelope.learner.inputs.to(device=device, dtype=next(model.parameters()).dtype)
                with torch.no_grad():
                    probs = posterior_predict(model, opt, x, rng_predict,
                                              config.bgd.prediction_samples)
                    y = envelope.learner.labels.to(device)
                    scores = prequential_metrics(probs, y)
                # Evidence available to the learner before the current update.
                lagged_kl = getattr(detector, "last_kl", None)
                lagged_conflict = detector.last_conflict
                detection = detector.observe(scores["nll"])
                track_kl = (config.detector.mode == "proposal_cusum" or
                            config.detector.record_full_posterior_kl or
                            stream.cursor % config.evaluation_interval == 0)
                before = opt.copy_posterior() if track_kl else None
                oracle = None
                if config.diffusion.mode == "oracle":
                    # Clearly non-task-free diagnostic only.
                    oracle = 1.0 if envelope.truth.phase == "transition" else 0.0
                # Temporal control receives only the causal detector signal.
                temporally_gated_volatility=temporal_gate.observe(
                    detection.volatility)
                applied_volatility = (min(1.0, detection.volatility *
                    (1 + config.diffusion.rate_gain*detection.rate_proxy))
                    if config.diffusion.mode == "rate_selective"
                    else temporally_gated_volatility)
                diffusion = opt.apply_diffusion(
                    config.diffusion, applied_volatility, oracle_level=oracle)
                # Separate the original posterior -> posterior-after-update
                # displacement from the BGD likelihood step alone. The former
                # includes OUR injected variance and can create feedback.
                # The default uses lagged total KL, exactly as in the proposal;
                # the latter is a named diagnostic/ablation.
                prior_after_diffusion = (opt.copy_posterior()
                    if config.detector.mode == "proposal_cusum" else None)
                if config.bgd.track_b_record_updates:
                    from .track_b_update_stats import snapshot, update_statistics
                    update_before = snapshot(model)
                bgd_train_step(model, opt, x, y, rng_train)
                track_b_update = (update_statistics(model, opt, update_before, len(y))
                                  if config.bgd.track_b_record_updates else {})
                if config.detector.mode != "off":
                    detector.update_gradient(opt.last_g)
                kl = opt.kl_from(before) if before is not None else None
                kl_likelihood = (opt.kl_from(prior_after_diffusion)
                    if prior_after_diffusion is not None else None)
                if kl is not None and hasattr(detector, "update_posterior_kl"):
                    detector_kl = (kl_likelihood if
                        config.detector.kl_evidence_basis == "likelihood_only" else kl)
                    # Completed previous update ONLY: used by the next minibatch.
                    detector.update_posterior_kl(detector_kl)
                row = {"step": stream.cursor, "batch_size": len(y),
                       "prequential_nll": scores["nll"],
                       "prequential_accuracy": scores["accuracy"],
                       "prequential_brier": scores["brier"],
                       "volatility": detection.volatility,
                       "temporal_gate_mode":config.diffusion.temporal_gate,
                       "temporal_output_volatility":temporally_gated_volatility,
                       "applied_volatility": applied_volatility,
                       "rate_proxy": detection.rate_proxy,
                       "acceleration_proxy": detection.acceleration_proxy,
                       "active_duration": detection.active_duration,
                       "surprise_z": detection.surprise_z,
                       "fast": detection.fast, "persistent": detection.persistent,
                       "alarm": detection.alarm, "alarm_active": detection.active,
                       "gradient_conflict": detector.last_conflict,
                       "lagged_gradient_conflict": lagged_conflict,
                       "lagged_posterior_kl": lagged_kl,
                       "posterior_kl": kl,
                       "posterior_kl_likelihood_only": kl_likelihood,
                       "kl_evidence_basis": config.detector.kl_evidence_basis,
                       **diffusion, **track_b_update}
                if stream.cursor % config.evaluation_interval == 0:
                    row["posterior"] = opt.posterior_summary()
                tp.write(json.dumps(row, allow_nan=False)+"\n")
                # Evaluator-only ground-truth trace; never passed to learner.
                known = envelope.truth.source_domains
                discrete = known[known >= 0]
                hist = torch.bincount(discrete, minlength=config.stream.num_domains).tolist()
                continuous_count = int((known < 0).sum().item())
                if sum(hist) + continuous_count != len(y):
                    raise AssertionError("Environmental source accounting mismatch")
                exposure_info = exposure_counter.observe(
                    envelope.truth.source_domains, envelope.truth.source_indices)
                true_change = hidden_drift.at(stream.cursor - 1)
                envp.write(json.dumps({"step": stream.cursor,
                            "true_drift_rate_proxy": true_change.rate,
                            "truth_measure": true_change.measure,
                            "nominal_domain_probabilities": true_change.domain_probabilities,
                            "continuous_rotation_degrees": true_change.rotation_degrees,
                            "gaussian_population_joint_tv_rate": true_change.population_joint_tv,
                            "gaussian_population_truth_measure": true_change.population_truth_measure,
                            "source_domain_counts": hist,
                            "continuous_transform_count": continuous_count,
                            "is_continuous_trajectory": continuous_count > 0,
                            "phase": envelope.truth.phase,
                            "transition_index": envelope.truth.transition_index,
                            "chunk_index": envelope.truth.chunk_index,
                            **({"track_b_corrupted_labels": envelope.truth.corrupted_labels}
                               if config.stream.track_b_label_rate else {}),
                            "mixture_weight": envelope.truth.mixture_weight,
                            **exposure_info})+"\n")
                if stream.cursor in eval_steps:
                    do_eval(stream.cursor)
                if stream.cursor % config.checkpoint_interval == 0:
                    save_checkpoint()
            save_checkpoint()
    except BaseException as exc:
        _atomic_json(out/"failure.json", {"type": type(exc).__name__,
                                         "error": str(exc),
                                         "completed_steps": stream.cursor})
        raise
    records = _read_jsonl(traces)
    evaluation = _read_jsonl(eval_file)
    complete = stream.cursor == len(stream.schedule)
    if complete and (out/"failure.json").exists():
        # A resumed run finished: keep the evidence without marking it failed.
        (out/"failure.json").replace(out/"failure.resumed.json")
    if not complete:
        report = {"status": "partial", "completed_steps": stream.cursor,
                  "total_steps": len(stream.schedule), "device": str(device)}
    else:
        retention = evaluate_retention(evaluation, ref_steps, config.stream.num_domains)
        alarms = [row["step"] for row in records if row["alarm"]]
        environment_rows = _read_jsonl(environment_file)
        report = {
            "status": "completed", "completed_steps": stream.cursor,
            "total_steps": len(stream.schedule), "device": str(device),
            "parameters": count_parameters(model),
            "optimizer": config.bgd.optimizer,
            "gradient_reduction": config.bgd.gradient_reduction,
            "bgd_backend": (
                config.bgd.backend if config.bgd.optimizer == "bgd" else
                "matrix_foo_vb" if config.bgd.optimizer == "foo_vb" else "point"),
            "model_source": config.model.source_architecture,
            "model_initialization": config.model.initialization,
            "detector_mode": config.detector.mode,
            "code_fingerprint": code_fingerprint,
            "adaptation_targets_sha256": target_hash,
            "stream_examples": stream.cursor * config.stream.batch_size,
            "training_backwards": stream.cursor * config.bgd.mc_samples,
            "prediction_forwards": stream.cursor * config.bgd.prediction_samples,
            "training_forwards": stream.cursor * config.bgd.mc_samples,
            "evaluation_forwards": sum((sum((len(labels)+255)//256
                 for _, labels in eval_sets)*config.bgd.prediction_samples)
                 for _ in evaluation),
            "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                     if device.type == "cuda" else None),
            "mean_prequential_nll": sum(r["prequential_nll"] for r in records)/len(records),
            "mean_prequential_accuracy": sum(r["prequential_accuracy"] for r in records)/len(records),
            "mean_prequential_brier": sum(r["prequential_brier"] for r in records)/len(records),
            "retention": retention,
            "final_mean_brier": (
                sum(evaluation[-1]["briers"][d] for d in retention["acquired_domains"]) /
                len(retention["acquired_domains"]) if retention["acquired_domains"] else None),
            "final_mean_ece": (
                sum(evaluation[-1]["eces"][d] for d in retention["acquired_domains"]) /
                len(retention["acquired_domains"]) if retention["acquired_domains"] else None),
            "detection": detection_metrics(alarms, stream.schedule.transitions(), stream.cursor),
            "adaptation": adaptation_delay_metrics(evaluation, stream.schedule.transitions(),
                                                   adaptation_targets),
            "recurrence": recurrence_metrics(evaluation, stream.schedule.transitions()),
            "transient_recovery":(
                transient_recovery_metrics(evaluation,stream.schedule.transitions())
                if config.stream.scenario=="pulse"
                else {"status":"not_applicable","reason":"non_pulse_stream"}),
            "multi_excursion_recovery":(
                multi_excursion_recovery_metrics(
                    evaluation,stream.schedule.transitions())
                if config.stream.scenario=="custom_visits"
                else {"status":"not_applicable","reason":"non_custom_visit_stream"}),
            "rate_tracking": rate_tracking_metrics(records, environment_rows,
                                                   scenario=config.stream.scenario),
            "latent_rate_diagnostics": rate_response_diagnostics(
                records, environment_rows),
            "gaussian_population_rate_tracking": (
                gaussian_population_rate_tracking(records,environment_rows,
                                                  scenario=config.stream.scenario)
                if config.stream.name=="gaussian"
                else {"status":"not_applicable","reason":"non_gaussian_data"}),
            "gaussian_population_rate_diagnostics": (
                rate_response_diagnostics(
                    records,environment_rows,
                    truth_key="gaussian_population_joint_tv_rate",
                    measure_key="gaussian_population_truth_measure")
                if config.stream.name=="gaussian"
                else {"status":"not_applicable","reason":"non_gaussian_data"}),
            "stable_false_alarms": stable_false_alarm_rate(
                alarms, stream.schedule.transitions(), stream.cursor),
            "posterior": opt.posterior_summary(),
            "temporal_gate_state":temporal_gate.state_dict(),
            "wall_seconds": elapsed_previous+time.monotonic()-start,
            "known_task_oracle": config.diffusion.mode == "oracle",
        }
    report["exposure_accounting"] = exposure_counter.summary()
    if complete:
        report["adaptation_survival"] = adaptation_survival(report["adaptation"])
    else:
        report["adaptation_survival"] = {
            "status":"not_available_partial",
            "reason":"Online stream has not reached its planned end"}
    report.update({
        "dataset_fingerprints": dataset_hashes,
        "scientific_condition_id": condition_id,
        "stochastic_run_id": run_id,
        "execution_artifact_id": artifact_id,
    })
    # Publish complete trace digests in independently inspectable JSON files.
    # The checkpoint also contains committed-prefix attestations for recovery.
    completed_trace_hashes = {
        path.name: prefix_record(path.read_bytes())
        for path in (traces, environment_file, eval_file)
    }
    report["completed_trace_hashes"] = completed_trace_hashes
    # The final checkpoint has already been atomically published above.
    # Hash it in streaming chunks so large matrix-FOO covariance states
    # cannot force a second full checkpoint into host memory.
    final_checkpoint_record=file_record(checkpoint)
    report["completed_checkpoint_record"]=final_checkpoint_record
    _atomic_json(out/"summary.json", report)
    _atomic_json(manifest_path, {"config": config.as_dict(), "config_digest": config.digest(),
                 "evaluation_split": eval_split, "method": config.diffusion.mode,
                 "code_fingerprint": code_fingerprint,
                 "adaptation_targets_sha256": target_hash,
                 "adaptation_target_values": target_payload,
                 "dataset_fingerprints": dataset_hashes,
                 "scientific_condition_id": condition_id,
                 "stochastic_run_id": run_id,
                 "execution_artifact_id": artifact_id,
                 "completed_trace_hashes": completed_trace_hashes,
                 "completed_checkpoint_record": final_checkpoint_record,
                 **solver_record,
                 "status": report["status"], "version": "0.1.0"})
    return report
