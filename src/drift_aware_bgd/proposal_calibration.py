"""Frozen robust CUSUM normalizers from independent stationary validation traces."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import math
import statistics
from .seed_splits import assert_reserved_seed_separation


# Accumulator settings added after the first frozen documents; a document that
# lacks them was fitted with these values.
SIGNAL_POLICY_DEFAULTS = {"cusum_leak": 1.0, "cusum_anti_windup": False}


def complete_signal_policy(policy: dict | None) -> dict:
    return {**SIGNAL_POLICY_DEFAULTS, **(policy or {})}


def stationary_reference_protocol(cfg) -> dict:
    """Stationary model/stream conditions which must match across calibration runs.

    Deliberately excludes run seed, source permutation RNG seed and run length:
    those are independent validation replicates, NOT a license to change
    optimizer/model hyperparameters or the data-generating distribution.
    """
    from dataclasses import asdict
    return {
        "model": asdict(cfg.model),
        "bgd": cfg.as_dict()["bgd"],
        "stream": {
            "name": cfg.stream.name,
            "scenario": cfg.stream.scenario,
            "severity": cfg.stream.severity,
            "num_domains": cfg.stream.num_domains,
            "batch_size": cfg.stream.batch_size,
            "validation_size": cfg.stream.validation_size,
            "max_eval_examples": cfg.stream.max_eval_examples,
            "stationary_domain": cfg.stream.stationary_domain,
        },
        "prediction_interval": cfg.prediction_interval,
        "kl_evidence_basis": cfg.detector.kl_evidence_basis,
    }


def fit_cusum_calibration(run_dirs: list[str], output: str,
                          *, min_observations: int = 500,
                          threshold_run_dirs: list[str] | None = None,
                          target_fpr: float = 1.0) -> dict:
    if min_observations < 10 or not run_dirs:
        raise ValueError("Need run directories and >=10 observations")
    values = {"surprise": [], "kl": [], "conflict": []}
    sources = []
    fingerprints = set()
    seen = set()
    policy = None
    source_protocol = None
    normalization_seed_pairs = set()
    for directory in run_dirs:
        run = Path(directory)
        real_path = str(run.resolve())
        if real_path in seen:
            raise ValueError("Duplicate stationary calibration source")
        seen.add(real_path)
        manifest = json.loads((run / "manifest.json").read_text())
        from .config import RunConfig
        cfg = manifest["config"]
        parsed = RunConfig.from_dict(cfg)
        if manifest.get("config_digest") != parsed.digest():
            raise ValueError("Stationary normalizer config digest mismatch")
        if (parsed.model.source_architecture != "original" or
                parsed.model.initialization != "legacy_xavier" or
                parsed.model.hidden_dim != 200):
            raise ValueError("Stationary normalizer requires source-original MLP")
        run_protocol = stationary_reference_protocol(parsed)
        if source_protocol is None:
            source_protocol = run_protocol
        elif run_protocol != source_protocol:
            raise ValueError("Stationary normalizers changed source model/stream protocol")
        source_seed = int(cfg["seed"])
        stream_seed = int(cfg["stream"]["training_seed"])
        assert_reserved_seed_separation(
            source_seed, stream_seed, role="detector_normalizer")
        if (source_seed in {41, 42, 43, 44, 45} or
                stream_seed in {41, 42, 43, 44, 45}):
            raise ValueError("Calibration overlaps frozen scientific seeds")
        if source_seed in normalization_seed_pairs or stream_seed in normalization_seed_pairs:
            raise ValueError("Normalizer streams reuse an earlier initialization/training seed")
        normalization_seed_pairs.update((source_seed, stream_seed))
        fingerprint = manifest.get("code_fingerprint")
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64 or
                any(ch not in "0123456789abcdef" for ch in fingerprint)):
            raise ValueError("Missing reliable stationary source fingerprint")
        fingerprints.add(fingerprint)
        if manifest.get("status") != "completed":
            raise ValueError("Refusing incomplete stationary calibration source")
        summary = json.loads((run / "summary.json").read_text())
        if (summary.get("status") != "completed" or
                summary.get("completed_steps") != cfg["stream"]["total_steps"] or
                summary.get("code_fingerprint") != fingerprint):
            raise ValueError("Stationary calibration reference must be complete")
        if cfg["stream"]["scenario"] not in {"stationary", "stationary_chunks"}:
            raise ValueError("CUSUM calibration requires stationary reference")
        if manifest["evaluation_split"] != "validation":
            raise ValueError("CUSUM calibration requires validation reference")
        if cfg["diffusion"]["mode"] != "none":
            raise ValueError("CUSUM calibration must not be adaptive")
        detector = cfg["detector"]
        current_policy = {key: detector.get(key) for key in (
            "cusum_weights", "cusum_low", "cusum_max", "z_clip",
            "cusum_fast_decay", "cusum_slow_decay", "kl_evidence_basis",
            "cusum_instantaneous",
            "warmup_steps")}
        # Run manifests omit these when they hold their default value.
        current_policy.update({key: detector.get(key, default)
                               for key, default in SIGNAL_POLICY_DEFAULTS.items()})
        if policy is None:
            policy = current_policy
        elif policy != current_policy:
            raise ValueError("Incompatible stationary signal/detector policies")
        if detector.get("mode") != "proposal_cusum" or detector["enabled"]:
            raise ValueError("Expected disabled proposal_cusum diagnostics")
        if (cfg["bgd"].get("backend") != "original" or
                cfg["bgd"].get("optimizer") != "bgd"):
            raise ValueError("Expected original-source BGD reference")
        path = run/"prequential.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        n = 0
        rows = [line for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != cfg["stream"]["total_steps"]:
            raise ValueError("Stationary reference trace is incomplete")
        for expected_step, line in enumerate(rows, start=1):
            row = json.loads(line)
            if row.get("step") != expected_step:
                raise ValueError("Non-contiguous stationary reference steps")
            # CUSUM does not emit alarms or accumulate evidence during
            # startup. Fit normalizers to the same post-warmup population,
            # not transient initial supervised optimization gradients.
            if expected_step <= parsed.detector.warmup_steps:
                continue
            observed = (row.get("prequential_nll"), row.get("lagged_posterior_kl"),
                        row.get("lagged_gradient_conflict"))
            if any(x is None for x in observed):
                continue
            if any(not math.isfinite(float(x)) for x in observed):
                raise ValueError("Nonfinite calibration evidence")
            for key, value in zip(values, observed):
                values[key].append(float(value))
            n += 1
        sources.append({"run_dir": real_path, "usable_steps": n,
                        "excluded_warmup_steps": parsed.detector.warmup_steps,
                        "seed": source_seed, "training_seed": stream_seed,
                        "config_digest": manifest["config_digest"],
                        "code_fingerprint": fingerprint,
                        "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    n = len(values["surprise"])
    if n < min_observations:
        raise ValueError(f"Insufficient observations: {n}; need {min_observations}")
    if len(fingerprints) != 1:
        raise ValueError("Calibration mixes incompatible source revisions")
    reference = {}
    for key, data in values.items():
        center = statistics.median(data)
        mad = statistics.median(abs(x-center) for x in data)
        reference[key] = {"median": center, "mad": mad,
                          "scale_floor": max(1e-6, abs(center)*1e-3)}
    result = {"method": "proposal_cusum", "calibration": reference,
              "n_observations": n, "sources": sources,
              "code_fingerprint": next(iter(fingerprints)),
              "signal_policy": policy,
              "stationary_reference_protocol": source_protocol,
              "threshold_calibration": {"calibrated": False}}
    if threshold_run_dirs:
        from .config import DetectorConfig
        from .proposal_thresholds import select_stationary_cusum_thresholds
        # Threshold tuning uses held-out stationary streams, never the data
        # used to estimate normalization medians/MADs.
        threshold_rows = []
        holdout_sources = []
        # Both the top-level model seed and the training-stream seed
        # carry causal randomness. Neither may overlap a normalization run.
        normalization_seeds = normalization_seed_pairs
        holdout_seeds = set()
        for dirname in threshold_run_dirs:
            root = Path(dirname)
            location = str(root.resolve())
            if location in seen:
                raise ValueError("Calibration/threshold source directories overlap")
            seen.add(location)
            manifest = json.loads((root/"manifest.json").read_text())
            summary = json.loads((root/"summary.json").read_text())
            cfg = manifest["config"]
            from .config import RunConfig
            parsed = RunConfig.from_dict(cfg)
            if manifest.get("config_digest") != parsed.digest():
                raise ValueError("Threshold holdout config digest mismatch")
            if (parsed.model.source_architecture != "original" or
                    parsed.model.initialization != "legacy_xavier" or
                    parsed.model.hidden_dim != 200):
                raise ValueError("Threshold holdout requires source-original MLP")
            if stationary_reference_protocol(parsed) != source_protocol:
                raise ValueError("Threshold holdout changed source model/stream protocol")
            fingerprint = manifest.get("code_fingerprint")
            if fingerprint != result["code_fingerprint"]:
                raise ValueError("Threshold source is from another code revision")
            if (manifest.get("status") != "completed" or
                    summary.get("status") != "completed" or
                    summary.get("code_fingerprint") != fingerprint or
                    summary.get("completed_steps") != cfg["stream"]["total_steps"] or
                    manifest["evaluation_split"] != "validation"):
                raise ValueError("Threshold source must be a completed validation run")
            if (cfg["stream"]["scenario"] not in {"stationary", "stationary_chunks"} or
                    cfg["diffusion"]["mode"] != "none" or
                    cfg["bgd"].get("backend") != "original" or
                    cfg["bgd"].get("optimizer") != "bgd" or
                    cfg["detector"].get("mode") != "proposal_cusum" or
                    cfg["detector"].get("enabled")):
                raise ValueError("Threshold source must use disabled stationary original BGD")
            candidate_policy = {
                key: cfg["detector"].get(key, SIGNAL_POLICY_DEFAULTS.get(key))
                for key in policy}
            if candidate_policy != policy:
                raise ValueError("Threshold source changed the signal estimator")
            seed = int(cfg["seed"])
            train_seed = int(cfg["stream"]["training_seed"])
            assert_reserved_seed_separation(
                seed, train_seed, role="detector_threshold")
            if (seed in {41,42,43,44,45} or train_seed in {41,42,43,44,45} or
                    seed in normalization_seeds or train_seed in normalization_seeds or
                    seed in holdout_seeds or train_seed in holdout_seeds):
                raise ValueError("Stationary normalizer and threshold seeds must be disjoint")
            holdout_seeds.update((seed, train_seed))
            trace_file = root/"prequential.jsonl"
            raw = trace_file.read_bytes()
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if (len(rows) != cfg["stream"]["total_steps"] or
                    any(row.get("step") != i for i,row in enumerate(rows,1))):
                raise ValueError("Threshold trace is incomplete or out of order")
            # Each run has its own sequential detector reset.
            threshold_rows.append(rows)
            holdout_sources.append({
                "run_dir": location, "seed": seed, "training_seed": train_seed,
                "code_fingerprint": fingerprint,
                "trace_sha256": hashlib.sha256(raw).hexdigest()
            })
        if sum(len(rows) for rows in threshold_rows) < min_observations:
            raise ValueError("Insufficient disjoint threshold-validation observations")
        kwargs = {key: value for key,value in policy.items() if value is not None}
        base = DetectorConfig(**kwargs)
        # A candidate's CUSUM state must reset on each independent run. Fit
        # each candidate against a run-separated sequence with explicit resets.
        # Individual runs are combined through length-weighted alarm counts.
        from .proposal_thresholds import fit_disjoint_cusum_thresholds
        result["threshold_calibration"] = fit_disjoint_cusum_thresholds(
            threshold_rows, reference, base, target_false_alarms_per_1000=target_fpr)
        result["threshold_calibration"]["sources"] = holdout_sources
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"Frozen calibration exists: {dest}")
    with dest.open("x") as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2,
                                allow_nan=False)+"\n")
    return result
