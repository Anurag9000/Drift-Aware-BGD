"""Freeze exact *mean injected process variance* budget for proposal controls.

For original BGD with uniform sigma_0, proposal_constant injects the same
Q_i=sigma_0^2 * min(q_max, alpha * c) into every parameter at each update.
Consequently we can analytically choose c to match the adaptive validation
run's mean Q_i, independent of the learned posterior trajectory.

This does not claim equal final posterior variance, forgetting, or outcomes:
only the *injected process variance budget* is matched.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import math
from .seed_splits import assert_reserved_seed_separation


FORBIDDEN_CONFIRMATORY_SEEDS = frozenset((41, 42, 43, 44, 45))


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def freeze_proposal_constant_budget(
    run_dirs: list[str], output: str, *,
    minimum_steps: int = 100,
    forbidden_seeds: frozenset[int] = FORBIDDEN_CONFIRMATORY_SEEDS,
) -> dict:
    """Derive a fixed constant from completed, independent validation runs.

    Reject incomplete/invalid controls and confirmatory seed overlap. Every
    source run must use proposal_selective, original BGD and the same q_max,
    alpha and sigma_0. Numerical failures cannot be silently excluded.
    """
    if not run_dirs or minimum_steps < 1:
        raise ValueError("Expected at least one validation run and positive minimum_steps")
    settings = None
    fingerprints = set()
    sources = []
    q_total = 0.0
    observations = 0
    seen_runs = set()
    seen_random_streams = set()
    frozen_detector_identity = None
    per_run_mean_q = []
    for dirname in run_dirs:
        root = Path(dirname)
        resolved = str(root.resolve())
        if resolved in seen_runs:
            raise ValueError("Duplicate calibration run")
        seen_runs.add(resolved)
        manifest_path = root / "manifest.json"
        summary_path = root / "summary.json"
        trace_path = root / "prequential.jsonl"
        manifest = json.loads(manifest_path.read_text())
        summary = json.loads(summary_path.read_text())
        from .config import RunConfig
        config = manifest["config"]
        cfg = RunConfig.from_dict(config)
        if manifest.get("config_digest") != cfg.digest():
            raise ValueError("Budget validation source config digest mismatch")
        steps = int(config["stream"]["total_steps"])
        if (manifest.get("status") != "completed" or
                summary.get("status") != "completed" or
                summary.get("completed_steps") != steps):
            raise ValueError("Only completed validation runs may calibrate budget")
        if manifest["evaluation_split"] != "validation":
            raise ValueError("Calibrating on test results is forbidden")
        if config["diffusion"]["mode"] != "proposal_selective":
            raise ValueError("Budget source must be the selective adaptive policy")
        if config["bgd"]["optimizer"] != "bgd" or config["bgd"].get("backend") != "original":
            raise ValueError("Budget source must use original BGD")
        if config["detector"].get("mode") != "proposal_cusum":
            raise ValueError("Budget source must use proposal detector")
        if not config["detector"].get("enabled"):
            raise ValueError("Budget source detector must be enabled")
        source_seed = int(config["seed"])
        stream_seed = int(config["stream"]["training_seed"])
        assert_reserved_seed_separation(
            source_seed, stream_seed, role="q_budget")
        if source_seed in forbidden_seeds or stream_seed in forbidden_seeds:
            raise ValueError("Calibration overlaps frozen confirmatory seeds")
        if (source_seed in seen_random_streams or
                stream_seed in seen_random_streams):
            raise ValueError("Budget validation reused a model/training seed")
        seen_random_streams.update((source_seed, stream_seed))
        if (cfg.model.source_architecture != "original" or
                cfg.model.initialization != "legacy_xavier"):
            raise ValueError("Budget validation requires original-source MLP")
        identity = (cfg.detector.calibration_sha256,
                    cfg.detector.audit_sha256,
                    cfg.detector.closed_loop_audit_sha256)
        if (not cfg.detector.audit_empirically_passed or
                not cfg.detector.closed_loop_empirically_passed or
                any(not isinstance(x,str) or len(x)!=64 for x in identity)):
            raise ValueError(
                "Budget validation needs frozen CUSUM, passive and "
                "closed-loop passed audits")
        if frozen_detector_identity is None:
            frozen_detector_identity = identity
        elif identity != frozen_detector_identity:
            raise ValueError("Budget sources have incompatible detector provenance")
        std = _finite_float(config["bgd"]["std_init"], "std_init")
        alpha = _finite_float(config["diffusion"]["strength"], "strength")
        cap = _finite_float(config["diffusion"]["max_added_variance_ratio"], "q_max")
        if std <= 0 or alpha <= 0 or cap <= 0:
            raise ValueError("Positive proposal diffusion budget required")
        new_settings = (std, alpha, cap)
        if settings is None:
            settings = new_settings
        elif new_settings != settings:
            raise ValueError("Incompatible source process-noise parameters")
        fingerprint = manifest.get("code_fingerprint")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("Missing code fingerprint")
        if summary.get("code_fingerprint") != fingerprint:
            raise ValueError("Source summary fingerprint mismatch")
        fingerprints.add(fingerprint)
        trace = trace_path.read_bytes()
        rows = [line for line in trace.splitlines() if line.strip()]
        if len(rows) != steps:
            raise ValueError("Incomplete process-noise trace")
        bound = std * std * min(alpha, cap)
        run_q_total = 0.0
        for expected_step, line in enumerate(rows, start=1):
            row = json.loads(line)
            if row.get("step") != expected_step:
                raise ValueError("Non-contiguous validation process-noise steps")
            q = _finite_float(row.get("added_variance_mean"), "added_variance_mean")
            if q < 0 or q > bound + max(1e-12, bound*1e-5):
                raise ValueError("Observed process variance violates proposal bounds")
            q_total += q
            run_q_total += q
            observations += 1
        per_run_mean_q.append(run_q_total/steps)
        sources.append({
            "run_dir": resolved,
            "steps": steps,
            "seed": source_seed,
            "training_seed": stream_seed,
            "mean_added_variance": run_q_total/steps,
            "config_digest": manifest["config_digest"],
            "trace_sha256": hashlib.sha256(trace).hexdigest(),
            "code_fingerprint": fingerprint,
        })
    if observations < minimum_steps:
        raise ValueError(f"Insufficient validated observations: {observations}")
    if len(fingerprints) != 1:
        raise ValueError("Calibration sources come from different source revisions")
    std, alpha, cap = settings
    mean_q = q_total / observations
    max_q = std * std * min(alpha, cap)
    if mean_q > max_q + max(1e-12, max_q*1e-5):
        raise ValueError("Infeasible constant process-variance matching target")
    constant_level = min(1.0, max(0.0, mean_q / (std * std * alpha)))
    predicted_q = std * std * min(cap, alpha * constant_level)
    if not math.isclose(predicted_q, mean_q, rel_tol=1e-4,
                        abs_tol=max(1e-12, max_q*1e-4)):
        raise ValueError("Analytic constant diffusion budget does not match target")
    payload = {
        "method": "proposal_constant_variance_budget",
        "constant_level": constant_level,
        "target_mean_added_variance": mean_q,
        "predicted_constant_added_variance": predicted_q,
        "num_validation_steps": observations,
        "source_run_count": len(sources),
        "per_source_mean_added_variance": per_run_mean_q,
        "between_run_mean_variance_range": (
            max(per_run_mean_q)-min(per_run_mean_q)),
        "detector_calibration_sha256": frozen_detector_identity[0],
        "detector_audit_sha256": frozen_detector_identity[1],
        "closed_loop_audit_sha256": frozen_detector_identity[2],
        "std_init": std,
        "strength": alpha,
        "max_added_variance_ratio": cap,
        "code_fingerprint": next(iter(fingerprints)),
        "sources": sources,
        "meaning": "Matched mean per-parameter injected process variance, not posterior variance",
    }
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as out:
        out.write(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return payload


def load_proposal_constant_budget(path: str, cfg):
    """Set the constant-level control, rejecting mismatched scientific settings."""
    from dataclasses import replace
    blob = Path(path).read_bytes()
    payload = json.loads(blob)
    if payload.get("method") != "proposal_constant_variance_budget":
        raise ValueError("Wrong constant-diffusion calibration format")
    from .provenance import source_fingerprint
    if payload.get("code_fingerprint") != source_fingerprint():
        raise ValueError("Frozen process-noise budget belongs to another source revision")
    if cfg.bgd.optimizer != "bgd" or cfg.bgd.backend != "original":
        raise ValueError("Budget requires original-source BGD")
    expected = {
        "std_init": cfg.bgd.std_init,
        "strength": cfg.diffusion.strength,
        "max_added_variance_ratio": cfg.diffusion.max_added_variance_ratio,
    }
    for field, value in expected.items():
        if not math.isclose(_finite_float(payload.get(field), field), value,
                            rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Incompatible frozen process-noise setting: {field}")
    if (payload.get("detector_calibration_sha256") !=
            cfg.detector.calibration_sha256 or
            payload.get("detector_audit_sha256") != cfg.detector.audit_sha256 or
            payload.get("closed_loop_audit_sha256") !=
                cfg.detector.closed_loop_audit_sha256):
        raise ValueError(
            "Frozen process-noise budget references different detector "
            "or closed-loop verification evidence")
    level = _finite_float(payload["constant_level"], "constant_level")
    if not 0 <= level <= 1:
        raise ValueError("Frozen constant level out of range")
    if not payload.get("sources") or payload.get("num_validation_steps", 0) < 1:
        raise ValueError("Missing validation provenance")
    return replace(cfg.diffusion, constant_level=level,
                   constant_budget_sha256=hashlib.sha256(blob).hexdigest(),
                   constant_budget_source_runs=int(payload.get(
                       "source_run_count", len(payload["sources"]))),
                   constant_budget_source_steps=int(payload["num_validation_steps"]))
