"""Fail-closed experiment-plan and pairing completeness audit.

A plan with missing method/seed cells is not a completed scientific study.
No run is trained here; result validation is optional for plan-only inspection.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .experiments import read_plan, validate_run


def _stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _method(cfg, dimension: str="diffusion") -> str:
    if dimension == "matched_q":
        if (cfg.bgd.optimizer!="bgd" or
                not cfg.diffusion.matched_q_audit_sha256 or
                not cfg.diffusion.matched_q_calibration_sha256):
            raise ValueError("Matched-Q study requires pinned BGD variance-audit evidence")
        return cfg.diffusion.mode
    if dimension == "diffusion":
        return cfg.bgd.optimizer if cfg.bgd.optimizer != "bgd" else cfg.diffusion.mode
    if dimension != "detector":
        raise ValueError("Unknown method dimension")
    if cfg.bgd.optimizer != "bgd" or cfg.diffusion.mode != "none":
        raise ValueError("Detector-only controls require BGD and no diffusion")
    if cfg.detector.mode == "off" and not cfg.detector.enabled:
        return "bgd_plain"
    if cfg.detector.mode == "ema" and cfg.detector.enabled:
        return "bgd_passive_ema"
    if cfg.detector.mode == "proposal_cusum" and cfg.detector.enabled:
        return "bgd_passive_cusum"
    raise ValueError("Unsupported passive detector control")


def _pairing_identity(cfg, dimension: str="diffusion") -> str:
    """Keep all environment, model, seed and evaluator factors paired.

    Only the diffusion *method* is varied. This pairing key deliberately
    refuses to equate different optimizers, architectures or detector policies;
    external Bayesian comparators require a separate declared comparison
    protocol, rather than the primary BGD matching rule.
    """
    definition = cfg.as_dict()
    definition.pop("output_dir")
    definition.pop("checkpoint_interval")
    definition.pop("device")
    if dimension in {"diffusion","matched_q"}:
        definition["diffusion"].pop("mode")
        if dimension == "matched_q":
            # Empirically Q-matched strengths are controlled treatment
            # parameters, not uncontrolled design variation.
            definition["diffusion"].pop("strength")
    elif dimension == "detector":
        definition.pop("detector")
    else:
        raise ValueError("Unknown pairing dimension")
    return _stable_hash({"schema":"drift-bgd-pair-stratum-v1",
                         "configuration":definition})


def audit_suite(plan_path: str | Path, *, required_methods: tuple[str,...] | None = None,
                check_results: bool = True,
                expected_total_jobs: int | None = None,
                expected_pairing_strata: int | None = None,
                method_dimension: str = "diffusion",
                output_root: str | Path | None = None) -> dict:
    if method_dimension not in {"diffusion","detector","matched_q"}:
        raise ValueError("Unknown method dimension")
    for name,value in (("expected_total_jobs",expected_total_jobs),
                       ("expected_pairing_strata",expected_pairing_strata)):
        if value is not None and (isinstance(value,bool) or
                                  not isinstance(value,int) or value<1):
            raise ValueError(f"{name} must be a positive integer")
    jobs = read_plan(plan_path)
    if not jobs:
        raise ValueError("Scientific experiment plan has no jobs")
    if required_methods is not None:
        required_methods = tuple(required_methods)
        if not required_methods or len(set(required_methods)) != len(required_methods):
            raise ValueError("Expected methods must be nonempty and unique")
    observed_methods = {_method(j,method_dimension) for j in jobs}
    expected_methods = set(required_methods) if required_methods else observed_methods
    groups = defaultdict(dict)
    repeated_outputs = []
    paths = set()
    for job in jobs:
        path = str(Path(job.output_dir))
        if path in paths:
            repeated_outputs.append(path)
        paths.add(path)
        group = groups[_pairing_identity(job,method_dimension)]
        method = _method(job,method_dimension)
        if method in group:
            raise ValueError("Duplicate method within paired experiment condition")
        group[method] = job
    missing_pair_cells = [
        {"pairing_identity":key, "missing_methods":sorted(expected_methods-set(group)),
         "observed_methods":sorted(group)}
        for key,group in sorted(groups.items())
        if expected_methods-set(group)
    ]
    extra_methods = sorted(observed_methods-expected_methods)
    missing_runs, invalid_runs, completed_runs = [], [], []
    if check_results:
        for job in jobs:
            out = Path(job.output_dir)
            if output_root is not None and not out.is_absolute():
                out = Path(output_root) / out
            if not (out/"manifest.json").is_file():
                missing_runs.append(str(out))
                continue
            result = validate_run(out)
            if result.get("valid") is True:
                completed_runs.append(str(out))
            else:
                invalid_runs.append({"output_dir":str(out),
                                     "problems":result.get("problems",[])})
    total = len(jobs)
    count_mismatch = (
        (expected_total_jobs is not None and total != expected_total_jobs) or
        (expected_pairing_strata is not None and
         len(groups) != expected_pairing_strata)
    )
    complete = (not missing_pair_cells and not extra_methods and not repeated_outputs
                and not count_mismatch
                and (not check_results or
                     (len(completed_runs)==total and not missing_runs and not invalid_runs)))
    return {
        "schema":"drift-bgd-suite-audit-v1",
        "plan":str(plan_path), "plan_only":not check_results,
        "method_dimension":method_dimension,
        "output_root":str(output_root) if output_root is not None else None,
        "expected_methods":sorted(expected_methods),
        "total_jobs":total, "total_pairing_strata":len(groups),
        "expected_total_jobs":expected_total_jobs,
        "expected_pairing_strata":expected_pairing_strata,
        "count_mismatch":count_mismatch,
        "matched_strata":len(groups)-len(missing_pair_cells),
        "missing_pair_cells":missing_pair_cells,
        "unexpected_methods":extra_methods,
        "duplicate_output_paths":sorted(set(repeated_outputs)),
        "completed_valid_jobs":len(completed_runs),
        "missing_results":missing_runs,
        "invalid_results":invalid_runs,
        "complete":complete,
        "warning":("Plan-only complete means fully planned, NOT executed"
                   if not check_results else
                   "Complete requires every planned job to pass scientific audit"),
    }
