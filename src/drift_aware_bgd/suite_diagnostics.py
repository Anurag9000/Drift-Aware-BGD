"""Fail-closed suite-wide stagewise diagnostic acceptance before aggregation.

All planned jobs must be scientifically valid; warning-heavy but valid
results are retained rather than silently excluded from aggregate outcomes.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from .experiments import read_plan
from .stagewise_diagnostics import diagnose_run, _targets
from .suite_audit import audit_suite


def diagnose_suite(plan_path: str | Path, output: str | Path, *,
                   output_root: str | Path = ".",
                   expected_jobs: int = 300,
                   expected_strata: int = 75,
                   required_methods: tuple[str,...] = (
                       "none","proposal_constant",
                       "proposal_global","proposal_selective"),
                   acceptance_targets: dict | None = None) -> dict:
    """Inspect all planned results; never pick only successful treatments."""
    plan_path=Path(plan_path)
    root=Path(output_root).resolve()
    if not plan_path.is_absolute():
        plan_path=root/plan_path
    targets=_targets(acceptance_targets)
    audit=audit_suite(plan_path,
        required_methods=required_methods,
        check_results=True,
        expected_total_jobs=expected_jobs,
        expected_pairing_strata=expected_strata,
        output_root=root)
    if not audit["complete"]:
        raise ValueError("Suite diagnostic acceptance requires a FULLY validated matched plan")
    jobs=read_plan(plan_path)
    results=[]
    warnings=Counter()
    for cfg in jobs:
        path=Path(cfg.output_dir)
        if not path.is_absolute():
            path=root/path
        report=diagnose_run(path,targets=targets)
        if not report.get("artifact_valid") or not report.get(
                "ready_for_scientific_aggregation"):
            raise ValueError(
                "Stagewise diagnostic integrity failure: " + str(path))
        for flag in report["flags"]:
            warnings[flag["category"]]+=1
        results.append({
            "run_dir":str(path),"config_digest":cfg.digest(),
            "seed":cfg.seed,
            "method":cfg.diffusion.mode if cfg.bgd.optimizer=="bgd"
                     else cfg.bgd.optimizer,
            "flag_categories":[x["category"] for x in report["flags"]],
            "all_predeclared_targets_met":
                report.get("all_predeclared_targets_met",True),
        })
    payload={
        "schema":"drift-bgd-suite-diagnostics-v1",
        "plan_sha256":hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "plan_path":str(plan_path),
        "evaluated_job_count":len(jobs),
        "expected_job_count":expected_jobs,
        "matched_strata":audit["matched_strata"],
        "predeclared_acceptance_targets":targets,
        "warning_counts":dict(sorted(warnings.items())),
        "integrity_failures":0,
        "results":results,
        "meaning":"All planned valid jobs retained, including low-performing runs",
    }
    destination=Path(output)
    if not destination.is_absolute():
        destination=root/destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x") as stream:
        stream.write(json.dumps(payload,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return payload
