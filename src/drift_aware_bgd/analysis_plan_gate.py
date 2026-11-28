"""Fail-closed provenance gate for confirmatory paired scientific inference.

A CSV alone cannot certify that all intended seeds, methods, durations and
severity cells were executed. This gate checks the frozen plan, all completed
run artifacts, and the exact aggregation CSV hash before inferential claims.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


def verify_confirmatory_aggregate(
    csv_path: str | Path, *,
    plan_path: str | Path,
    expected_total_jobs: int,
    expected_pairing_strata: int,
    required_methods: tuple[str,...] = (
        "none","proposal_constant","proposal_global","proposal_selective"),
    output_root: str | Path | None = None,
) -> dict:
    from .experiments import read_plan
    from .suite_audit import audit_suite

    csv_path,plan_path=Path(csv_path),Path(plan_path)
    if (isinstance(expected_total_jobs,bool) or
            not isinstance(expected_total_jobs,int) or expected_total_jobs<1 or
            isinstance(expected_pairing_strata,bool) or
            not isinstance(expected_pairing_strata,int) or
            expected_pairing_strata<1):
        raise ValueError("Confirmatory plan requires explicit positive job/stratum counts")
    if (not required_methods or len(set(required_methods))!=len(required_methods)):
        raise ValueError("Confirmatory methods must be uniquely predeclared")
    audit_path=csv_path.parent/"audit.json"
    if not audit_path.is_file():
        raise ValueError("Missing aggregation audit.json for confirmatory analysis")
    audit=json.loads(audit_path.read_text())
    from .analysis import read_aggregates
    rows=read_aggregates(csv_path)
    if not rows:
        raise ValueError("Confirmatory aggregation contains no completed runs")
    checksum=hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if audit.get("aggregation_csv_sha256")!=checksum:
        raise ValueError("Aggregation CSV checksum is missing or mismatched")
    if audit.get("planned_manifest_sha256")!=hashlib.sha256(
            plan_path.read_bytes()).hexdigest():
        raise ValueError("Planned experiment manifest is not the frozen aggregate source")
    if (audit.get("valid_jobs")!=len(rows) or
            audit.get("invalid_or_incomplete_jobs") or
            audit.get("plan_jobs")!=expected_total_jobs):
        raise ValueError("Incomplete or inconsistent aggregation audit")
    plan=read_plan(plan_path)
    if len(plan)!=expected_total_jobs:
        raise ValueError("Frozen planned job count does not match declared design")
    planned_ids=Counter(cfg.digest()[:16] for cfg in plan)
    observed_ids=Counter(row.get("job_id") for row in rows)
    if planned_ids!=observed_ids or any(n!=1 for n in planned_ids.values()):
        raise ValueError(
            "Incomplete confirmatory CSV: missing, duplicate or foreign job IDs")
    if any(row.get("evaluation_split")!="test" for row in rows):
        raise ValueError("Confirmatory inference requires explicitly held-out test results")
    evidence=audit_suite(
        plan_path,required_methods=required_methods,
        expected_total_jobs=expected_total_jobs,
        expected_pairing_strata=expected_pairing_strata,
        check_results=True,output_root=output_root,
    )
    if not evidence.get("complete"):
        raise ValueError("Planned scientific suite is not fully executed and valid")
    return {
        "status":"complete_confirmatory_suite",
        "plan":str(plan_path),
        "plan_sha256":audit["planned_manifest_sha256"],
        "aggregate_csv_sha256":checksum,
        "planned_jobs":len(plan),
        "validated_csv_rows":len(rows),
        "required_methods":list(required_methods),
        "expected_pairing_strata":expected_pairing_strata,
        "full_artifact_audit_passed":True,
    }
