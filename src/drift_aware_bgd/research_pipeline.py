"""Dependency-aware source-first research workflow with auditable stage receipts.

This orchestrator DOES NOT automatically run any training: the status/plan
API is read-only. Executing a stage requires explicit "pipeline-run".
Stages follow the existing pinned source-first shell entrypoints.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Mapping
from .runtime_manifest import runtime_environment, environment_sha256


@dataclass(frozen=True)
class Stage:
    name: str
    parents: tuple[str, ...]
    argv: tuple[str, ...]
    outputs: tuple[str, ...]


# Stage names and prerequisites are frozen protocol identities. Reordering
# or altering requirements changes the workflow source fingerprint.
STAGES: tuple[Stage, ...] = (
    Stage("verify", (), ("bash", "scripts/run_source_first_pipeline.sh", "verify"), ()),
    Stage("calibrate", ("verify",),
          ("bash", "scripts/run_source_first_pipeline.sh", "calibrate"),
          ("results/calibration/proposal_cusum.json",
           "results/calibration/proposal_cusum_independent_audit.json",
           "results/calibration/proposal_closed_loop_audit.json",
           "results/calibration/constant_budget.json")),
    Stage("pilot", ("calibrate",),
          ("bash", "scripts/run_source_first_pipeline.sh", "pilot"),
          ("results/plans/proposal_pilot.jsonl",)),
    Stage("primary", ("pilot",),
          ("bash", "scripts/run_source_first_pipeline.sh", "primary"),
          ("results/plans/proposal.jsonl",)),
    Stage("diagnose", ("primary",),
          (sys.executable, "-m", "drift_aware_bgd", "diagnose-suite",
           "--plan-path", "results/plans/proposal.jsonl",
           "--expected-jobs", "300", "--expected-strata", "75",
           "--output", "results/diagnostics/confirmatory_suite.json"),
          ("results/diagnostics/confirmatory_suite.json",)),
    Stage("aggregate", ("diagnose",),
          (sys.executable, "-m", "drift_aware_bgd", "aggregate",
           "--plan-path", "results/plans/proposal.jsonl",
           "--output", "results/aggregated"),
          ("results/aggregated/all_validated_runs.csv",)),
    Stage("analyze", ("aggregate",),
          (sys.executable, "-m", "drift_aware_bgd", "analyze",
           "--csv", "results/aggregated/all_validated_runs.csv",
           "--output", "results/analysis"),
          ("results/analysis",)),
)
STAGE_INDEX = {s.name: s for s in STAGES}
if len(STAGES) != len(STAGE_INDEX):
    raise RuntimeError("Repeated source-first stage ID")
for i, s in enumerate(STAGES):
    if any(parent not in {x.name for x in STAGES[:i]} for parent in s.parents):
        raise RuntimeError("Research workflow dependency is cyclic or out of order")


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_record(path: Path, root: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required stage artifact missing: {path}")
    if path.is_symlink():
        raise ValueError(f"Symlink artifacts are unsupported: {path}")
    if path.is_file():
        if not path.stat().st_size:
            raise ValueError(f"Stage artifact is empty: {path}")
        return {"kind": "file", "sha256": _hash_file(path),
                "bytes": path.stat().st_size}
    if not path.is_dir():
        raise ValueError(f"Unexpected artifact type: {path}")
    items = []
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink inside artifact tree: {p}")
        if p.is_file():
            items.append([p.relative_to(path).as_posix(), _hash_file(p)])
    if not items:
        raise ValueError(f"Stage artifact directory has no files: {path}")
    blob = json.dumps(items, separators=(",", ":"), sort_keys=True).encode()
    return {"kind": "directory", "sha256": hashlib.sha256(blob).hexdigest(),
            "file_count": len(items)}


def _receipt_path(root: Path, stage_name: str) -> Path:
    return root / "results" / "research_pipeline" / "receipts" / (stage_name + ".json")


def _source_identity() -> str:
    from .provenance import source_fingerprint
    return source_fingerprint()


def _workflow_identity(root: Path) -> str:
    return _hash_file(root / "scripts" / "run_source_first_pipeline.sh")


def _stage_environment(stage: Stage, device: str) -> dict[str, str]:
    if device not in {"cpu", "cuda", "auto"}:
        raise ValueError("Device must be cpu, cuda, or auto")
    env = {"DEVICE": device}
    if stage.name == "pilot":
        env["LIMIT"] = "1"
    if stage.name == "primary":
        env["LIMIT"] = "0"  # Never silently run a subset of 300 jobs.
    return env


def _expected_receipt_contract(root: Path, stage: Stage,
                               *, device: str) -> dict:
    upstream = {}
    for name in stage.parents:
        parent_receipt = _receipt_path(root, name)
        if not parent_receipt.is_file():
            raise FileNotFoundError(
                f"Stage {stage.name} requires a successful {name} receipt")
        # Parent validity is checked separately; pin its exact frozen bytes.
        upstream[name] = _hash_file(parent_receipt)
    runtime = runtime_environment(root)
    return {"schema": "drift-bgd-stage-receipt-v1",
            "stage": stage.name,
            "runtime_environment": runtime,
            "runtime_sha256": environment_sha256(runtime),
            "parents": upstream,
            "source_fingerprint": _source_identity(),
            "pipeline_script_sha256": _workflow_identity(root),
            "argv": list(stage.argv),
            "environment": _stage_environment(stage, device)}


def _validate_frozen_artifacts(root: Path, stage: Stage) -> dict:
    proof = {}
    for name in stage.outputs:
        proof[name] = _artifact_record(root / name, root)
    if stage.name in {"pilot", "primary", "diagnose", "aggregate", "analyze"}:
        from .experiments import read_plan, validate_run
        plan = (root / "results" / "plans" /
                ("proposal_pilot.jsonl" if stage.name == "pilot" else "proposal.jsonl"))
        jobs = read_plan(plan)
        if stage.name == "pilot":
            if not jobs:
                raise ValueError("Pilot plan is empty")
            # Existing pilot runner defaults to LIMIT=1.
            completed = [job for job in jobs if
                         ((root / job.output_dir) / "manifest.json").is_file()]
            if not completed or not all(
                    validate_run(root / job.output_dir)["valid"]
                    for job in completed):
                raise ValueError("Pilot has no fully validated completed job")
        else:
            from .suite_audit import audit_suite
            result = audit_suite(plan,
                required_methods=("none", "proposal_constant",
                                  "proposal_global", "proposal_selective"),
                expected_total_jobs=300, expected_pairing_strata=75,
                check_results=True, output_root=root)
            if not result["complete"]:
                raise ValueError("Confirmatory 300-job matrix not entirely validated")
    if stage.name == "diagnose":
        report=json.loads((root/"results/diagnostics/confirmatory_suite.json").read_text())
        expected_plan=root/"results/plans/proposal.jsonl"
        if (report.get("evaluated_job_count") != 300 or
                report.get("integrity_failures") != 0 or
                report.get("plan_sha256") != _hash_file(expected_plan)):
            raise ValueError("Frozen 300-job stagewise diagnostic evidence is inconsistent")
    if stage.name == "calibrate":
        revision = _source_identity()
        for name in stage.outputs:
            frozen = json.loads((root / name).read_text())
            if ("code_fingerprint" in frozen and
                    frozen["code_fingerprint"] != revision):
                raise ValueError(f"Calibration source fingerprint mismatch: {name}")
    return proof


def validate_receipt(root: Path, name: str, *, device: str) -> dict:
    """Fail closed if code, dependencies, command or artifact bytes changed."""
    if name not in STAGE_INDEX:
        raise ValueError("Unknown research stage")
    stage = STAGE_INDEX[name]
    # Recursively verify dependency proofs, not merely their receipt bytes.
    # Otherwise changing a grandparent artifact could leave a descendant
    # apparently valid when all receipt JSON files stayed unmodified.
    for parent in stage.parents:
        validate_receipt(root, parent, device=device)
    path = _receipt_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(f"No successful receipt for stage {name}")
    receipt = json.loads(path.read_text())
    contract = _expected_receipt_contract(root, stage, device=device)
    if receipt.get("contract") != contract or receipt.get("status") != "passed":
        raise ValueError(f"Stale or incompatible stage receipt: {name}")
    if receipt.get("artifacts") != _validate_frozen_artifacts(root, stage):
        raise ValueError(f"Stage artifacts changed after completion: {name}")
    return receipt


def pipeline_status(root: str | Path, *, device: str = "auto") -> dict:
    """Read-only status: a recorded success must pass every provenance check."""
    root = Path(root).resolve()
    stages = []
    for stage in STAGES:
        if not _receipt_path(root, stage.name).exists():
            stages.append({"stage": stage.name, "state": "not_run",
                           "prerequisites": list(stage.parents)})
            continue
        try:
            validate_receipt(root, stage.name, device=device)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            stages.append({"stage": stage.name, "state": "invalid",
                           "reason": str(exc),
                           "prerequisites": list(stage.parents)})
        else:
            stages.append({"stage": stage.name, "state": "passed",
                           "prerequisites": list(stage.parents)})
    return {"schema": "drift-bgd-pipeline-status-v1",
            "root": str(root), "device": device, "stages": stages}


def run_stage(root: str | Path, name: str, *,
              device: str = "auto", resume_valid: bool = True) -> dict:
    """Execute exactly one explicitly requested stage on available hardware."""
    if name not in STAGE_INDEX:
        raise ValueError("Unknown research stage")
    root = Path(root).resolve()
    stage = STAGE_INDEX[name]
    for parent in stage.parents:
        validate_receipt(root, parent, device=device)
    receipt_path = _receipt_path(root, name)
    if receipt_path.exists():
        if resume_valid:
            return validate_receipt(root, name, device=device)
        raise FileExistsError(f"Refusing to replace successful stage receipt: {name}")
    contract = _expected_receipt_contract(root, stage, device=device)
    process_env = os.environ.copy()
    process_env.update(contract["environment"])
    subprocess.run(stage.argv, cwd=root, env=process_env, check=True)
    artifacts = _validate_frozen_artifacts(root, stage)
    # Do not claim success if source changed during a long experiment.
    if _expected_receipt_contract(root, stage, device=device) != contract:
        raise RuntimeError("Source or upstream stage changed while executing")
    receipt = {"contract": contract, "status": "passed",
               "artifacts": artifacts,
               "completed_at": datetime.now(timezone.utc).isoformat()}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)
               + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(mode="wb", prefix=".stage_", dir=receipt_path.parent,
                                     delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        if receipt_path.exists():
            raise FileExistsError(f"Refusing to overwrite stage receipt: {receipt_path}")
        # Atomic first publication on standard POSIX hosts.
        os.link(tmp, receipt_path)
    finally:
        tmp.unlink(missing_ok=True)
    return validate_receipt(root, name, device=device)
