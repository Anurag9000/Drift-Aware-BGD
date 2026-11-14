"""Reproducible research evidence inventory and analysis-archive handoff.

Never silently call a partial suite a completed paper experiment. Draft
bundles are explicitly labeled; strict bundles require the full original
300-job source-first pipeline, calibration and valid stage receipts.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from .experiments import read_plan
from .suite_audit import audit_suite
from .provenance import source_fingerprint
from .research_pipeline import pipeline_status


REQUIRED_METHODS=("none","proposal_constant","proposal_global",
                  "proposal_selective")
BASE_ARTIFACTS=(
    "results/calibration/proposal_cusum.json",
    "results/calibration/proposal_cusum_independent_audit.json",
    "results/calibration/proposal_closed_loop_audit.json",
    "results/calibration/constant_budget.json",
    "results/diagnostics/confirmatory_suite.json",
    "results/aggregated/all_validated_runs.csv",
    "results/aggregated/adaptation_events.csv",
    "results/aggregated/audit.json",
)
RUN_ARTIFACTS=("manifest.json","summary.json","prequential.jsonl",
               "environment_truth.jsonl","evaluations.jsonl",
               "training_checkpoint.pt")


def _sha256_file(path: Path) -> str:
    hasher=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(8*1024*1024),b""):
            hasher.update(data)
    return hasher.hexdigest()


def _record_file(root: Path,path: Path) -> dict:
    return {"path":str(path.relative_to(root)),
            "sha256":_sha256_file(path),
            "bytes":path.stat().st_size}


def research_bundle_inventory(root: str | Path=".",
                              plan_path: str | Path="results/plans/proposal.jsonl",
                              *, strict: bool=True) -> dict:
    root=Path(root).resolve()
    plan=Path(plan_path)
    if not plan.is_absolute():
        plan=root/plan
    blockers=[]
    evidence=[]
    if not plan.is_file():
        blockers.append("Missing frozen source-first proposal plan")
        jobs=[]
        suite=None
    else:
        jobs=read_plan(plan)
        if len(jobs)!=300:
            blockers.append(
                f"Frozen confirmatory plan has {len(jobs)} jobs, expected exactly 300")
        try:
            suite=audit_suite(plan,required_methods=REQUIRED_METHODS,
                check_results=True,expected_total_jobs=300,
                expected_pairing_strata=75,output_root=root)
        except (ValueError,OSError,KeyError) as exc:
            suite={"complete":False,"error":str(exc)}
        if not suite.get("complete"):
            blockers.append("Confirmatory 300-job matrix incomplete or invalid")
        evidence.append(_record_file(root,plan))
    for name in BASE_ARTIFACTS:
        path=root/name
        if not path.is_file() or path.stat().st_size==0:
            blockers.append(f"Missing frozen artifact {name}")
        else:
            evidence.append(_record_file(root,path))
    analysis=root/"results"/"analysis"
    analysis_files=(sorted(x for x in analysis.rglob("*") if x.is_file())
                    if analysis.is_dir() else [])
    if not analysis_files:
        blockers.append("Missing nonempty results/analysis publication outcomes")
    for path in analysis_files:
        evidence.append(_record_file(root,path))
    missing_runs=Counter()
    for cfg in jobs:
        run=Path(cfg.output_dir)
        if not run.is_absolute():
            run=root/run
        for name in RUN_ARTIFACTS:
            file=run/name
            if file.is_file() and file.stat().st_size:
                evidence.append(_record_file(root,file))
            else:
                missing_runs[name]+=1
    for name,count in sorted(missing_runs.items()):
        blockers.append(f"{count} planned runs missing {name}")
    # The stage receipt contract records the original explicit device.
    # Do not inspect CUDA stage receipts as an unrelated "auto" workflow.
    verify_receipt=root/"results/research_pipeline/receipts/verify.json"
    stage_device="auto"
    if verify_receipt.is_file():
        try:
            stage_device=json.loads(verify_receipt.read_text())[
                "contract"]["environment"]["DEVICE"]
        except (ValueError,KeyError,TypeError):
            blockers.append("Could not identify frozen pipeline execution device")
    stage_status=pipeline_status(root,device=stage_device)
    unpassed=[item["stage"] for item in stage_status["stages"]
              if item["state"]!="passed"]
    if unpassed:
        blockers.append("Research pipeline stages not verified: " +
                        ", ".join(unpassed))
    manifest={
        "schema":"drift-bgd-research-evidence-inventory-v1",
        "created_at":datetime.now(timezone.utc).isoformat(),
        "source_fingerprint":source_fingerprint(),
        "repo_root":str(root),
        "plan":str(plan),
        "expected_jobs":300,
        "planned_jobs":len(jobs),
        "required_methods":list(REQUIRED_METHODS),
        "full_suite_audit":suite,
        "stage_status":stage_status,
        "evidence":sorted(evidence,key=lambda x:x["path"]),
        "missing_artifacts":dict(sorted(missing_runs.items())),
        "blockers":blockers,
        "strict_readiness":not blockers,
        "publication_caveat":(
            "Complete evidence inventory is not a novelty review, publication "
            "decision, or claim of statistically significant effects"),
    }
    if strict and blockers:
        raise ValueError("Cannot freeze incomplete confirmatory evidence bundle: " +
                         "; ".join(blockers[:8]))
    return manifest


def export_research_bundle(root: str | Path, plan_path: str | Path,
                           output: str | Path, *,
                           draft: bool=False) -> dict:
    """Publish create-only inventory and small analytic artifacts.

    Checkpoints/traces remain external, with full hashes and paths in
    evidence.json. This avoids duplicating many gigabytes of raw results.
    """
    root=Path(root).resolve()
    inventory=research_bundle_inventory(root,plan_path,strict=not draft)
    dest=Path(output)
    if not dest.is_absolute():
        dest=root/dest
    if dest.exists():
        raise FileExistsError(f"Evidence bundle destination already exists: {dest}")
    dest.mkdir(parents=True)
    (dest/"evidence.json").write_text(json.dumps(
        inventory,sort_keys=True,indent=2,allow_nan=False)+"\n")
    included=[]
    for file in inventory["evidence"]:
        rel=Path(file["path"])
        # Bundle only small, source-of-truth analysis/config/proof files.
        if (file["bytes"]>32*1024*1024 or
                not str(rel).startswith(("results/calibration/",
                     "results/diagnostics/","results/aggregated/",
                     "results/analysis/","results/plans/"))):
            continue
        target=dest/"artifacts"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/rel,target)
        if _sha256_file(target)!=file["sha256"]:
            raise ValueError("Copied evidence bytes failed SHA256 verification")
        included.append(str(rel))
    readme=[
        "# Drift-Aware-BGD research evidence bundle",
        "",
        "Status: "+("DRAFT — incomplete sources" if draft
                    else "COMPLETE SOURCE EVIDENCE INVENTORY"),
        "",
        "The JSON records original artifact SHA256 hashes and the full",
        "source-first stage ledger. Large traces and checkpoints are",
        "referenced externally rather than copied into this folder.",
        "",
        "A full evidence inventory does not guarantee novelty, reproducibility",
        "on different hardware or scientific publication acceptance.",
        "",
        "Missing gates:",
        *["- "+blocker for blocker in inventory["blockers"]],
    ]
    (dest/"README.md").write_text("\n".join(readme)+"\n")
    return {"bundle":str(dest),
            "draft":draft,"strict_readiness":inventory["strict_readiness"],
            "files_copied":len(included),
            "evidence_records":len(inventory["evidence"]),
            "blockers":inventory["blockers"]}
