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
import os
import tempfile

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
    """Only inventory real non-symlinked files inside the frozen root.

    This prevents a scientific archive from silently copying credentials or
    mutable data through an absolute path or a symlinked ancestor.
    """
    root=root.resolve(strict=True)
    path=Path(path).absolute()
    try:
        relative=path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Evidence path escapes repository root: {path}") from exc
    if not relative.parts or any(part in ("..", ".") for part in relative.parts):
        raise ValueError("Invalid evidence path")
    current=root
    for part in relative.parts:
        current=current/part
        if current.is_symlink():
            raise ValueError(f"Symlinked evidence path is forbidden: {current}")
    if not path.is_file():
        raise ValueError(f"Evidence is not a regular file: {path}")
    return {"path":relative.as_posix(),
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
    def record(path: Path, label: str) -> None:
        try:
            evidence.append(_record_file(root,path))
        except (OSError,ValueError) as exc:
            blockers.append(f"Invalid or unsafe {label}: {exc}")
    if not plan.is_file():
        blockers.append("Missing frozen source-first proposal plan")
        jobs=[]
        suite=None
    else:
        try:
            jobs=read_plan(plan)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            blockers.append(f"Invalid frozen confirmatory plan: {exc}")
            jobs=[]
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
        record(plan,"frozen plan")
    for name in BASE_ARTIFACTS:
        path=root/name
        if not path.is_file() or path.stat().st_size==0:
            blockers.append(f"Missing frozen artifact {name}")
        else:
            record(path,"base artifact")
    analysis=root/"results"/"analysis"
    analysis_files=(sorted(x for x in analysis.rglob("*") if x.is_file())
                    if analysis.is_dir() else [])
    if not analysis_files:
        blockers.append("Missing nonempty results/analysis publication outcomes")
    for path in analysis_files:
        record(path,"analysis artifact")
    missing_runs=Counter()
    for cfg in jobs:
        run=Path(cfg.output_dir)
        if not run.is_absolute():
            run=root/run
        for name in RUN_ARTIFACTS:
            file=run/name
            if file.is_file() and file.stat().st_size:
                record(file,f"run artifact {name}")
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
    # Prepare and verify everything in a private staging directory. Never
    # present an incomplete destination as a completed scientific handoff.
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_symlink():
        raise FileExistsError("Refusing symlinked bundle destination")
    included=[]
    with tempfile.TemporaryDirectory(
            prefix=".research_bundle_pending_",dir=dest.parent) as temp:
        stage=Path(temp)
        (stage/"evidence.json").write_text(json.dumps(
            inventory,sort_keys=True,indent=2,allow_nan=False)+"\n")
        for file in inventory["evidence"]:
            rel=Path(file["path"])
            if (file["bytes"]>32*1024*1024 or
                    not str(rel).startswith(("results/calibration/",
                         "results/diagnostics/","results/aggregated/",
                         "results/analysis/","results/plans/"))):
                continue
            source=root/rel
            # A file replaced after initial inventory must not silently be
            # copied under its earlier checksum.
            if _record_file(root,source)!=file:
                raise ValueError(f"Research evidence changed during export: {rel}")
            target=stage/"artifacts"/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
            if _sha256_file(target)!=file["sha256"]:
                raise ValueError(f"Copied evidence failed SHA256 verification: {rel}")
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
        (stage/"README.md").write_text("\n".join(readme)+"\n")
        # Recheck all inventoried sources before publication, not merely those
        # small enough to copy into the bundle.
        for file in inventory["evidence"]:
            if _record_file(root,root/file["path"])!=file:
                raise ValueError(
                    f"Research evidence changed during export: {file['path']}")
        if source_fingerprint()!=inventory["source_fingerprint"]:
            raise ValueError("Repository source changed during research bundle export")
        sentinel={
            "schema":"drift-bgd-research-bundle-completion-v1",
            "draft":bool(draft),
            "inventory_sha256":_sha256_file(stage/"evidence.json"),
            "readme_sha256":_sha256_file(stage/"README.md"),
            "copied_paths":included,
            "copied_count":len(included),
        }
        (stage/"COMPLETE.json").write_text(
            json.dumps(sentinel,sort_keys=True,indent=2,allow_nan=False)+"\n")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Bundle was published concurrently: {dest}")
        # The final directory becomes visible only after all content and
        # hashes have passed. Rename is atomic on the same filesystem.
        os.rename(stage,dest)
    return {"bundle":str(dest),
            "draft":draft,"strict_readiness":inventory["strict_readiness"],
            "files_copied":len(included),
            "evidence_records":len(inventory["evidence"]),
            "blockers":inventory["blockers"]}



def validate_research_bundle(output: str | Path) -> dict:
    """Verify that a published bundle has a complete, unchanged local handoff.

    Large checkpoint/trace references remain external: this is deliberately
    NOT a replacement for running the full scientific suite audit.
    """
    root=Path(output)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Missing or symlinked research bundle directory")
    for name in ("COMPLETE.json","evidence.json","README.md"):
        if not (root/name).is_file() or (root/name).is_symlink():
            raise ValueError(f"Incomplete research bundle: {name}")
    stamp=json.loads((root/"COMPLETE.json").read_text())
    if stamp.get("schema")!="drift-bgd-research-bundle-completion-v1":
        raise ValueError("Unknown or incomplete research bundle publication")
    if (stamp.get("inventory_sha256")!=_sha256_file(root/"evidence.json") or
            stamp.get("readme_sha256")!=_sha256_file(root/"README.md")):
        raise ValueError("Research bundle inventory or README content was modified")
    inventory=json.loads((root/"evidence.json").read_text())
    paths=stamp.get("copied_paths")
    if (not isinstance(paths,list) or len(paths)!=len(set(paths)) or
            stamp.get("copied_count")!=len(paths)):
        raise ValueError("Malformed copied evidence listing")
    by_path={row["path"]:row for row in inventory.get("evidence",[])}
    if len(by_path)!=len(inventory.get("evidence",[])):
        raise ValueError("Repeated evidence identity in published inventory")
    artifact_dir=root/"artifacts"
    if artifact_dir.exists():
        if artifact_dir.is_symlink() or not artifact_dir.is_dir():
            raise ValueError("Unsafe copied evidence directory")
        for entry in artifact_dir.rglob("*"):
            if entry.is_symlink():
                raise ValueError("Symlink inside published evidence bundle")
        observed={
            entry.relative_to(artifact_dir).as_posix()
            for entry in artifact_dir.rglob("*") if entry.is_file()
        }
    else:
        observed=set()
    if observed!=set(paths):
        raise ValueError("Published evidence contains missing or undeclared copied files")
    for rel in paths:
        if not isinstance(rel,str) or rel not in by_path:
            raise ValueError("Unexpected copied evidence path")
        expected=by_path[rel]
        target=root/"artifacts"/rel
        # The internal record helper also rejects symlinked ancestors and
        # out-of-bundle paths; copied content must match frozen source SHA.
        copied=_record_file(root,target)
        if (copied["sha256"]!=expected["sha256"] or
                copied["bytes"]!=expected["bytes"]):
            raise ValueError(f"Copied research artifact hash mismatch: {rel}")
    if (not isinstance(stamp.get("draft"),bool) or
            not isinstance(inventory.get("strict_readiness"),bool) or
            (not stamp["draft"] and not inventory["strict_readiness"])):
        raise ValueError("Strict publication contradicts frozen evidence readiness")
    return {
        "status":"verified_local_bundle_contents",
        "draft":stamp["draft"],
        "strict_readiness":inventory["strict_readiness"],
        "verified_copied_artifacts":len(paths),
        "evidence_records":len(by_path),
        "note":("External run traces/checkpoints are referenced by SHA256 and "
                "must be revalidated at source before scientific reuse."),
    }
