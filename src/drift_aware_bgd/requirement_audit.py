"""Conservative, executable requirement-to-implementation/test traceability.

This module answers what source files and tests can be linked to each
of the 181 recorded roadmap requirements. It deliberately NEVER calls
a path/commit mapping a passing test or an implemented research result.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import json
import re


EXPECTED_TASK_COUNT=181
ALLOWED_STATES={
    "needs_audit","coded_unverified","full_checkout_verified",
    "reference_parity_verified","hardware_verified","not_applicable",
}


def _records(path:Path, key:str) -> list:
    payload=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload,dict) or not isinstance(payload.get(key),list):
        raise ValueError(f"Malformed requirements JSON: {path}")
    return payload[key]


def audit_requirement_coverage(
    root: str|Path, *, roadmap_path: str="research/implementation_tasks.json",
    mapping_path: str="research/requirement_traceability.json",
) -> dict:
    root=Path(root).resolve()
    roadmap=_records(root/roadmap_path,"tasks")
    mapped=_records(root/mapping_path,"tasks")
    problems=[]
    if len(roadmap)!=EXPECTED_TASK_COUNT:
        problems.append(f"Roadmap requires {EXPECTED_TASK_COUNT} tasks")
    if len(mapped)!=len(roadmap):
        problems.append("Traceability and roadmap have different task counts")
    by_id={}
    for row in roadmap:
        identifier=row.get("id")
        if type(identifier) is not int or identifier<1 or identifier in by_id:
            problems.append("Roadmap has duplicated or invalid requirement ID")
            continue
        by_id[identifier]=row
        if row.get("status") not in ALLOWED_STATES:
            problems.append(f"Unrecognized task status for {identifier}")
        if row["status"]=="coded_unverified" and not re.fullmatch(
                r"[0-9a-f]{40}",str(row.get("commit",""))):
            problems.append(f"Coded requirement {identifier} lacks 40-hex source commit")
    if set(by_id)!=set(range(1,EXPECTED_TASK_COUNT+1)):
        problems.append("Roadmap requirement IDs are not exactly 1 through 181")

    seen=set()
    missing_files=[]
    gaps=[]
    mapped_count=0
    mapped_tests=0
    mapped_source=0
    mapped_docs=0
    by_phase=defaultdict(lambda:Counter())
    for row in mapped:
        identifier=row.get("id")
        if type(identifier) is not int or identifier in seen:
            problems.append("Traceability repeats an invalid task ID")
            continue
        seen.add(identifier)
        expected=by_id.get(identifier)
        if expected is None:
            problems.append(f"Unrecognized traceability task {identifier}")
            continue
        if any(row.get(k)!=expected.get(k) for k in ("title","phase")):
            problems.append(f"Task {identifier} title or phase disagrees with roadmap")
        if (row.get("tracker_status")!=expected.get("status") or
                row.get("source_commit")!=expected.get("commit")):
            problems.append(f"Task {identifier} status/source commit differs from roadmap")
        kinds={
            "source_files":("src/","scripts/","configs/"),
            "test_files":("tests/",),
            "documentation_files":("docs/","research/","README.md"),
        }
        counts={}
        for kind,prefixes in kinds.items():
            entries=row.get(kind)
            if (not isinstance(entries,list) or
                    any(not isinstance(p,str) for p in entries) or
                    len(set(entries))!=len(entries)):
                problems.append(f"Task {identifier}: malformed {kind} list")
                entries=[]
            for path in entries:
                normalized=Path(path)
                if (normalized.is_absolute() or
                        ".." in normalized.parts or
                        not path.startswith(prefixes)):
                    problems.append(f"Task {identifier}: unsafe or misclassified {kind} path")
                    continue
                resolved=(root/normalized).resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    missing_files.append({"task_id":identifier,"path":path,
                                          "kind":kind})
            counts[kind]=len(entries)
        has_source=bool(counts["source_files"])
        has_test=bool(counts["test_files"])
        has_docs=bool(counts["documentation_files"])
        if has_source: mapped_source+=1
        if has_test: mapped_tests+=1
        if has_docs: mapped_docs+=1
        if has_source and has_test: mapped_count+=1
        if expected["status"]!="not_applicable" and (
                not has_source or not has_test or not has_docs):
            gaps.append({
                "task_id":identifier,"status":expected["status"],
                "missing_source_mapping":not has_source,
                "missing_test_mapping":not has_test,
                "missing_documentation_mapping":not has_docs,
            })
        phase=by_phase[expected["phase"]]
        phase[expected["status"]]+=1
        if has_source and has_test: phase["has_source_and_test_mapping"]+=1
    if seen!=set(by_id):
        problems.append("Traceability requirement IDs do not cover exact roadmap")
    return {
        "schema":"drift-bgd-requirement-coverage-audit-v1",
        "structurally_valid":not problems and not missing_files,
        "all_requirement_coverage_complete":not problems and
            not missing_files and not gaps and all(
                row.get("status") not in {"needs_audit","coded_unverified"}
                for row in roadmap),
        "roadmap_task_count":len(roadmap),
        "traceability_task_count":len(mapped),
        "tracker_status_counts":dict(sorted(
            Counter(row.get("status") for row in roadmap).items())),
        "mapped_source_requirements":mapped_source,
        "mapped_test_requirements":mapped_tests,
        "mapped_documentation_requirements":mapped_docs,
        "mapped_both_source_and_test":mapped_count,
        "mapping_gap_count":len(gaps),
        "mapping_gaps":gaps,
        "missing_path_count":len(missing_files),
        "missing_paths":missing_files,
        "structural_problems":problems,
        "phase_counts":{str(phase):dict(values)
                        for phase,values in sorted(by_phase.items())},
        "test_execution_verified":False,
        "research_hardware_execution_verified":False,
        "interpretation":(
            "A source/test/document mapping is a structural candidate, "
            "NOT proof of passing tests, author parity, complete "
            "implementation or hardware results."),
    }


def export_requirement_coverage(
    root:str|Path,output:str|Path,*,strict:bool=False,
    reuse_if_valid:bool=False,
) -> dict:
    report=audit_requirement_coverage(root)
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if not reuse_if_valid or json.loads(
                target.read_text(encoding="utf-8"))!=report:
            raise FileExistsError(
                "Existing requirement audit is stale or changed; refuse overwrite")
    else:
        with target.open("x",encoding="utf-8") as handle:
            handle.write(json.dumps(report,sort_keys=True,indent=2,
                                    allow_nan=False)+"\n")
    if not report["structurally_valid"]:
        raise ValueError("Requirement traceability has inconsistent or nonexistent evidence")
    if strict and not report["all_requirement_coverage_complete"]:
        raise ValueError("Unresolved mapping, code, tests or verification in roadmap")
    return report
