"""Descriptive, seed-matched time-to-adaptation analysis.

Every method must have the same seed set, event sequence, data fingerprint and
frozen evaluator target definition. Kaplan-Meier is descriptive only:
multiple events within a continual learner are statistically dependent.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import csv
import json

from .adaptation_survival import adaptation_survival
from .adaptation_cluster_bootstrap import seed_clustered_adaptation_contrast


GROUP_KEYS=("evaluation_split","comparison_protocol_sha256",
            "code_fingerprint",
            "scenario","severity","dataset","R")


def analyze_adaptation_events(path: str | Path, *, output: str | Path,
                              tau: float | None = None,
                              allow_incomplete: bool = False,
                              paired_control: str | None = None,
                              paired_treatment: str | None = None,
                              bootstrap_samples: int = 2000,
                              bootstrap_seed: int = 17) -> dict:
    if (paired_control is None) != (paired_treatment is None):
        raise ValueError("Specify both a paired control and treatment method")
    if paired_control is not None:
        if tau is None:
            raise ValueError("Paired recovery-time bootstrap needs prespecified --tau")
        if allow_incomplete:
            raise ValueError("Paired bootstrap cannot use --allow-incomplete")

    path=Path(path)
    audit=json.loads((path.parent/"audit.json").read_text())
    bad=audit.get("invalid_or_incomplete_jobs")
    if not isinstance(bad,list):
        raise ValueError("Malformed scientific completeness audit")
    if bad and not allow_incomplete:
        raise ValueError("Incomplete scientific suite: failed seeds cannot be silently excluded")
    with (path.parent/"all_validated_runs.csv").open(newline="") as f:
        runs=list(csv.DictReader(f))
    if not runs or any(r.get("adaptation_status")!="ok" for r in runs):
        raise ValueError("All compared runs require independent adaptation targets")
    if any("adaptation_total_event_count" not in r
           for r in runs):
        raise ValueError("Missing explicit event counts in validated run manifest")
    # Stationary negative controls have zero TRUE change events: their
    # absence from event-level CSV is expected and cannot count as failure.
    relevant_runs=[
        r for r in runs if int(r["adaptation_total_event_count"])>0
    ]
    with path.open(newline="") as f:
        records=list(csv.DictReader(f))
    if not records:
        raise ValueError("No adaptation events available")
    if {r["job_id"] for r in relevant_runs}!={r["job_id"] for r in records}:
        raise ValueError("Missing or foreign adaptation-event run identities")
    if len({r["job_id"] for r in runs})!=len(runs):
        raise ValueError("Duplicate validated-run job identities")
    observed_counts=defaultdict(int)
    for row in records:
        observed_counts[row["job_id"]]+=1
    for run in relevant_runs:
        job_id=run["job_id"]
        try:
            expected_count=int(run["adaptation_total_event_count"])
        except (TypeError,ValueError) as exc:
            raise ValueError("Invalid declared event count for validated run") from exc
        if expected_count<1 or observed_counts[job_id]!=expected_count:
            raise ValueError(
                f"Missing or unexpected adaptation-event rows for run {job_id}: "
                f"expected {expected_count}, found {observed_counts[job_id]}")
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in records:
        if row.get("status")=="missing_target":
            raise ValueError("Incomplete independent adaptation targets: at least one transition has no frozen target")
        group=tuple(row.get(k,"") for k in GROUP_KEYS)
        if not all(group) or not row.get("method") or not row.get("seed"):
            raise ValueError("Missing adaptation study identity")
        grouped[group][row["method"]][row["seed"]].append(row)
    strata=[]
    for group,by_method in sorted(grouped.items()):
        seeds={m:set(rows) for m,rows in by_method.items()}
        shared=set.intersection(*(x for x in seeds.values()))
        if not shared:
            raise ValueError("No common seeds for adaptation methods")
        if not allow_incomplete and any(x!=shared for x in seeds.values()):
            raise ValueError("Unmatched/failed seeds invalidate adaptation comparison")
        for seed in sorted(shared):
            signatures=[]
            hashes=set()
            targets=set()
            for method in sorted(by_method):
                events=by_method[method][seed]
                identifiers=[r["event_index"] for r in events]
                if len(set(identifiers))!=len(identifiers):
                    raise ValueError("Duplicate adaptation transition identity")
                signatures.append({
                    (r["event_index"],r["source_domain"],r["destination_domain"],
                     r["onset"],r["window_end"])
                    for r in events})
                these={r["dataset_fingerprint_sha256"] for r in events}
                if len(these)!=1:
                    raise ValueError("Inconsistent dataset fingerprint within run")
                hashes.update(these)
                targets.update(r.get("adaptation_targets_sha256","") for r in events)
            if len(set(map(frozenset,signatures)))!=1:
                raise ValueError("Unequal transition schedules in matched methods")
            if len(hashes)!=1:
                raise ValueError("Different dataset contents in matched methods")
            if len(targets)!=1 or not all(targets):
                raise ValueError("Matched methods need one frozen evaluator target per seed")
        result={}
        for method,per_seed in sorted(by_method.items()):
            events=[]
            for seed in sorted(shared):
                for row in per_seed[seed]:
                    event={"status":row["status"]}
                    for field in ("confirmation_delay","measured_followup_updates"):
                        raw=row.get(field)
                        if raw not in ("",None,"None"):
                            event[field]=float(raw)
                    events.append(event)
            result[method]=adaptation_survival(
                {"status":"ok","events":events},tau=tau)
        cluster_contrast=(
            seed_clustered_adaptation_contrast(
                by_method,control=paired_control,treatment=paired_treatment,
                tau=tau,bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed)
            if paired_control is not None else None
        )
        strata.append({**dict(zip(GROUP_KEYS,group)),
                       "matched_seeds":sorted(shared),
                       "matched_seed_count":len(shared),
                       "methods":result,
                       "paired_seed_cluster_contrast":cluster_contrast,
                       "excluded_seeds":{m:sorted(x-shared) for m,x in seeds.items()
                                         if x-shared}})
    report={
        "schema":"drift-bgd-matched-event-survival-v1",
        "source":str(path),"num_strata":len(strata),"strata":strata,
        "incomplete_override":bool(allow_incomplete),
        "warning":("Descriptive Kaplan-Meier plus optional paired whole-seed "
                   "bootstrap. Informative censoring is possible; small numbers "
                   "of seeds yield unstable intervals. Neither approach "
                   "establishes multiplicity-adjusted confirmatory significance."),
    }
    out=Path(output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report
