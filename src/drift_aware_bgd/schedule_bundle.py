"""Freeze complete, evaluator-only research schedules before GPU execution.

The original planner validates schedule endpoints and total source exposures.
This implementation hashes EVERY scheduled minibatch and its independently
generated nominal drift truth, with method/seed pairings verified separately.
It does not expose any of this evaluator-only information to learners.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from .drift_truth import DriftTruth
from .experiments import read_plan
from .provenance import source_fingerprint
from .schedule import make_schedule
from .plan_preflight import inspect_job
from .comparison_protocol import comparison_protocol_sha256


def _canonical(value: object) -> bytes:
    return json.dumps(value,sort_keys=True,separators=(",",":"),
                      allow_nan=False).encode("utf-8")


def _schedule_design(stream_cfg) -> dict:
    """Complete source schedule setting, excluding only stochastic draw seeds.

    Both sampling seeds affect realized examples/transform permutations, NOT
    the nominal per-step mixture, held-out evaluation schedule or true rate.
    Stochastic provenance remains fixed independently in the run plan.
    """
    design=asdict(stream_cfg)
    design.pop("training_seed")
    design.pop("transformation_seed")
    return design


def _schedule_design_sha(design: dict) -> str:
    return hashlib.sha256(_canonical(design)).hexdigest()


def inspect_full_schedule(stream_cfg) -> dict:
    """Compute a streaming hash of the FULL nominal trajectory, not samples."""
    stream_cfg.validate()
    schedule=make_schedule(stream_cfg)
    truth=DriftTruth(stream_cfg,schedule)
    sha=hashlib.sha256()
    sha.update(b"drift-bgd-full-nominal-environment-v1\x00")
    measurements=set()
    rates=[]
    transitions=0
    stable=0
    transition_examples=0
    counts=[0]*stream_cfg.num_domains
    expected_exposure=schedule.exposure_counts()
    for index,step in enumerate(schedule):
        rate=truth.at(index)
        if (not math.isfinite(rate.rate) or rate.rate<0 or
                not isinstance(rate.measure,str) or not rate.measure):
            raise ValueError("Invalid evaluator-only nominal drift rate")
        if step.phase=="transition":
            transitions+=1
            transition_examples+=stream_cfg.batch_size
        elif step.phase=="hold":
            stable+=1
        else:
            raise ValueError("Unexpected environment schedule phase")
        if stream_cfg.scenario=="paper_profile":
            # Historical multinomial sampling has *expected*, not realized,
            # domain counts. Its StepPlan uses dominant source only for
            # visualization, and MUST NOT replace true mixture exposures.
            if rate.domain_probabilities is None:
                raise ValueError("Historical sampler has no nominal mixture")
            for domain,probability in enumerate(rate.domain_probabilities):
                counts[domain]+=stream_cfg.batch_size*probability
        else:
            counts[step.from_domain]+=step.from_count
            counts[step.to_domain]+=step.to_count
        measurements.add(rate.measure)
        rates.append(rate.rate)
        detail={
            "step":index+1,
            "phase":step.phase,
            "from_domain":step.from_domain,
            "to_domain":step.to_domain,
            "from_count":step.from_count,
            "to_count":step.to_count,
            "mixture_weight":step.weight,
            "transition_index":step.transition_index,
            "nominal_true_rate":rate.rate,
            "rate_measure":rate.measure,
            "source_probabilities":rate.domain_probabilities,
            "continuous_rotation_degrees":rate.rotation_degrees,
            "gaussian_joint_xy_tv":rate.population_joint_tv,
            "gaussian_population_measure":rate.population_truth_measure,
        }
        row=_canonical(detail)
        sha.update(len(row).to_bytes(4,"little"))
        sha.update(row)
    if len(measurements)!=1:
        raise ValueError("Mixed nominal rate units in one scheduled run")
    if (len(schedule)!=stream_cfg.total_steps or
            len(counts)!=len(expected_exposure) or
            any(not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-3)
                for a,b in zip(counts,expected_exposure))):
        raise ValueError("Full schedule source exposures disagree with planner")
    if stable+transitions!=len(schedule):
        raise ValueError("Nominal hold/transition conservation failed")
    if not math.isclose(sum(counts),len(schedule)*stream_cfg.batch_size,
                        rel_tol=1e-12,abs_tol=1e-3):
        raise ValueError("Nominal source example exposures do not conserve total")
    return {
        "schema":"drift-bgd-nominal-schedule-v1",
        "design":_schedule_design(stream_cfg),
        "schedule_design_sha256":_schedule_design_sha(
            _schedule_design(stream_cfg)),
        "full_trajectory_sha256":sha.hexdigest(),
        "nominal_rate_measure":next(iter(measurements)),
        "total_steps":len(schedule),
        "hold_steps":stable,
        "transition_steps":transitions,
        "transition_example_draws":transition_examples,
        "source_exposure_counts":counts,
        "event_boundaries":schedule.transitions(),
        "max_true_rate":max(rates),
        "mean_true_rate":sum(rates)/len(rates),
        "sum_nominal_rate":sum(rates),
    }


def _bundle(plan_path: str|Path, *, expected_jobs:int|None) -> dict:
    plan=Path(plan_path).resolve()
    jobs=read_plan(plan)
    if not jobs:
        raise ValueError("Cannot freeze an empty research schedule")
    if expected_jobs is not None and (
            isinstance(expected_jobs,bool) or
            not isinstance(expected_jobs,int) or expected_jobs<1 or
            expected_jobs!=len(jobs)):
        raise ValueError("Schedule receipt expected job count differs from frozen plan")
    unique={}
    groups=defaultdict(list)
    schedule_by_stratum=defaultdict(set)
    for index,job in enumerate(jobs):
        job.validate()
        design=_schedule_design(job.stream)
        key=_schedule_design_sha(design)
        if key not in unique:
            # inspect_job independently checks exposure/evaluation
            # boundaries once per unique nominal schedule. Repeating it
            # for hundreds of paired methods would add avoidable cost.
            basic=inspect_job(job)
            unique[key]=inspect_full_schedule(job.stream)
            if (unique[key]["total_steps"]!=basic["total_steps"] or
                    unique[key]["nominal_rate_measure"]!=basic["nominal_rate_measure"]):
                raise ValueError("Full schedule disagrees with independent preflight")
        groups[key].append(index)
        # A stochastic seed + scenario/rate/severity stratum must have
        # one trajectory for all experimental algorithm treatments.
        # Compare within the fully specified scientific comparator
        # protocol; avoid falsely grouping different rotation angles,
        # Gaussian shift magnitudes, corruption types or fixed holds.
        pairing_key=(comparison_protocol_sha256(job),
                     job.seed,job.stream.transition_steps)
        schedule_by_stratum[pairing_key].add(key)
    if any(len(k)>1 for k in schedule_by_stratum.values()):
        raise ValueError(
            "Paired method/seed/rate/severity strata have incompatible schedules")
    groups_payload=[]
    for key,record in sorted(unique.items()):
        groups_payload.append({
            "schedule_design_sha256":key,
            "plan_job_indices":groups[key],
            "schedule":record,
        })
    return {
        "schema":"drift-bgd-frozen-schedule-bundle-v1",
        "plan_path":str(plan),
        "plan_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
        "code_fingerprint":source_fingerprint(),
        "job_count":len(jobs),
        "unique_schedule_count":len(groups_payload),
        "groups":groups_payload,
        "training_executed":False,
        "environment_metadata_is_evaluator_only":True,
    }


def freeze_schedule_bundle(
    plan_path: str|Path, *, output: str|Path,
    expected_jobs:int|None=None,
) -> dict:
    report=_bundle(plan_path,expected_jobs=expected_jobs)
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(report,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return report


def verify_schedule_bundle(
    plan_path: str|Path,receipt_path: str|Path, *,
    expected_jobs:int|None=None,
) -> dict:
    path=Path(receipt_path)
    original=path.read_bytes()
    recorded=json.loads(original)
    expected=_bundle(plan_path,expected_jobs=expected_jobs)
    if recorded!=expected:
        raise ValueError(
            "Frozen per-step nominal schedules, pairing or source/plan evidence changed")
    return {
        "valid":True,
        "schedule_receipt_sha256":hashlib.sha256(original).hexdigest(),
        "plan_sha256":expected["plan_sha256"],
        "job_count":expected["job_count"],
        "unique_schedule_count":expected["unique_schedule_count"],
        "source_fingerprint":expected["code_fingerprint"],
    }
