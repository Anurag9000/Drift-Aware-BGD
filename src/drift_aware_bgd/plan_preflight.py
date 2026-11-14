"""Hardware-free scientific plan preflight: no data download or model training."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .config import RunConfig
from .experiments import read_plan
from .schedule import make_schedule
from .evaluation_schedule import required_evaluation_steps
from .drift_truth import DriftTruth
from .resource_preflight import static_resource_estimate


def _sha(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def inspect_job(cfg: RunConfig) -> dict:
    """Verify schedule/evaluation invariants without exposing source truth to learner."""
    cfg.validate()
    s=make_schedule(cfg.stream)
    T=cfg.stream.total_steps
    B=cfg.stream.batch_size
    J=cfg.stream.num_domains
    if len(s)!=T:
        raise ValueError("Plan schedule length mismatch")
    counts=s.exposure_counts()
    if len(counts)!=J or abs(sum(counts)-T*B)>1e-5:
        raise ValueError("Plan source exposure mismatch")
    if any(x<0 for x in counts):
        raise ValueError("Negative source exposure")
    balanced=all(abs(x-(T*B/J))<=1e-6 for x in counts)
    if cfg.stream.scenario=="balanced" and not balanced:
        raise ValueError("Balanced schedule failed exact exposure invariant")
    events=s.transitions()
    if any(not 0<=int(e["start"])<=int(e["end"])<=T or
           not 0<=int(e["from_domain"])<J or
           not 0<=int(e["to_domain"])<J
           for e in events):
        raise ValueError("Invalid environmental transition annotation")
    refs,checkpoints=required_evaluation_steps(
        s,num_domains=J,interval=cfg.evaluation_interval)
    if not {0,T}.issubset(checkpoints) or any(
            r not in checkpoints for r in refs if r is not None):
        raise ValueError("Incomplete required evaluator checkpoint schedule")
    truth=DriftTruth(cfg.stream,s)
    inspect_indices=sorted({0,T-1,*(
        min(T-1,int(e["start"])) for e in events)})
    measures={truth.at(i).measure for i in inspect_indices}
    if len(measures)!=1:
        raise ValueError("Mixed dimensional drift-rate units inside one run")
    schedule_identity=_sha({
        "schema":"drift-bgd-schedule-preflight-v1",
        "config":asdict(cfg.stream),
        "events":events,
        "source_exposure":counts,
        "evaluation_checkpoints":sorted(checkpoints),
    })
    return {
        "config_digest":cfg.digest(),
        "scientific_source":cfg.stream.name,
        "scenario":cfg.stream.scenario,
        "method":(cfg.diffusion.mode if cfg.bgd.optimizer=="bgd"
                  else cfg.bgd.optimizer),
        "seed":cfg.seed,
        "output_dir":cfg.output_dir,
        "total_steps":T,
        "total_examples":T*B,
        "num_domains":J,
        "scheduled_exposure_counts":counts,
        "exactly_exposure_balanced":balanced,
        "transition_events":len(events),
        "evaluation_checkpoints":len(checkpoints),
        "first_acquisition_checkpoints":refs,
        "nominal_rate_measure":next(iter(measures)),
        "schedule_identity":schedule_identity,
        "required_training_mc_samples":T*cfg.bgd.mc_samples,
        "required_prequential_prediction_mc_samples":T*cfg.bgd.prediction_samples,
        "static_resources":static_resource_estimate(cfg),
    }


def preflight_plan(path: str | Path, *,
                   expected_jobs: int | None=None) -> dict:
    """Inspect all planned jobs without executing any experiments."""
    path=Path(path)
    jobs=read_plan(path)
    if not jobs:
        raise ValueError("Empty experiment plan")
    if expected_jobs is not None and (isinstance(expected_jobs,bool) or
            not isinstance(expected_jobs,int) or expected_jobs<1):
        raise ValueError("Expected job count must be a positive integer")
    summaries=[]
    outputs=set()
    for job in jobs:
        if str(Path(job.output_dir).resolve()) in outputs:
            raise ValueError("Two jobs claim the same output directory")
        outputs.add(str(Path(job.output_dir).resolve()))
        summaries.append(inspect_job(job))
    if expected_jobs is not None and len(jobs)!=expected_jobs:
        raise ValueError(f"Expected {expected_jobs} jobs, observed {len(jobs)}")
    return {
        "schema":"drift-bgd-preflight-v1",
        "plan":str(path),
        "plan_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "job_count":len(jobs),
        "scenario_counts":dict(sorted(Counter(
            row["scenario"] for row in summaries).items())),
        "dataset_counts":dict(sorted(Counter(
            row["scientific_source"] for row in summaries).items())),
        "method_counts":dict(sorted(Counter(
            row["method"] for row in summaries).items())),
        "jobs":summaries,
        "hardware_execution":False,
        "meaning":"Declarative schedule validation, not empirical model validation",
    }
