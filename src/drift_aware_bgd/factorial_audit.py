"""Predeclared exact-factorial audit for RQ1 primary drift experiments.

A generic job-count check (even 300 jobs!) does not establish that every
rate, severity, seed and method was actually included. This source-first
auditor validates every predeclared cell and enforces source/protocol pairing.
No GPU, datasets, training outcomes or hidden evaluator truth are read.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path

from .comparison_protocol import rate_severity_protocol_sha256
from .experiments import read_plan
from .provenance import source_fingerprint


PRIMARY_RATES=(0,50,200,800,3200)
PRIMARY_SEVERITIES=("mild","medium","strong")
PRIMARY_SEEDS=(41,42,43,44,45)
PRIMARY_METHODS=("none","proposal_constant",
                 "proposal_global","proposal_selective")


def inspect_factorial(
    jobs:list, *,
    rates:tuple[int,...]=PRIMARY_RATES,
    severities:tuple[str,...]=PRIMARY_SEVERITIES,
    seeds:tuple[int,...]=PRIMARY_SEEDS,
    methods:tuple[str,...]=PRIMARY_METHODS,
    require_source_original:bool=True,
    require_balanced:bool=True,
) -> dict:
    rates,severities,seeds,methods=(
        tuple(rates),tuple(severities),tuple(seeds),tuple(methods))
    grid={"rates":rates,"severities":severities,
          "seeds":seeds,"methods":methods}
    for name,levels in grid.items():
        if not levels or len(set(levels))!=len(levels):
            raise ValueError(f"Factorial requires distinct nonempty {name} levels")
    if (any(type(x) is not int or x<0 for x in rates+seeds) or
            any(not isinstance(x,str) or not x for x in severities+methods) or
            any(not isinstance(x,bool) for x in
                (require_source_original,require_balanced))):
        raise ValueError("Invalid or unsupported factorial levels/policies")
    if not isinstance(jobs,list) or not jobs:
        raise ValueError("Empty research plan cannot satisfy a factorial")
    expected=set(product(rates,severities,seeds,methods))
    observed={}
    protocols=set()
    source_by_condition={}
    paths=set()
    failures=[]
    for index,cfg in enumerate(jobs):
        cfg.validate()
        if (require_source_original and
                (cfg.bgd.optimizer!="bgd" or cfg.bgd.backend!="original"
                 or cfg.model.source_architecture!="original"
                 or cfg.model.initialization!="legacy_xavier"
                 or cfg.model.hidden_dim!=200
                 or cfg.detector.mode!="proposal_cusum")):
            failures.append(f"Job {index}: wrong original-BGD/proposal protocol")
        if require_balanced and cfg.stream.scenario!="balanced":
            failures.append(f"Job {index}: primary study must use balanced schedules")
        method=(cfg.bgd.optimizer if cfg.bgd.optimizer!="bgd" else
                cfg.diffusion.mode)
        cell=(cfg.stream.transition_steps,cfg.stream.severity,cfg.seed,method)
        if cell not in expected:
            failures.append(f"Job {index}: unexpected factorial cell {cell}")
        if cell in observed:
            failures.append(f"Job {index}: duplicated factorial cell {cell}")
        observed[cell]=index
        absolute=str(Path(cfg.output_dir).resolve())
        if absolute in paths:
            failures.append(f"Job {index}: duplicate output directory")
        paths.add(absolute)
        if (cfg.stream.training_seed!=cfg.seed or
                cfg.stream.transformation_seed!=100000+cfg.seed):
            failures.append(f"Job {index}: missing paired training/transform seeds")
        parent=(cfg.stream.transition_steps,cfg.stream.severity,cfg.seed)
        scientific_input=(cfg.stream.training_seed,
                          cfg.stream.transformation_seed,
                          cfg.stream.name,cfg.stream.scenario,
                          cfg.stream.batch_size,cfg.stream.total_steps)
        if parent in source_by_condition and (
                source_by_condition[parent]!=scientific_input):
            failures.append(
                f"Job {index}: methods in the same factor cell use different streams")
        source_by_condition[parent]=scientific_input
        protocols.add(rate_severity_protocol_sha256(cfg))
    missing=sorted(expected-set(observed))
    if missing:
        failures.append(f"{len(missing)} missing predeclared factorial cells")
    if len(protocols)!=1:
        failures.append("Factorial mixes different normalized model/data/detector protocols")
    if len(jobs)!=len(expected):
        failures.append(
            f"Factorial requires {len(expected)} jobs, got {len(jobs)}")
    by_method=dict(sorted(Counter(cell[3] for cell in observed).items()))
    # JSON object keys are strings. Keep in-memory and on-disk reports
    # identical so --reuse-if-valid can compare full evidence exactly.
    by_rate={str(k):v for k,v in sorted(
        Counter(cell[0] for cell in observed).items())}
    by_severity=dict(sorted(Counter(cell[1] for cell in observed).items()))
    return {
        "schema":"drift-bgd-predeclared-factorial-v1",
        "complete":not failures,
        "expected_jobs":len(expected),
        "observed_jobs":len(jobs),
        "factor_levels":{
            "R_minibatches":list(rates),"severity":list(severities),
            "independent_seeds":list(seeds),"methods":list(methods),
        },
        "require_source_original":require_source_original,
        "require_balanced_schedule":require_balanced,
        "normalized_protocol_sha256":(
            next(iter(protocols)) if len(protocols)==1 else None),
        "unique_protocol_count":len(protocols),
        "observed_by_method":by_method,
        "observed_by_R":by_rate,
        "observed_by_severity":by_severity,
        "missing_cells":[list(x) for x in missing],
        "problems":failures,
        "training_executed":False,
    }


def audit_predeclared_factorial(
    plan_path:str|Path,*,output:str|Path|None=None,**kwargs
) -> dict:
    plan=Path(plan_path).resolve()
    report=inspect_factorial(read_plan(plan),**kwargs)
    report["plan_sha256"]=hashlib.sha256(plan.read_bytes()).hexdigest()
    report["source_fingerprint"]=source_fingerprint()
    if output is not None:
        target=Path(output)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x",encoding="utf-8") as artifact:
            artifact.write(json.dumps(report,sort_keys=True,indent=2,
                                      allow_nan=False)+"\n")
    if not report["complete"]:
        raise ValueError(
            "Predeclared factorial is incomplete or confounded; "
            f"see audit report if supplied: {report['problems'][:4]}")
    return report
