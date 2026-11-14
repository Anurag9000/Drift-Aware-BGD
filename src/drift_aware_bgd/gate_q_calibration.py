"""Validation-only matched injected-Q calibration across VG-BGD gate variants.

This module explicitly separates gate *allocation* from cumulative process
variance amount. It neither tunes on confirmatory test runs nor changes the
original proposal-selective update formula.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from .config import RunConfig
from .experiments import validate_run
from .provenance import source_fingerprint
from .seed_splits import assert_reserved_seed_separation


GATE_METHODS=(
    "proposal_global","proposal_gate_power","proposal_gate_inverse",
    "proposal_gate_threshold","proposal_gate_tensorwise",
)
DEFAULT_STRENGTHS=(.00025,.0005,.001,.002,.004)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable(obj) -> str:
    return hashlib.sha256(json.dumps(obj,sort_keys=True,
        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def _paired_identity(cfg: RunConfig) -> str:
    """Remove ONLY the intervention mode/strength and output path."""
    obj=cfg.as_dict()
    obj.pop("output_dir")
    obj["diffusion"].pop("mode")
    obj["diffusion"].pop("strength")
    return _stable(obj)


def _population_protocol(cfg: RunConfig) -> str:
    """Non-seed design identity for independent-fit versus audit comparison."""
    obj=cfg.as_dict()
    obj.pop("output_dir")
    obj.pop("seed")
    obj["stream"].pop("training_seed")
    obj["stream"].pop("transformation_seed")
    obj["diffusion"].pop("mode")
    obj["diffusion"].pop("strength")
    for name in ("matched_q_calibration_sha256","matched_q_audit_sha256",
                 "matched_q_calibration_path","matched_q_audit_path"):
        obj["diffusion"].pop(name,None)
    return _stable(obj)


def _read_source(path: str | Path, *, role: str) -> dict:
    root=Path(path)
    result=validate_run(root)
    if not result.get("valid") or not result.get("source_code_matches_current"):
        raise ValueError(f"Gate-Q run is not source-matched validated: {root}")
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    if (cfg.bgd.optimizer!="bgd" or cfg.bgd.backend!="original" or
            cfg.model.source_architecture!="original" or
            cfg.detector.mode!="proposal_cusum" or not cfg.detector.enabled or
            cfg.stream.scenario!="balanced"):
        raise ValueError("Gate budget requires original BGD with balanced frozen CUSUM")
    if manifest.get("evaluation_split")!="validation":
        raise ValueError("Cannot match injected process variance using test evidence")
    assert_reserved_seed_separation(cfg.seed,cfg.stream.training_seed,role=role)
    if (cfg.stream.training_seed!=cfg.seed or
            cfg.stream.transformation_seed!=100000+cfg.seed):
        raise ValueError("Gate-Q source seeds must match the predeclared protocol")
    trace=root/"prequential.jsonl"
    rows=[json.loads(line) for line in trace.read_text().splitlines()
          if line.strip()]
    if len(rows)!=cfg.stream.total_steps:
        raise ValueError("Incomplete injected-process-variance trace")
    q=[]
    for row in rows:
        value=row.get("added_variance_mean")
        if isinstance(value,bool) or not isinstance(value,(int,float)) or (
                not math.isfinite(value)) or value<0:
            raise ValueError("Missing/nonfinite/negative process variance observation")
        q.append(float(value))
    if cfg.diffusion.mode not in {"proposal_selective",*GATE_METHODS}:
        raise ValueError("Unsupported gate intervention in injected-Q source")
    from .variance_audit import variance_accounting
    summary=json.loads((root/"summary.json").read_text())
    environment=[json.loads(line) for line in
        (root/"environment_truth.jsonl").read_text().splitlines() if line.strip()]
    variance_proof=variance_accounting(rows,environment,
        parameters=int(summary["parameters"]),
        optimizer_cumulative_q=summary["posterior"]["cumulative_diffusion"],
        mode=cfg.diffusion.mode)
    if not variance_proof["cumulative_accounting_passed"]:
        raise ValueError("Gate-Q source trace does not match optimizer variance counter")
    return {
        "path":str(root),"seed":cfg.seed,
        "mode":cfg.diffusion.mode,
        "strength":float(cfg.diffusion.strength),
        "paired_identity":_paired_identity(cfg),
        "population_protocol":_population_protocol(cfg),
        "dataset_fingerprints":manifest["dataset_fingerprints"],
        "trace_sha256":_sha(trace),
        "manifest_sha256":_sha(root/"manifest.json"),
        "run_digest":cfg.digest(),
        "source_fingerprint":manifest["code_fingerprint"],
        "total_steps":len(q),
        "cumulative_mean_q":sum(q),
        "mean_q":sum(q)/len(q),
    }


def _read_collection(paths: list[str],*,role: str) -> list[dict]:
    if not paths or len(set(str(Path(p).resolve()) for p in paths))!=len(paths):
        raise ValueError("Empty or repeated gate-budget source paths")
    return [_read_source(x,role=role) for x in paths]


def _match_cells(
    references: list[dict],candidates: list[dict], *,
    methods: tuple[str,...],strengths: tuple[float,...],
    minimum_seeds: int,minimum_steps: int
) -> dict:
    if not references or len({x["seed"] for x in references})!=len(references):
        raise ValueError("Gate budget requires one reference per seed")
    if any(x["mode"]!="proposal_selective" for x in references):
        raise ValueError("Gate budget reference must use frozen proposal_selective")
    if len({x["strength"] for x in references})!=1:
        raise ValueError("Gate budget references must use one frozen selective strength")
    reference={x["seed"]:x for x in references}
    if len(reference)<minimum_seeds or sum(x["total_steps"] for x in references)<minimum_steps:
        raise ValueError("Gate budget has insufficient independent source evidence")
    if len({x["source_fingerprint"] for x in references+candidates})!=1:
        raise ValueError("Gate budget mixes source revisions")
    if len({x["population_protocol"] for x in references+candidates})!=1:
        raise ValueError("Gate budget mixes model/detector/environment protocols")
    rows=defaultdict(dict)
    for x in candidates:
        slot=(x["mode"],x["strength"])
        seed=x["seed"]
        if slot not in {(m,float(s)) for m in methods for s in strengths}:
            raise ValueError("Unregistered gate mode or candidate strength")
        if seed not in reference:
            raise ValueError("Candidate gate lacks paired reference seed")
        if seed in rows[slot]:
            raise ValueError("Duplicate gate-budget candidate/seed")
        parent=reference[seed]
        if (parent["paired_identity"]!=x["paired_identity"] or
                parent["dataset_fingerprints"]!=x["dataset_fingerprints"] or
                parent["total_steps"]!=x["total_steps"]):
            raise ValueError("Gate budget candidate changed paired model/data/evaluation protocol")
        rows[slot][seed]=x
    expected=set(reference)
    selected={}
    observations=[]
    for mode in methods:
        options=[]
        for strength in strengths:
            group=rows.get((mode,float(strength)),{})
            if set(group)!=expected:
                raise ValueError("Missing complete gate strength/seed intervention cell")
            gaps=[]
            for seed,candidate in sorted(group.items()):
                target=reference[seed]["cumulative_mean_q"]
                if not math.isfinite(target) or target<=0:
                    raise ValueError("Reference VG-BGD has zero/nonfinite cumulative process variance")
                gap=abs(candidate["cumulative_mean_q"]/target-1.)
                gaps.append(gap)
            option={
                "mode":mode,"strength":float(strength),
                "mean_relative_gap":sum(gaps)/len(gaps),
                "worst_relative_gap":max(gaps),
                "paired_seed_count":len(gaps),
            }
            options.append(option)
            observations.append(option)
        selected[mode]=min(options,key=lambda x:(
            x["mean_relative_gap"],x["worst_relative_gap"],x["strength"]))
    return {"reference":reference,
            "candidates":rows,
            "selected":selected,
            "observations":observations}


def plan_gate_budget_sources(base: RunConfig, *, role: str,
                             methods: tuple[str,...]=GATE_METHODS,
                             strengths: tuple[float,...]=DEFAULT_STRENGTHS,
                             seeds: tuple[int,...] | None=None) -> list[RunConfig]:
    """Complete paired source plan with one reference per seed."""
    from dataclasses import replace
    from itertools import product
    if role not in {"gate_budget_fit","gate_budget_audit"}:
        raise ValueError("Gate-Q plan role must be fit or independent audit")
    base.validate()
    if (base.bgd.optimizer!="bgd" or base.bgd.backend!="original" or
            base.model.source_architecture!="original" or
            base.detector.mode!="proposal_cusum" or
            not base.detector.enabled or not base.detector.calibration_sha256 or
            not base.detector.audit_empirically_passed or
            not base.detector.audit_sha256 or
            not base.detector.closed_loop_empirically_passed or
            not base.detector.closed_loop_audit_sha256):
        raise ValueError("Gate budget sources require audited source-original BGD and CUSUM")
    if seeds is None:
        seeds=(9740,9741,9742) if role=="gate_budget_fit" else (9750,9751)
    seeds=tuple(seeds)
    methods=tuple(methods)
    strengths=tuple(strengths)
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Invalid gate-budget source seeds")
    for seed in seeds:
        assert_reserved_seed_separation(seed,seed,role=role)
    if (not methods or len(set(methods))!=len(methods) or
            any(m not in GATE_METHODS for m in methods) or
            not strengths or len(set(strengths))!=len(strengths) or
            any(isinstance(s,bool) or not isinstance(s,(int,float)) or
                not math.isfinite(s) or s<=0 for s in strengths)):
        raise ValueError("Unregistered gate interventions or strengths")
    root=Path(base.output_dir)/"gate_q_calibration"/role
    jobs=[]
    for seed in seeds:
        stream=replace(base.stream,scenario="balanced",
            training_seed=seed,transformation_seed=100000+seed)
        parent=replace(base,stream=stream,seed=seed)
        settings=[("proposal_selective",float(base.diffusion.strength))]
        settings.extend((mode,float(strength)) for mode,strength in
                        product(methods,strengths))
        for mode,strength in settings:
            cfg=replace(parent,
                diffusion=replace(base.diffusion,mode=mode,strength=strength),
                output_dir=str(root/mode/f"strength_{strength:g}"/f"seed_{seed}"))
            cfg.validate()
            jobs.append(cfg)
    if len({j.digest() for j in jobs})!=len(jobs):
        raise ValueError("Duplicate gate-Q source jobs")
    return jobs


def freeze_gate_budget(
    reference_dirs: list[str],candidate_dirs: list[str], output: str, *,
    methods: tuple[str,...]=GATE_METHODS,
    strengths: tuple[float,...]=DEFAULT_STRENGTHS,
    minimum_seeds: int=3,minimum_steps: int=6000,
    maximum_mean_gap: float=.15,maximum_worst_gap: float=.30,
) -> dict:
    if (not math.isfinite(maximum_mean_gap) or maximum_mean_gap<0 or
            not math.isfinite(maximum_worst_gap) or maximum_worst_gap<0 or
            minimum_seeds<2 or minimum_steps<1):
        raise ValueError("Invalid matching tolerance or evidence requirements")
    methods,strengths=tuple(methods),tuple(strengths)
    if (not methods or not strengths or len(set(methods))!=len(methods) or
            len(set(strengths))!=len(strengths) or
            any(mode not in GATE_METHODS for mode in methods) or
            any(isinstance(x,bool) or not isinstance(x,(int,float)) or
                not math.isfinite(x) or x<=0 for x in strengths)):
        raise ValueError("Invalid, unsupported or repeated gate candidate grid")
    references=_read_collection(reference_dirs,role="gate_budget_fit")
    candidates=_read_collection(candidate_dirs,role="gate_budget_fit")
    matched=_match_cells(references,candidates,methods=methods,
        strengths=strengths,minimum_seeds=minimum_seeds,
        minimum_steps=minimum_steps)
    selected=matched["selected"]
    if any(x["mean_relative_gap"]>maximum_mean_gap or
           x["worst_relative_gap"]>maximum_worst_gap
           for x in selected.values()):
        raise ValueError("No strength grid meets prescribed injected-Q budget tolerances")
    payload={
        "schema":"drift-bgd-gate-matched-q-v1",
        "status":"validation_selected_not_yet_independently_audited",
        "code_fingerprint":source_fingerprint(),
        "population_protocol":references[0]["population_protocol"],
        "reference_method":"proposal_selective",
        "reference_strength":references[0]["strength"],
        "methods":list(methods),"candidate_strengths":list(strengths),
        "target_seeds":sorted(x["seed"] for x in references),
        "source_steps":sum(x["total_steps"] for x in references),
        "maximum_mean_relative_gap":maximum_mean_gap,
        "maximum_worst_relative_gap":maximum_worst_gap,
        "selected_strengths":selected,
        "candidate_grid":matched["observations"],
        "reference_sources":references,
        "candidate_sources":candidates,
    }
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as file:
        file.write(json.dumps(payload,sort_keys=True,indent=2,
                              allow_nan=False)+"\n")
    return payload


def audit_gate_budget(
    frozen_path: str,reference_dirs: list[str],
    candidate_dirs: list[str],output: str, *,
    minimum_seeds: int=2,minimum_steps: int=4000,
) -> dict:
    raw=Path(frozen_path).read_bytes()
    frozen=json.loads(raw)
    if (frozen.get("schema")!="drift-bgd-gate-matched-q-v1" or
            frozen.get("code_fingerprint")!=source_fingerprint()):
        raise ValueError("Invalid or stale gate-Q calibration document")
    references=_read_collection(reference_dirs,role="gate_budget_audit")
    candidates=_read_collection(candidate_dirs,role="gate_budget_audit")
    if (any(x["population_protocol"]!=frozen["population_protocol"]
            for x in references+candidates) or
            len({x["strength"] for x in references})!=1 or
            references[0]["strength"]!=frozen["reference_strength"]):
        raise ValueError("Independent gate-Q audit changed frozen model/detector/reference policy")
    fit_seeds=set(frozen["target_seeds"])
    audit_seeds={x["seed"] for x in references}
    if fit_seeds&audit_seeds:
        raise ValueError("Gate-Q audit reused fitting seeds")
    strengths=tuple(sorted(set(
        float(v["strength"]) for v in frozen["selected_strengths"].values())))
    # Build exact matched cells ONLY for selected per-method strengths,
    # not all Cartesian candidate strengths.
    required={(mode,float(row["strength"])) for mode,row
              in frozen["selected_strengths"].items()}
    if {(x["mode"],x["strength"]) for x in candidates}!=required:
        raise ValueError("Independent gate-Q audit contains missing or unselected methods")
    results={}
    for mode,selected in frozen["selected_strengths"].items():
        chosen=[x for x in candidates if x["mode"]==mode]
        matched=_match_cells(references,chosen,
            methods=(mode,),strengths=(float(selected["strength"]),),
            minimum_seeds=minimum_seeds,minimum_steps=minimum_steps)
        results[mode]=matched["selected"][mode]
    passed=all(x["mean_relative_gap"]<=frozen["maximum_mean_relative_gap"] and
               x["worst_relative_gap"]<=frozen["maximum_worst_relative_gap"]
               for x in results.values())
    payload={
        "schema":"drift-bgd-gate-q-audit-v1",
        "frozen_calibration_sha256":hashlib.sha256(raw).hexdigest(),
        "code_fingerprint":source_fingerprint(),
        "independent_audit_passed":passed,
        "selected_audit_gaps":results,
        "audit_seeds":sorted(audit_seeds),
        "source_steps":sum(x["total_steps"] for x in references),
        "reference_sources":references,"candidate_sources":candidates,
    }
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as f:
        f.write(json.dumps(payload,sort_keys=True,indent=2,
                           allow_nan=False)+"\n")
    if not passed:
        raise ValueError("Gate-Q independent validation failed frozen variance budget")
    return payload


def plan_frozen_gate_budget_audit(
    base: RunConfig, *, frozen_calibration: str,
    seeds: tuple[int,...]=(9750,9751),
) -> list[RunConfig]:
    """Emit ONLY selected gate strengths with an independent reference per seed.

    This explicitly prevents an audit job from accidentally sweeping new
    hyperparameters or choosing the best post-audit candidate.
    """
    from dataclasses import replace
    document=json.loads(Path(frozen_calibration).read_text())
    if (document.get("schema")!="drift-bgd-gate-matched-q-v1" or
            document.get("status")!="validation_selected_not_yet_independently_audited" or
            document.get("code_fingerprint")!=source_fingerprint() or
            document.get("population_protocol")!=_population_protocol(base)):
        raise ValueError("Cannot plan gate-Q audit from mismatched/unfrozen calibration")
    if base.diffusion.strength!=document["reference_strength"]:
        raise ValueError("Audit reference must use exact frozen selective strength")
    selected=document["selected_strengths"]
    if set(selected)!=set(document["methods"]) or any(
            mode not in GATE_METHODS or row["mode"]!=mode or
            not isinstance(row["strength"],(int,float))
            for mode,row in selected.items()):
        raise ValueError("Incomplete/unrecognized selected gate-Q policies")
    methods=tuple(document["methods"])
    strengths=tuple(sorted(set(float(selected[m]["strength"]) for m in methods)))
    planned=plan_gate_budget_sources(base,role="gate_budget_audit",
          methods=methods,strengths=strengths,seeds=tuple(seeds))
    return [cfg for cfg in planned
            if cfg.diffusion.mode=="proposal_selective" or
            cfg.diffusion.strength==float(
                selected[cfg.diffusion.mode]["strength"])]


def _read_frozen_q_pair(calibration_path: str, audit_path: str) -> tuple[dict,dict,str,str]:
    calibration_file=Path(calibration_path)
    audit_file=Path(audit_path)
    cal_raw=calibration_file.read_bytes()
    audit_raw=audit_file.read_bytes()
    cal_sha=hashlib.sha256(cal_raw).hexdigest()
    audit_sha=hashlib.sha256(audit_raw).hexdigest()
    cal=json.loads(cal_raw)
    audit=json.loads(audit_raw)
    revision=source_fingerprint()
    if (cal.get("schema")!="drift-bgd-gate-matched-q-v1" or
            cal.get("reference_method")!="proposal_selective" or
            cal.get("status")!="validation_selected_not_yet_independently_audited" or
            cal.get("code_fingerprint")!=revision or
            audit.get("schema")!="drift-bgd-gate-q-audit-v1" or
            audit.get("code_fingerprint")!=revision or
            audit.get("frozen_calibration_sha256")!=cal_sha or
            audit.get("independent_audit_passed") is not True):
        raise ValueError("Matched-Q comparison requires authentic passed, frozen source-audit pair")
    if set(cal.get("selected_strengths",{}))!=set(cal.get("methods",[])):
        raise ValueError("Matched-Q frozen candidate method coverage is incomplete")
    if set(audit.get("selected_audit_gaps",{}))!=set(cal["methods"]):
        raise ValueError("Matched-Q independent audit lacks method cells")
    return cal,audit,cal_sha,audit_sha


def verify_gate_q_evidence(cfg: RunConfig) -> dict | None:
    """Validate proof SHA, independent pass, policy and selected method at runtime."""
    from .seed_splits import assert_reserved_seed_separation
    d=cfg.diffusion
    if d.matched_q_audit_sha256 is None:
        return None
    cal,audit,cal_sha,audit_sha=_read_frozen_q_pair(
        d.matched_q_calibration_path,d.matched_q_audit_path)
    if (d.matched_q_calibration_sha256!=cal_sha or
            d.matched_q_audit_sha256!=audit_sha):
        raise ValueError("Matched-Q source evidence file contents have changed")
    if _population_protocol(cfg)!=cal["population_protocol"]:
        raise ValueError("Matched-Q training changed the frozen model/detector/environment")
    if d.mode in {"none","proposal_selective"}:
        intended=float(cal["reference_strength"])
    else:
        selected=cal["selected_strengths"].get(d.mode)
        if selected is None:
            raise ValueError("Uncalibrated gate treatment requested")
        intended=float(selected["strength"])
    if not math.isclose(d.strength,intended,rel_tol=0.,abs_tol=1e-15):
        raise ValueError("Matched-Q treatment strength diverges from independently audited choice")
    if cfg.bgd.optimizer!="bgd" or cfg.bgd.backend!="original":
        raise ValueError("Matched-Q evidence requires source-original Bayesian BGD")
    assert_reserved_seed_separation(cfg.seed,cfg.stream.training_seed,role="engineering")
    return {"calibration_sha256":cal_sha,"audit_sha256":audit_sha,
            "audit_passed":True,"policy_id":cal["population_protocol"],
            "method":d.mode,"strength":d.strength}


def plan_frozen_gate_q_treatments(
    base: RunConfig, *, calibration: str, audit: str,
    seeds: tuple[int,...]=(901,902),
) -> list[RunConfig]:
    """Plan full paired experimental methods ONLY after independent Q audit pass.

    Drifts rates, severities, domain count and detector must match the exact
    Q-budget calibration protocol. Other R/severity conditions require their
    OWN separately matched and audited Q evidence.
    """
    from dataclasses import replace
    base.validate()
    cal,audit_doc,cal_sha,audit_sha=_read_frozen_q_pair(calibration,audit)
    if (base.bgd.optimizer!="bgd" or base.bgd.backend!="original" or
            base.model.source_architecture!="original" or
            base.detector.mode!="proposal_cusum" or
            not base.detector.enabled or
            _population_protocol(base)!=cal["population_protocol"]):
        raise ValueError("Matched-Q treatment planner requires exact calibrated source protocol")
    if base.diffusion.strength!=cal["reference_strength"]:
        raise ValueError("Reference BGD selective strength differs from frozen Q budget")
    seeds=tuple(seeds)
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Matched-Q treatment seeds must be nonempty and distinct")
    for seed in seeds:
        assert_reserved_seed_separation(seed,seed,role="engineering")
    root=Path(base.output_dir)/"matched_gate_q"/audit_sha[:16]
    methods=("none","proposal_selective",*cal["methods"])
    planned=[]
    for seed in seeds:
        stream=replace(base.stream,training_seed=seed,
                       transformation_seed=100000+seed)
        for mode in methods:
            strength=(cal["reference_strength"] if mode in {"none","proposal_selective"}
                      else cal["selected_strengths"][mode]["strength"])
            diffusion=replace(base.diffusion,mode=mode,strength=float(strength),
                matched_q_calibration_sha256=cal_sha,
                matched_q_audit_sha256=audit_sha,
                matched_q_calibration_path=str(Path(calibration).resolve()),
                matched_q_audit_path=str(Path(audit).resolve()))
            cfg=replace(base,seed=seed,stream=stream,diffusion=diffusion,
                output_dir=str(root/mode/f"seed_{seed}"))
            cfg.validate()
            verify_gate_q_evidence(cfg)
            planned.append(cfg)
    if len({x.digest() for x in planned})!=len(planned):
        raise AssertionError("Duplicate frozen gate-Q treatment run identity")
    return planned
