#!/usr/bin/env python3
"""67 precisely enumerated batch-512 VG-BGD exploratory training trajectories.

One deterministic research realization (no performance seed sweep). Independent
stationary calibration/audit streams remain mandatory. Source-first validation
is performed after every model run and failed audits stop execution.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "essential_67_b512"
BATCH = 512
SEED = 902

@dataclass(frozen=True)
class Job:
    id: str
    group: str
    question: str
    kind: str = "bgd"
    method: str = "none"
    rate: int = 200
    dataset: str = "permuted"
    scenario: str = "balanced"
    detector: str = "full"
    settings: dict = field(default_factory=dict)

CALIB = (
    ("c01_normalizer", "proposal_stationary_calibration"),
    ("c02_threshold_9703", "proposal_stationary_threshold"),
    ("c03_threshold_9704", "proposal_stationary_threshold_9704"),
    ("c04_threshold_9705", "proposal_stationary_threshold_9705"),
    ("c05_audit_9706", "proposal_stationary_audit_9706"),
    ("c06_audit_9707", "proposal_stationary_audit_9707"),
    ("c07_closed_9720", "proposal_stationary_closed_loop_9720"),
    ("c08_closed_9721", "proposal_stationary_closed_loop_9721"),
    ("c09_q_9702", "proposal_budget_validation"),
    ("c10_q_9710", "proposal_budget_validation_9710"),
    ("c11_q_9711", "proposal_budget_validation_9711"),
)

def catalog() -> list[Job]:
    jobs = []
    def add(name, group, question, **kw):
        jobs.append(Job(name, group, question, **kw))
    add("h01_historical_bgd", "reproduction",
        "Source 10-domain BGD, B512 with matched example presentations (not exact original-paper reproduction)",
        kind="historical", detector="off")
    for name, template in CALIB:
        add(name, "calibration", "Independent stationary CUSUM / diffusion-Q evidence",
            kind="calibration", settings={"template": template})
    for rate in (0, 50, 200, 800, 3200):
        for mode in ("none", "proposal_constant", "proposal_global", "proposal_selective"):
            add(f"p_R{rate}_{mode}", "primary",
                "H1/H3: rate-response and adaptation-retention versus simpler posterior diffusion",
                method=mode, rate=rate, detector="off" if mode == "none" else "full")
    for name, mode, variant in (
        ("passive_full", "none", "full"),
        ("surprise_immediate", "proposal_global", "surprise_immediate"),
        ("surprise_persistent", "proposal_global", "surprise_persistent"),
        ("instant_full", "proposal_global", "instant_full"),
        ("no_kl", "proposal_selective", "no_kl"),
        ("no_gradient", "proposal_selective", "no_gradient"),
    ):
        add("d_" + name, "detector", "H2/H4/M2/M4/M7: online evidence and persistence",
            method=mode, detector=variant)
    for name, choice in (
        ("g_floor_zero", {"min_gate": 0.0}),
        ("g_floor_large", {"min_gate": 0.2}),
        ("g_alpha_half", {"strength": 0.0005}),
        ("g_alpha_double", {"strength": 0.002}),
    ):
        add(name, "gate", "M7: selective plasticity floor / diffusion strength",
            method="proposal_selective", settings={"diffusion": choice})
    for rate in (0, 800):
        for size in (0.5, 4.0):
            add(f"f_gaussian_R{rate}_mag{str(size).replace('.', 'p')}",
                "drift_factors", "RQ1: analytic shift magnitude × transition duration",
                dataset="gaussian", rate=rate, detector="off",
                settings={"stream": {"gaussian_shift_scale": size}})
    for rate in (0, 800):
        add(f"f_fixedH_R{rate}", "drift_factors", "RQ1: fixed dwell versus fixed exposure",
            rate=rate, scenario="fixed_hold", detector="off",
            settings={"stream": {"fixed_hold_steps": 2000,
                                 "total_steps": 10000 + 4*rate}})
    for label, opts in (("cosine", {"ramp": "cosine"}),
                        ("power4", {"ramp": "power", "ramp_power": 4.0})):
        add("f_ramp_" + label, "drift_factors", "RQ1: acceleration and ramp-shape control",
            rate=800, detector="off", settings={"stream": opts})
    for length in (10, 50, 200):
        for mode in ("none", "proposal_selective"):
            add(f"t_pulse{length}_{mode}", "transient",
                "H4: A-B-A pulse damage and within-event recovery",
                method=mode, scenario="pulse", rate=0,
                detector="off" if mode == "none" else "full",
                settings={"stream": {"pulse_steps": length}})
    for length in (10, 200):
        add(f"t_pulse{length}_immediate", "transient",
            "H4: immediate surprise-only global response during a short pulse",
            method="proposal_global", scenario="pulse", rate=0,
            detector="surprise_immediate",
            settings={"stream": {"pulse_steps": length}})
    for mode in ("none", "proposal_selective"):
        add("t_ABA_" + mode, "transient", "RQ1: previous-domain recurrence A-B-A",
            method=mode, scenario="custom_visits", rate=200,
            detector="off" if mode == "none" else "full",
            settings={"stream": {"visit_domains": [0, 1, 0],
                                 "visit_holds": [2000, 1000, 2000],
                                 "total_steps": 5400}})
    add("t_stationary_chunks", "transient",
        "H2 false-positive control: sampler resets without changes to P(x,y)",
        method="proposal_selective", scenario="stationary_chunks", rate=0)
    for name in ("rotated", "cifar10"):
        for mode in ("none", "selective"):
            add(f"x_{name}_{mode}", "external",
                "RQ4 preliminary stream/integration check, EMA not proposal CUSUM",
                dataset=name, method=mode,
                detector="off" if mode == "none" else "legacy_ema")
    add("x_foo_vb_pilot", "external", "M8 experimental FOO-VB integration only",
        kind="foo")
    add("x_vbs_pilot", "external", "M8 experimental neural VBS integration only",
        kind="vbs")
    expected = {"reproduction": 1, "calibration": 11, "primary": 20,
                "detector": 6, "gate": 4, "drift_factors": 8,
                "transient": 11, "external": 6}
    counts = {name: sum(job.group == name for job in jobs) for name in expected}
    if counts != expected or len(jobs) != 67 or len({job.id for job in jobs}) != 67:
        raise AssertionError(f"Essential 67-run catalog not complete: {counts}")
    return jobs

def proof_paths():
    root = OUT / "calibration"
    return {"cusum": root / "proposal_cusum.json",
            "passive": root / "passive_audit.json",
            "closed": root / "closed_loop_audit.json",
            "constant": root / "constant_q.json"}

def cli(*args):
    return [sys.executable, "-m", "drift_aware_bgd", *map(str, args)]

def call(args, label):
    print(f"[essential-67] {label}: {' '.join(map(str,args))}", flush=True)
    subprocess.run(args, cwd=ROOT, check=True)

def template(job):
    if job.kind == "calibration":
        return job.settings["template"] + ".json"
    if job.kind == "historical":
        return "original_paper_continuous_10domain.json"
    if job.kind == "foo":
        return "foo_vb_mnist_pilot.json"
    if job.kind == "vbs":
        return "vbs_neural_mnist_pilot.json"
    if job.dataset == "gaussian":
        return "gaussian_reference.json"
    if job.dataset == "cifar10":
        return "cifar10_reference.json"
    return "original_bgd_balanced_reference.json"

def expanded_config(job, device):
    payload = json.loads((ROOT / "configs" / template(job)).read_text())
    stream = payload["stream"]
    stream["batch_size"] = BATCH
    payload["device"] = device
    payload["output_dir"] = str(OUT / "runs" / job.id)
    if job.kind in ("vbs", "calibration"):
        return payload
    stream.update({"training_seed": SEED, "transformation_seed": 100000+SEED})
    payload["seed"] = SEED
    if job.kind == "historical":
        # The base historical stream has 93,800 updates at B128.
        # B512 and 23,450 updates equalizes examples, NOT Bayesian steps.
        stream["total_steps"] = stream["total_steps"] // 4
        payload["evaluation_interval"] = max(1, payload["evaluation_interval"] // 4)
        payload["checkpoint_interval"] = max(1, payload["checkpoint_interval"] // 4)
    elif job.kind != "foo":
        stream.update({"scenario": job.scenario, "transition_steps": job.rate,
                       "severity": "strong"})
        stream.update(job.settings.get("stream", {}))
        if job.dataset == "rotated":
            stream.update({"name": "rotated", "rotation_angles": [0, 15, 30, 45, 60]})
        payload.setdefault("diffusion", {}).update({
            "mode": ("selective" if job.detector == "legacy_ema" else "none"),
            **job.settings.get("diffusion", {})})
        if job.detector == "off":
            payload.setdefault("detector", {}).update({"mode": "off", "enabled": False})
        elif job.detector == "legacy_ema":
            payload.setdefault("detector", {}).update({"mode": "ema", "enabled": True})
        else:
            payload.setdefault("detector", {}).update({
                "mode": "proposal_cusum", "enabled": False,
                "record_full_posterior_kl": True})
            if job.detector != "full":
                from drift_aware_bgd.essential_variant_calibration import POLICIES
                weights, instantaneous = POLICIES[job.detector]
                payload["detector"].update({
                    "cusum_weights": list(weights),
                    "cusum_instantaneous": instantaneous})
    from drift_aware_bgd.config import RunConfig
    RunConfig.from_dict(payload)
    return payload

def write_config(job, device):
    destination = OUT / "configs" / (job.id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = expanded_config(job, device)
    if document["stream"]["batch_size"] != BATCH:
        raise AssertionError("Refusing a non-512 training run")
    content = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if destination.exists() and destination.read_text() != content:
        raise ValueError("Frozen run config changed: " + str(destination))
    if not destination.exists():
        with destination.open("x") as handle:
            handle.write(content)
    return destination

def evidence(job):
    p = proof_paths()
    if job.kind == "calibration":
        stage = int(job.id[1:3])
        if stage <= 6:
            return []
        arguments = ["--cusum-calibration", str(p["cusum"]),
                     "--cusum-audit", str(p["passive"])]
        if stage >= 9:
            arguments.extend(["--closed-loop-audit", str(p["closed"])])
        return arguments
    if job.detector in ("off", "legacy_ema"):
        return []
    if job.detector == "full":
        arguments = ["--cusum-calibration", str(p["cusum"]),
                     "--cusum-audit", str(p["passive"]),
                     "--closed-loop-audit", str(p["closed"])]
    else:
        v = OUT / "calibration" / "variants"
        arguments = ["--cusum-calibration", str(v / (job.detector+"_cusum.json")),
                     "--cusum-audit", str(v / (job.detector+"_passive_audit.json"))]
    if job.method == "proposal_constant":
        arguments.extend(["--constant-budget", str(p["constant"])])
    return arguments

def run(job, device):
    file = write_config(job, device)
    result_path = OUT / "runs" / job.id
    if job.kind == "vbs":
        call(cli("vbs-neural", "--config", file, "--eval-split",
                 "validation", "--device", device, "--ensure"), job.id)
        call(cli("vbs-validate", result_path, "--replay-heldout"),
             "validate " + job.id)
        return
    flags = evidence(job)
    if job.kind == "calibration" and int(job.id[1:3]) >= 7:
        flags.extend(["--method", "proposal_selective"])
    elif job.kind not in ("calibration", "historical", "foo") and job.method != "none":
        # Load a validation-safe, detector-disabled base config first; CLI
        # injects frozen CUSUM evidence, enables it, then changes Q mode.
        flags.extend(["--method", job.method])
    call(cli("ensure-run", "--config", file, "--device", device,
             "--eval-split", "validation", *flags), job.id)
    call(cli("validate", result_path), "validate " + job.id)

def source(name):
    return str(OUT / "runs" / name)

def freeze(stage):
    p = proof_paths()
    p["cusum"].parent.mkdir(parents=True, exist_ok=True)
    def record(command_name, key, flags):
        call(cli(command_name, *flags, "--output", p[key], "--reuse-if-valid"),
             "freeze " + key)
    if stage == 4:
        record("calibrate-cusum", "cusum", [
            "--run-dir", source("c01_normalizer"),
            "--threshold-run-dir", source("c02_threshold_9703"),
            "--threshold-run-dir", source("c03_threshold_9704"),
            "--threshold-run-dir", source("c04_threshold_9705"),
            "--min-observations", "500", "--target-fpr", "1"])
    if stage == 6:
        record("audit-cusum", "passive", [
            "--calibration", str(p["cusum"]),
            "--run-dir", source("c05_audit_9706"),
            "--run-dir", source("c06_audit_9707"),
            "--min-runs", "2", "--min-steps", "2000"])
        from drift_aware_bgd.essential_variant_calibration import freeze_alternatives
        freeze_alternatives(p["cusum"], p["passive"], [
            source("c02_threshold_9703"), source("c03_threshold_9704"),
            source("c04_threshold_9705")], [
            source("c05_audit_9706"), source("c06_audit_9707")],
            OUT / "calibration" / "variants")
    if stage == 8:
        record("audit-closed-loop", "closed", [
            "--calibration", str(p["cusum"]),
            "--passive-audit", str(p["passive"]),
            "--run-dir", source("c07_closed_9720"),
            "--run-dir", source("c08_closed_9721"),
            "--min-runs", "2", "--min-steps", "2000",
            "--max-normalized-q", "0.05"])
    if stage == 11:
        record("calibrate-proposal-constant", "constant", [
            "--run-dir", source("c09_q_9702"),
            "--run-dir", source("c10_q_9710"),
            "--run-dir", source("c11_q_9711"), "--min-steps", "6000"])

def plan():
    records = [vars(job) for job in catalog()]
    document = {"schema": "essential-67-b512-v1", "batch_size": BATCH,
                "research_seed": SEED, "one_realization": True, "jobs": records,
                "catalog_sha256": hashlib.sha256(
                    json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    content = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("Cannot replace an already-frozen experiment catalog")
    if not path.exists():
        path.write_text(content)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "status"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--from-job", type=int, default=1)
    parser.add_argument("--through-job", type=int, default=67)
    args = parser.parse_args()
    jobs = catalog()
    if args.action == "status":
        for index, job in enumerate(jobs, 1):
            root = OUT / "runs" / job.id
            state = "completed" if (root/"summary.json").exists() else (
                "started" if root.exists() else "pending")
            print(f"{index:02d} {state:9} {job.id}")
        return
    plan()
    if args.action == "plan":
        for index, job in enumerate(jobs, 1):
            print(f"{index:02d} {job.group:13} {job.id:42} {job.question}")
        print("67 jobs declared; no training has run")
        return
    if not 1 <= args.from_job <= args.through_job <= 67:
        parser.error("Expected 1 <= from-job <= through-job <= 67")
    for index, job in enumerate(jobs, 1):
        if index < args.from_job or index > args.through_job:
            continue
        start = time.monotonic()
        print(f"[{index}/67] {job.id} START", flush=True)
        run(job, args.device)
        if job.kind == "calibration":
            freeze(int(job.id[1:3]))
        print(f"[{index}/67] {job.id} validated after {time.monotonic()-start:.1f}s",
              flush=True)
    if args.through_job == 67:
        # Pure analysis (no additional model jobs) and no silent omissions.
        call([sys.executable, str(ROOT / "scripts" / "analyze_essential_67.py")],
             "compile all 67 independently validated results and primary figures")

if __name__ == "__main__":
    main()
