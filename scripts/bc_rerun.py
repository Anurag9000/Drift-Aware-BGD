#!/usr/bin/env python3
"""Fail-closed B/C repair campaign (fresh B512, source SUM-loss BGD).

This is a *new* exploratory protocol. Old mean-gradient evidence is immutable
and cannot be resumed under this source. Stop whenever any required detector
or process-Q validation gate fails. Do not tune against primary trajectories.

Stages:
  plan       freeze inventory without running
  calibrate  stationary + gradual-drift detector calibration and audit
  match-q    independent, rate-specific constant-Q fit and audit
  primary    3 rates x 4 algorithms, 12 full trajectories
  status     enumerate stage results
  all        run all stages, stop on first failed scientific gate

The protocol has ONE research seed (902), not a scientific seed sweep.
Separate calibration/audit seeds are necessary for independence.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.provenance import source_fingerprint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "bc_fresh_b512_original_sum_v5_stable_mean"
BATCH = 512
REFERENCE_BATCH = 128
REFERENCE_STD_INIT = 0.06
REFERENCE_MEAN_ETA = 1.0
CAMPAIGN_MEAN_ETA = 0.1
CAMPAIGN_SCHEMA = "bc-fresh-b512-sum-v5-stable-mean"
SUPPORTED_SCHEMAS = {
    "bc-fresh-b512-sum-v2", "bc-fresh-b512-sum-v3-batchmatched",
    "bc-fresh-b512-sum-v4-batchstable", CAMPAIGN_SCHEMA,
}
RESEARCH_SEED = 902
RATES = (0, 200, 3200)
METHODS = ("none", "proposal_constant", "proposal_global", "proposal_selective")


class Campaign:
    def __init__(self, directory: Path, device: str):
        self.root = directory.resolve()
        self.device = device
        self.fingerprint = source_fingerprint()
        self.evidence = self.root / "evidence"
        self.runs = self.root / "runs"
        self.cfgs = self.root / "configs"

    def call(self, *args):
        cmd = [sys.executable, "-m", "drift_aware_bgd", *map(str, args)]
        print("EXEC:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)

    def build(self, name, seed, *, rate=0, scenario="balanced", steps=20000,
              detector="proposal_cusum", model_method="none",
              diffusion_strength=None):
        base = json.loads((ROOT / "configs" /
                           "original_bgd_balanced_reference.json").read_text())
        base["stream"].update(
            batch_size=BATCH, scenario=scenario, total_steps=steps,
            transition_steps=rate, severity="strong",
            training_seed=seed, transformation_seed=100000+seed)
        base["seed"] = seed
        base["device"] = self.device
        base["output_dir"] = str(self.runs / name)
        base.setdefault("bgd", {})["gradient_reduction"] = "sum"
        # Preserve B512 summed-loss source equations. Use the v5 calibrated
        # mean coefficient: eta=.25 diverged at the first held-out domain
        # boundary, while the eta=.1 boundary-fork diagnostic stayed finite.
        scale = BATCH / REFERENCE_BATCH
        base["bgd"]["std_init"] = REFERENCE_STD_INIT / scale
        base["bgd"]["mean_eta"] = CAMPAIGN_MEAN_ETA
        base["diffusion"]["mode"] = "none"
        if diffusion_strength is not None:
            base["diffusion"]["strength"] = float(diffusion_strength)
        base["detector"].update(
            mode=detector, enabled=False,
            record_full_posterior_kl=(detector=="proposal_cusum"))
        if scenario == "stationary":
            base["evaluation_interval"] = 200
            base["checkpoint_interval"] = 200
        if model_method != "none":
            raise ValueError("Base config must remain nonadaptive; CLI provides frozen proofs")
        RunConfig.from_dict(base)
        return base

    def freeze_config(self, name, data):
        self.cfgs.mkdir(parents=True, exist_ok=True)
        path = self.cfgs / (name + ".json")
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        if path.exists() and path.read_text() != payload:
            raise RuntimeError(f"Frozen run config changed; use new campaign root: {path}")
        if not path.exists():
            with path.open("x") as f:
                f.write(payload)
        return path

    def run(self, name, seed, *, rate=0, scenario="balanced", steps=20000,
            detector="proposal_cusum", method="none", active=False,
            constant_budget=None, require_closed_loop=True,
            diffusion_strength=None):
        cfg = self.build(name, seed, rate=rate, scenario=scenario,
                         steps=steps, detector=detector,
                         diffusion_strength=diffusion_strength)
        flags = []
        if active:
            calibration_path = self.evidence / "rate_cusum.json"
            if not calibration_path.is_file():
                raise RuntimeError(f"Missing frozen detector calibration: {calibration_path}")
            calibration = json.loads(calibration_path.read_text())
            for field, value in (calibration.get("signal_policy") or {}).items():
                if value is not None:
                    cfg["detector"][field] = value
            RunConfig.from_dict(cfg)
            flags = ["--cusum-calibration", calibration_path,
                     "--cusum-audit", self.evidence / "stationary_audit.json"]
            if require_closed_loop:
                flags += ["--closed-loop-audit", self.evidence / "closed_loop.json"]
            flags += ["--method", method]
        path = self.freeze_config(name, cfg)
        if constant_budget is not None:
            if not active or method != "proposal_constant":
                raise ValueError("Constant budget requires active, calibrated treatment")
            flags += ["--constant-budget", constant_budget]
        self.call("ensure-run", "--config", path, "--device", self.device,
                  "--eval-split", "validation", *flags)
        self.call("validate", self.runs/name)
        return self.runs / name

    def freeze_plan(self):
        root = self.root
        records = []
        for name, seed in (
            ("s_normalizer_9701", 9701),
            ("s_thresh_9703", 9703), ("s_thresh_9704", 9704),
            ("s_thresh_9705", 9705), ("s_audit_9706", 9706),
            ("s_audit_9707", 9707),
            ("s_closed_9720", 9720), ("s_closed_9721", 9721),
        ):
            records.append({"name": name, "kind": "stationary",
                            "seed": seed, "steps": 1000})
        for rate, suffix in zip(RATES, range(3)):
            for role, base_seed in (("drift_fit", 9800),
                                    ("drift_audit", 9810)):
                records.append({"name": f"{role}_R{rate}", "kind": role,
                                "rate": rate, "seed": base_seed+suffix,
                                "steps": 20000})
            for role, base_seed in (("q_fit", 9840),
                                    ("q_audit_selective", 9850),
                                    ("q_audit_constant", 9850),
                                    ("q_audit_global", 9850)):
                records.append({"name": f"{role}_R{rate}", "kind": role,
                                "rate": rate, "seed": base_seed+suffix,
                                "steps": 20000})
            for method in METHODS:
                records.append({"name": f"primary_R{rate}_{method}",
                                "kind": "primary", "method": method,
                                "rate": rate, "seed": RESEARCH_SEED,
                                "steps": 20000})
        # Hash orchestration sources as well as the underlying learning code.
        # The package source fingerprint alone excludes scripts/, so otherwise
        # changing the launcher could silently reinterpret frozen plans.
        orchestration = {}
        for relative in (
            "scripts/bc_rerun.py",
            "scripts/select_bc_detector.py",
            "scripts/fit_global_q.py",
            "scripts/analyze_bc_rerun.py",
            "scripts/bc_followup.py",
            "scripts/fit_bc_stationary_warmup.py",
            "scripts/run_bc_primary_parallel.py",
            "scripts/run_bc_q_parallel.py",
            "configs/original_bgd_balanced_reference.json",
        ):
            f = ROOT / relative
            orchestration[relative] = hashlib.sha256(f.read_bytes()).hexdigest()
        plan = {
            "orchestration_file_sha256": orchestration,
            "schema": CAMPAIGN_SCHEMA,
            "purpose": "B512 source-sum BGD repair campaign with boundary-stability mean coefficient; not a guarantee of positive result",
            "source_fingerprint": self.fingerprint,
            "batch_size": BATCH, "gradient_reduction": "sum",
            "reference_batch_size": REFERENCE_BATCH,
            "bgd_hyperparameters": {
                "std_init": REFERENCE_STD_INIT * REFERENCE_BATCH / BATCH,
                "mean_eta": CAMPAIGN_MEAN_ETA,
                "mean_update_scale_vs_reference":
                    (REFERENCE_STD_INIT * REFERENCE_BATCH / BATCH) ** 2 *
                    CAMPAIGN_MEAN_ETA * BATCH /
                    (REFERENCE_STD_INIT ** 2 * REFERENCE_BATCH * REFERENCE_MEAN_ETA),
                "mc_samples": 10,
                "backend": "original",
            },
            "research_seed": RESEARCH_SEED,
            "primary_rates": list(RATES), "primary_methods": list(METHODS),
            "jobs": records,
            "independent_audit_required": True,
            "scientific_replication_count": 1,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        path = root / "plan.json"
        data = json.dumps(plan, indent=2, sort_keys=True) + "\n"
        if path.exists() and path.read_text() != data:
            raise RuntimeError("Source fingerprint or protocol changed; use fresh output directory")
        if not path.exists():
            with path.open("x") as file:
                file.write(data)
        return records

    def _static_refs(self):
        return [
            ("s_normalizer_9701", 9701),
            ("s_thresh_9703", 9703), ("s_thresh_9704", 9704),
            ("s_thresh_9705", 9705), ("s_audit_9706", 9706),
            ("s_audit_9707", 9707),
        ]

    def calibrate(self):
        self.freeze_plan()
        self.evidence.mkdir(parents=True, exist_ok=True)
        for name, seed in self._static_refs():
            self.run(name, seed, scenario="stationary", steps=1000)
        self.call(
            "calibrate-cusum",
            "--run-dir", self.runs/"s_normalizer_9701",
            "--threshold-run-dir", self.runs/"s_thresh_9703",
            "--threshold-run-dir", self.runs/"s_thresh_9704",
            "--threshold-run-dir", self.runs/"s_thresh_9705",
            "--min-observations", 500, "--target-fpr", 1,
            "--output", self.evidence/"stationary_cusum.json",
            "--reuse-if-valid")
        # Detector tuning does not use any of the 12 research streams.
        for ix, rate in enumerate(RATES):
            self.run(f"drift_fit_R{rate}", 9800+ix, rate=rate)
            self.run(f"drift_audit_R{rate}", 9810+ix, rate=rate)
        tool = ROOT / "scripts" / "select_bc_detector.py"
        cmd = [
            sys.executable, str(tool),
            "--original-calibration", str(self.evidence/"stationary_cusum.json"),
            "--drift-fit", *[str(self.runs/f"drift_fit_R{r}") for r in RATES],
            "--drift-audit", *[str(self.runs/f"drift_audit_R{r}") for r in RATES],
            "--output-calibration", str(self.evidence/"rate_cusum.json"),
            "--output-audit", str(self.evidence/"drift_audit.json"),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        # The complete frozen calibration, now selected for shift sensitivity,
        # must *still* pass independent stationary false-alarm checks.
        self.call("audit-cusum", "--calibration", self.evidence/"rate_cusum.json",
                  "--run-dir", self.runs/"s_audit_9706",
                  "--run-dir", self.runs/"s_audit_9707",
                  "--min-runs", 2, "--min-steps", 2000,
                  "--output", self.evidence/"stationary_audit.json",
                  "--reuse-if-valid")
        for seed in (9720,9721):
            self.run(f"s_closed_{seed}", seed, scenario="stationary",
                     steps=1000, active=True, method="proposal_selective",
                     require_closed_loop=False)
        self.call("audit-closed-loop",
                  "--calibration", self.evidence/"rate_cusum.json",
                  "--passive-audit", self.evidence/"stationary_audit.json",
                  "--run-dir", self.runs/"s_closed_9720",
                  "--run-dir", self.runs/"s_closed_9721",
                  "--min-runs", 2, "--min-steps", 2000,
                  "--max-normalized-q", .05,
                  "--output", self.evidence/"closed_loop.json",
                  "--reuse-if-valid")

    def _require_proofs(self):
        import hashlib
        from drift_aware_bgd.provenance import source_fingerprint
        for name in ("rate_cusum.json", "drift_audit.json",
                     "stationary_audit.json", "closed_loop.json"):
            path = self.evidence/name
            if not path.is_file():
                raise RuntimeError(f"Missing calibration or audit gate: {path}")
            data = json.loads(path.read_text())
            if data.get("code_fingerprint") not in (None, source_fingerprint()):
                raise RuntimeError(f"Wrong code revision for evidence: {path}")
            if name in ("stationary_audit.json", "closed_loop.json") and (
                    not data.get("passed")):
                raise RuntimeError(f"Failed stationary/closed-loop audit: {path}")
        if json.loads((self.evidence/"drift_audit.json").read_text())[
                "independent_audit"]["macro_recall"] < .5:
            raise RuntimeError("Drift detector holdout recall is below frozen gate")

    @staticmethod
    def _actual_q(path):
        summary = json.loads((path/"summary.json").read_text())
        if summary.get("status") != "completed":
            raise RuntimeError(f"Incomplete Q audit source: {path}")
        return float(summary["posterior"]["cumulative_diffusion"])

    def match_q(self):
        self.freeze_plan()
        self._require_proofs()
        for ix, rate in enumerate(RATES):
            fit = self.run(f"q_fit_R{rate}", 9840+ix, rate=rate,
                           active=True, method="proposal_selective")
            frozen = self.evidence/f"constant_R{rate}.json"
            self.call("calibrate-proposal-constant",
                      "--run-dir", fit, "--min-steps", 20000,
                      "--output", frozen, "--reuse-if-valid")
            ref = self.run(f"q_audit_selective_R{rate}", 9850+ix,
                           rate=rate, active=True, method="proposal_selective")
            candidate = self.run(f"q_audit_constant_R{rate}", 9850+ix,
                                 rate=rate, active=True,
                                 method="proposal_constant", constant_budget=frozen)
            q_ref = self._actual_q(ref)
            q_const = self._actual_q(candidate)
            if q_ref <= 0:
                raise RuntimeError(
                    f"Selective process Q is zero at rate {rate}; "
                    "cannot meaningfully compare Q allocation")
            gap = abs(q_const/q_ref - 1.)
            proof = {"schema":"bc-q-independent-audit-v1", "rate":rate,
                     "validation_only":True, "source_fingerprint":self.fingerprint,
                     "selective_q":q_ref, "constant_q":q_const,
                     "relative_gap":gap, "required_relative_gap":.1,
                     "passed": gap <= .1, "budget_sha256":
                     hashlib.sha256(frozen.read_bytes()).hexdigest()}
            path = self.evidence/f"constant_R{rate}_audit.json"
            value = json.dumps(proof, sort_keys=True, indent=2)+"\n"
            if path.exists() and path.read_text() != value:
                raise RuntimeError(f"Q audit changed: {path}")
            if not path.exists():
                path.write_text(value)
            if not proof["passed"]:
                raise RuntimeError(
                    f"STOP: R={rate} independent cumulative-Q gap "
                    f"{gap:.1%} > 10%; not a fair constant treatment")
            # Independently match global Q as well; equal alpha does not
            # imply equal injected variance for a parameter-selective gate.
            global_fit = self.evidence/f"global_R{rate}.json"
            cmd = [sys.executable, str(ROOT/"scripts"/"fit_global_q.py"),
                   "--reference", str(fit), "--rate", str(rate),
                   "--output", str(global_fit)]
            print("EXEC:", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            global_strength = json.loads(global_fit.read_text())[
                "selected_strength"]
            global_run = self.run(f"q_audit_global_R{rate}", 9850+ix,
                                  rate=rate, active=True,
                                  method="proposal_global",
                                  diffusion_strength=global_strength)
            q_global = self._actual_q(global_run)
            global_gap = abs(q_global/q_ref-1.)
            global_proof = {
                "schema": "bc-independent-global-Q-audit-v1",
                "rate": rate, "source_fingerprint": self.fingerprint,
                "global_strength": global_strength,
                "selective_q": q_ref, "global_q": q_global,
                "relative_gap": global_gap, "required_relative_gap": .1,
                "passed": global_gap <= .1,
                "fit_sha256": hashlib.sha256(
                    global_fit.read_bytes()).hexdigest(),
            }
            global_path = self.evidence/f"global_R{rate}_audit.json"
            serialized = json.dumps(
                global_proof, sort_keys=True, indent=2)+"\n"
            if global_path.exists() and global_path.read_text() != serialized:
                raise RuntimeError(f"Global Q audit changed: {global_path}")
            if not global_path.exists():
                global_path.write_text(serialized)
            if not global_proof["passed"]:
                raise RuntimeError(
                    f"STOP: R={rate} independent GLOBAL Q mismatch "
                    f"{global_gap:.1%} > 10%; selective-vs-global unfair")

    def primary(self):
        self.freeze_plan()
        self._require_proofs()
        for ix, rate in enumerate(RATES):
            audited = json.loads(
                (self.evidence/f"constant_R{rate}_audit.json").read_text())
            if not audited.get("passed") or audited.get("source_fingerprint")!=self.fingerprint:
                raise RuntimeError(f"Cannot run R={rate} without matched Q audit")
            gproof = json.loads(
                (self.evidence/f"global_R{rate}_audit.json").read_text())
            if not gproof.get("passed") or gproof.get("source_fingerprint") != self.fingerprint:
                raise RuntimeError(f"R={rate} global-Q matching audit not passed")
            for method in METHODS:
                active = method != "none"
                self.run(f"primary_R{rate}_{method}", RESEARCH_SEED,
                         rate=rate, method=method, detector=(
                             "proposal_cusum" if active else "off"),
                         active=active, constant_budget=(
                             self.evidence/f"constant_R{rate}.json"
                             if method=="proposal_constant" else None),
                         diffusion_strength=(
                             gproof["global_strength"] if
                             method=="proposal_global" else None))

    def status(self):
        path = self.root / "plan.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"No frozen campaign plan at {path}; run the plan action first")
        plan = json.loads(path.read_text())
        if (plan.get("schema") not in SUPPORTED_SCHEMAS or
                not isinstance(plan.get("jobs"), list)):
            raise ValueError(f"Invalid frozen B/C campaign plan: {path}")
        orchestration_match = True
        for relative, expected in plan.get("orchestration_file_sha256", {}).items():
            candidate = ROOT / relative
            if (not candidate.is_file() or
                    hashlib.sha256(candidate.read_bytes()).hexdigest() != expected):
                orchestration_match = False
                break
        source_match = plan.get("source_fingerprint") == self.fingerprint
        print(f"plan source fingerprint matches current code: {source_match}")
        print(f"plan orchestration matches current scripts: {orchestration_match}")
        for j in plan["jobs"]:
            path = self.runs/j["name"]
            status = "complete" if (path/"summary.json").is_file() else (
                "partial" if path.exists() else "pending")
            print(f"{status:9} {j['name']:48} {j['kind']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=(
        "plan", "calibrate", "match-q", "primary", "status", "all"))
    ap.add_argument("--root", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    c = Campaign(args.root, args.device)
    if args.action == "plan":
        for i, job in enumerate(c.freeze_plan(), 1):
            print(f"{i:02d} {job}")
    elif args.action == "status":
        c.status()
    else:
        actions = (("calibrate", "match-q", "primary")
                   if args.action == "all" else (args.action,))
        for action in actions:
            print(f"=== B/C repair phase {action} ===",flush=True)
            getattr(c, action.replace("-", "_"))()
        if args.action in ("all", "primary"):
            print(
                "Primary trajectories complete; this is a single-realization "
                "go/no-go campaign, NOT a guarantee of algorithmic benefit. "
                "Run scripts/analyze_bc_rerun.py to check evidence.",
                flush=True)


if __name__ == "__main__":
    main()
