#!/usr/bin/env python3
"""Revalidate all twelve B/C go/no-go trajectories and issue a non-hype verdict.

This intentionally withholds "method works" when any endpoint, matched-Q
budget, detector independent audit, or parameter-gate diagnostic is missing.
No confidence intervals are invented for one research realization.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.provenance import source_fingerprint

RATES = (0, 200, 3200)
METHODS = ("none", "proposal_constant", "proposal_global", "proposal_selective")


def scan(root):
    rows = []
    problems = []
    fingerprints = set()
    plan = json.loads((root/"plan.json").read_text())
    expected_bgd = plan.get("bgd_hyperparameters")
    for rate in RATES:
        for method in METHODS:
            name = f"primary_R{rate}_{method}"
            directory = root/"runs"/name
            if not directory.is_dir():
                problems.append(f"missing:{name}")
                continue
            try:
                verdict = validate_run(directory)
                if not verdict.get("valid") or not verdict.get("source_code_matches_current"):
                    raise RuntimeError("Source-first independent validator rejected run")
                manifest = json.loads((directory/"manifest.json").read_text())
                cfg = RunConfig.from_dict(manifest["config"])
                report = json.loads((directory/"summary.json").read_text())
                if (cfg.stream.batch_size != 512 or
                        cfg.stream.total_steps != 20000 or
                        cfg.bgd.gradient_reduction != "sum" or
                        cfg.seed != 902 or
                        cfg.stream.training_seed != 902 or
                        cfg.stream.transition_steps != rate or
                        manifest.get("evaluation_split") != "validation" or
                        report["completed_steps"] != 20000):
                    raise ValueError("Incorrect B512, sum-loss, 20k, rate or seed protocol")
                if expected_bgd and (
                        cfg.bgd.std_init != expected_bgd["std_init"] or
                        cfg.bgd.mean_eta != expected_bgd["mean_eta"] or
                        cfg.bgd.mc_samples != expected_bgd["mc_samples"] or
                        cfg.bgd.backend != expected_bgd["backend"]):
                    raise ValueError("BGD hyperparameters differ from frozen plan")
                if cfg.diffusion.mode != method:
                    raise ValueError("Unexpected actual method")
                fp = manifest["code_fingerprint"]
                fingerprints.add(fp)
                if fp != source_fingerprint():
                    raise ValueError("Executed source revision does not match analysis source")
                retention = report["retention"]
                if retention.get("final_forgetting_definition") != (
                        "eq20_peak_after_acquisition_minus_final"):
                    raise ValueError("Proposal Eq20 was not used")
                q = report["posterior"]["cumulative_diffusion"]
                nll = report["mean_prequential_nll"]
                auc = retention["mean_retention_auc"]
                for value in (q, nll, auc):
                    if not isinstance(value,(int,float)) or not math.isfinite(value):
                        raise ValueError("Nonfinite main scientific endpoint")
                rows.append({
                    "name": name, "rate": rate, "method": method,
                    "nll": nll, "retention_auc": auc,
                    "forgetting_eq20": retention["mean_final_forgetting"],
                    "cumulative_q": q,
                    "posterior_var": report["posterior"]["mean_posterior_variance"],
                    "plasticity_ratio_p10":
                        report["posterior"]["plasticity_ratio_p10"],
                    "plasticity_ratio_p90":
                        report["posterior"]["plasticity_ratio_p90"],
                    "gate_near_unit_last":
                        report["posterior"].get("gate_near_unit_fraction"),
                    "detector_recall": report["detection"]["recall"],
                    "false_alarms": report["detection"]["false_alarms"],
                    "wall_seconds": report["wall_seconds"],
                    "source_fingerprint": fp,
                })
            except Exception as error:
                problems.append(f"invalid:{name}:{type(error).__name__}:{error}")
    if fingerprints and fingerprints != {source_fingerprint()}:
        problems.append("mixed_executed_source_fingerprints")
    return rows, problems


def assess(rows, root, problems):
    cells = defaultdict(dict)
    for row in rows:
        cells[row["rate"]][row["method"]] = row
    comparisons = []
    for rate in RATES:
        cells_at_rate = cells[rate]
        if set(cells_at_rate) != set(METHODS):
            problems.append(f"missing_4_method_matrix_at_R{rate}")
            continue
        base = cells_at_rate["none"]
        constant = cells_at_rate["proposal_constant"]
        selected = cells_at_rate["proposal_selective"]
        globalq = cells_at_rate["proposal_global"]
        q = selected["cumulative_q"]
        mismatch = (abs(constant["cumulative_q"]/q - 1)
                    if q > 0 else math.inf)
        if mismatch > .10:
            problems.append(f"primary_constant_Q_not_matched_R{rate}:gap={mismatch:.4g}")
        global_mismatch = (
            abs(globalq["cumulative_q"]/q-1) if q>0 else math.inf)
        if global_mismatch > .10:
            problems.append(
                f"primary_global_Q_not_matched_R{rate}:gap={global_mismatch:.4g}")
        delta_nll = selected["nll"] - base["nll"]
        delta_ret = selected["retention_auc"] - base["retention_auc"]
        detector_helped = (selected["nll"] <= .99*base["nll"] and
                           delta_ret >= -.01)
        gate_spread = (selected["plasticity_ratio_p90"] -
                       selected["plasticity_ratio_p10"])
        if gate_spread < .1:
            problems.append(f"selective_gate_still_nearly_uniform_R{rate}")
        comparisons.append({
            "rate": rate,
            "nll_original": base["nll"],
            "nll_selective": selected["nll"],
            "delta_nll_selective_minus_bgd": delta_nll,
            "retention_original": base["retention_auc"],
            "retention_selective": selected["retention_auc"],
            "delta_retention_selective_minus_bgd": delta_ret,
            "eq20_forgetting_original": base["forgetting_eq20"],
            "eq20_forgetting_selective": selected["forgetting_eq20"],
            "q_constant_vs_selective_ratio": (
                constant["cumulative_q"]/q if q else None),
            "q_global_vs_selective_ratio": (
                globalq["cumulative_q"]/q if q else None),
            "gate_plasticity_ratio_p90_minus_p10": gate_spread,
            "passes_descriptive_practical_go_no_go": detector_helped,
        })
    for path in ("rate_cusum.json","stationary_audit.json","closed_loop.json",
                 "drift_audit.json"):
        if not (root/"evidence"/path).is_file():
            problems.append(f"missing_independent_evidence:{path}")
    # A single favorable rate is NOT enough to establish a universal method.
    positive = sum(row["passes_descriptive_practical_go_no_go"]
                   for row in comparisons)
    preliminary = positive>=2 and len(comparisons)==3 and not problems
    return {"schema":"bc-rerun-verdict-v1",
            "claim":"Only one research realization; no statistical superiority claim",
            "verified_primary_runs":len(rows),
            "planned_primary_runs":12,
            "descriptive_practical_go_no_go":"candidate_promising" if preliminary
                    else "NOT_ESTABLISHED",
            "no_positive_result_forced":True,
            "comparisons":comparisons,
            "blockers":problems}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    plan = json.loads((root/"plan.json").read_text())
    if (plan["source_fingerprint"] != source_fingerprint() or
            plan["schema"] not in {"bc-fresh-b512-sum-v2",
                                   "bc-fresh-b512-sum-v3-batchmatched",
                                   "bc-fresh-b512-sum-v4-batchstable",
                                   "bc-fresh-b512-sum-v5-stable-mean"}):
        raise RuntimeError("Plan source was changed or is from another campaign")
    rows, problems = scan(root)
    report = assess(rows,root,problems)
    analysis = root / "analysis"
    analysis.mkdir(parents=True,exist_ok=True)
    (analysis/"bc_verdict.json").write_text(
        json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    if rows:
        with (analysis/"all_validated_primary.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if report["comparisons"]:
        with (analysis/"primary_comparisons.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(report["comparisons"][0]))
            writer.writeheader()
            writer.writerows(report["comparisons"])
    print(json.dumps(report,indent=2,allow_nan=False))
    if problems:
        raise SystemExit("B/C campaign has scientific/evidence blockers; see bc_verdict.json")
    if report["descriptive_practical_go_no_go"]!="candidate_promising":
        print("The fixed algorithm is not yet supported. Report negative results; "
              "do not expand the run grid automatically.")


if __name__ == "__main__":
    main()
