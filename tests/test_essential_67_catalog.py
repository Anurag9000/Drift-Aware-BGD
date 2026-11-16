"""Structural and configuration preflight for the 67-job paper-discovery suite."""
from __future__ import annotations
from pathlib import Path
import runpy

PATH = Path(__file__).resolve().parents[1] / "scripts" / "essential_67.py"

def script():
    return runpy.run_path(str(PATH), run_name="essential_67_import")

def test_exact_67_jobs_with_no_research_seed_sweep():
    source = script()
    jobs = source["catalog"]()
    assert source["BATCH"] == 512
    assert source["SEED"] == 902
    assert len(jobs) == len({x.id for x in jobs}) == 67
    expected = {"reproduction": 1, "calibration": 11, "primary": 20,
                "detector": 6, "gate": 4, "drift_factors": 8,
                "transient": 11, "external": 6}
    assert {name: sum(x.group == name for x in jobs)
            for name in expected} == expected

def test_primary_is_five_rates_by_four_methods():
    pairs = {(j.rate, j.method) for j in script()["catalog"]()
             if j.group == "primary"}
    assert pairs == {
        (r, mode) for r in (0, 50, 200, 800, 3200)
        for mode in ("none", "proposal_constant",
                     "proposal_global", "proposal_selective")}

def test_every_model_config_has_batch_512_and_parses():
    source = script()
    from drift_aware_bgd.config import RunConfig
    for job in source["catalog"]():
        data = source["expanded_config"](job, "cpu")
        assert data["stream"]["batch_size"] == 512
        if job.kind != "vbs":
            RunConfig.from_dict(data)

def test_variant_evidence_weights_are_normalized():
    from drift_aware_bgd.essential_variant_calibration import POLICIES
    assert set(POLICIES) == {
        "surprise_immediate", "surprise_persistent", "instant_full",
        "no_kl", "no_gradient"}
    for weights, _ in POLICIES.values():
        assert abs(sum(weights)-1.0) < 1e-12
