"""Single-seed unified follow-up invariants."""
import importlib.util
import json
from pathlib import Path
from collections import Counter
from dataclasses import replace
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.schedule import make_schedule

ROOT=Path(__file__).resolve().parents[1]
def runner():
    spec=importlib.util.spec_from_file_location("followup",ROOT/"scripts/run_drift_followup.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_ledger_single_seed_and_phase_invariants():
    r=runner();jobs,spec=r.load_plan()
    assert len(jobs)==spec["jobs"]
    assert spec["replicates_per_condition"]==1
    assert sum(j["phase"]=="heldout" for j in jobs)==60
    for group in {r.group_of(j) for j in jobs if j.get("calibration_role")}:
        cohort=[j for j in jobs if r.group_of(j)==group and j.get("calibration_role")]
        assert Counter(j["calibration_role"] for j in cohort)=={"normalizer":1,"threshold":1,"passive_audit":1}
        assert len({j["config"]["seed"] for j in cohort})==3
    assert all(j["eval_split"]==("test" if j["phase"]=="heldout" else "validation") for j in jobs)
    assert r.preflight(jobs,spec)["jobs"]==len(jobs)

def test_batch_pure_exact_exposure():
    c=StreamConfig(num_domains=5,total_steps=1000,batch_size=32,transition_steps=50,batch_pure_mixture=True)
    s=make_schedule(c)
    assert len(s)==1000 and len(s.transitions())==4
    assert s.exposure_counts()==[6400]*5
    assert all(p.from_count in (0,32) and p.to_count in (0,32) for p in s.steps)
    assert s.steps==make_schedule(c).steps
    assert make_schedule(replace(c,batch_pure_mixture=False)).exposure_counts()==s.exposure_counts()
