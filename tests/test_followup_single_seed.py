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


def test_cross_benchmark_and_small_model_horizons():
    r=runner();jobs,_=r.load_plan()
    assert all(j["config"]["stream"]["total_steps"]==20000 for j in jobs if j["block"] in {"C11","C12","C18","C19"})
    assert all(j["config"]["stream"]["total_steps"]==6000 for j in jobs if j["block"]=="C26")
    assert not any(j["block"]=="C29" for j in jobs)

def test_batch_pure_sampler_handles_empty_source():
    import torch
    from drift_aware_bgd.data import TaskFreeStream
    c=StreamConfig(name="synthetic",num_domains=2,total_steps=100,batch_size=8,transition_steps=20,batch_pure_mixture=True,validation_size=0)
    stream=TaskFreeStream(c,torch.randint(0,256,(32,28,28),dtype=torch.uint8),torch.arange(32)%10)
    for _ in range(c.total_steps):
        envelope=stream.next_batch()
        assert envelope.learner.inputs.shape[0]==8


def test_gaussian_uses_calibration_backend():
    jobs,_=runner().load_plan()
    assert all(j["config"]["bgd"]["backend"]=="independent" for j in jobs if j["config"]["stream"]["name"]=="gaussian")


def test_proposal_power_ramps():
    jobs,_=runner().load_plan()
    assert all(j["config"]["stream"]["ramp_power"]==4 for j in jobs if j["config"]["stream"]["ramp"]=="power")

def test_priority_order_and_invariants():
    r=runner();jobs,spec=r.load_plan()
    r.validate_priority(jobs,spec)
    assert len(jobs)==413
    assert len({j["job_id"] for j in jobs})==413
    assert jobs[0]["block"]=="C00"
    assert all(j["phase"]=="heldout" for j in jobs[-60:])
    assert all(j["priority_tier"]==1 for j in jobs if j["block"]=="C05")
    assert max(j["execution_order"] for j in jobs if j["block"]=="C05")<min(j["execution_order"] for j in jobs if j["block"]=="C25")
    assert all(j["priority_tier"]<=2 for j in jobs if j["block"]=="C03" and j["config"]["stream"]["num_domains"]<=5)

def test_priority_executor_uses_ledger_not_phase_barriers(monkeypatch,tmp_path):
    r=runner();jobs,spec=r.load_plan()
    calls=[]
    monkeypatch.setattr(r,"prepare_priority_artifacts",lambda *a:None)
    monkeypatch.setattr(r,"execute",lambda j,*a:(calls.append(j["job_id"]) or "VERIFIED_COMPLETE"))
    monkeypatch.setattr(r,"report",lambda *a:{})
    assert r.run_priority(jobs,spec,tmp_path,tmp_path,"cpu",False,False,through_tier=2)==0
    assert calls==[j["job_id"] for j in jobs if j["priority_tier"]<=2]
    calls.clear()
    assert r.run_priority(jobs,spec,tmp_path,tmp_path,"cpu",False,False)==0
    assert calls==[j["job_id"] for j in jobs if j["phase"]!="heldout"]
    calls.clear()
    assert r.run_priority(jobs,spec,tmp_path,tmp_path,"cpu",False,True)==0
    assert calls==[j["job_id"] for j in jobs]

def test_priority_metadata_does_not_change_seed_normalized_identity():
    r=runner();jobs,_=r.load_plan()
    keys=[]
    for j in jobs:
        item=json.loads(json.dumps(j))
        for k in ("job_id","priority_tier","execution_order"):item.pop(k)
        for k in ("seed","output_dir"):item["config"].pop(k)
        for k in ("training_seed","transformation_seed"):item["config"]["stream"].pop(k)
        keys.append(json.dumps(item,sort_keys=True))
    assert len(keys)==len(set(keys))

def test_focused_heldout_comparability():
    r=runner();jobs,_=r.load_plan()
    for severity in ("mild","medium","strong"):
        for rate in (0,50,200,800,3200):
            c=[j for j in jobs if j["phase"]=="heldout" and j["config"]["stream"]["severity"]==severity and j["config"]["stream"]["transition_steps"]==rate]
            assert {j["method"] for j in c}=={"original","stable","corrected","constant"}
            assert len({json.dumps(j["config"]["stream"],sort_keys=True) for j in c})==1
            assert len({json.dumps(j["config"]["bgd"],sort_keys=True) for j in c if j["method"]!="original"})==1
    for j in jobs:
        if j.get("budget_key"):assert len(r.budget_sources(jobs,j))==1

def test_focused_q_controls():
    jobs,_=runner().load_plan()
    keys={j["target_reference"] for j in jobs if j.get("target_reference")}
    assert all(j["target_key"] in keys for j in jobs if j.get("target_key"))
    assert {j["q_variant"] for j in jobs if j["block"]=="C25"}=={"reference","global","burst"}
    assert all(j["method"]=="corrected" for j in jobs if j.get("q_variant")=="reference")
    assert all(j["config"]["stream"]["num_domains"]==5 and j["config"]["stream"]["total_steps"]==20000 for j in jobs if j["block"]=="C16" and j["method"]=="original")


def test_q_main_reuses_exact_core_controls():
    jobs,spec=runner().load_plan()
    ids={j["job_id"] for j in jobs}
    reuse=spec["pruning"]["reused_q_controls"]
    assert len(reuse)==4
    assert all(k not in ids and v in ids for k,v in reuse.items())


def test_passive_report_runs_when_the_script_is_loaded_directly(tmp_path):
    r=runner()
    assert r.passive_report([],tmp_path)=={}
    assert (tmp_path/"passive_baselines.json").exists()
