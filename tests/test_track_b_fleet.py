from scripts.track_b_fleet import available_mib, check_gate, resolve_binding, Controller, profile_identity_matches
import pytest
import importlib
import os
from pathlib import Path
import sys

def test_remote_worker_pins_imports_to_its_checkout():
    module=importlib.import_module("scripts.track_b_worker")
    source=str((Path(module.ROOT)/"src").resolve())
    assert sys.path[0]==source
    assert os.environ["PYTHONPATH"].split(os.pathsep)[0]==source

def test_manifest_config_comparison_normalizes_json_tuple_lists():
    from scripts.track_b_worker import runtime_config_matches
    expected={"stream":{"rotation_angles":(0.0,90.0)},"seed":17,
              "output_dir":"results/track_b/job"}
    serialized={"seed":17,"stream":{"rotation_angles":[0.0,90.0]},
                "output_dir":"/tmp/attempt/run"}
    assert runtime_config_matches(expected,serialized,"/tmp/attempt/run")
    assert not runtime_config_matches(expected,serialized,"/tmp/other/run")
    serialized["seed"]=18
    assert not runtime_config_matches(expected,serialized,"/tmp/attempt/run")

def test_profile_receipt_survives_coordinator_only_commit_change():
    measured={"commit":"58faf54","ledger":"L","package":"P","worker":"W"}
    current={"commit":"fb970e9","ledger":"L","package":"P","worker":"W"}
    assert profile_identity_matches(measured,current)
    current["worker"]="different"
    assert not profile_identity_matches(measured,current)

def test_inventory_reconciliation_preserves_reviewed_scientific_failure():
    controller=object.__new__(Controller)
    aid="a0003-repeat"
    controller.hosts={}
    controller.inventory={"mtech":[{"job_id":"unstable","attempt_id":aid,
        "request":{"mode":"production","gpu_uuid":"GPU-A","job":{"profile":"mlp"},
                   "identity":{"ledger":"L"}},
        "status":{"state":"EXECUTION_FAILURE","child_pid":7}}]}
    controller.jobs={"unstable":{}}
    controller.states={"unstable":{"state":"SCIENTIFIC_FAILURE","attempt_id":aid,
        "reviewed_attempt":aid,"host":"mtech","attempts":[{"attempt_id":aid}],
        "reason":"same failure on three devices"}}
    controller.state={"ledger_sha256":"L","reserve_overrides":{}}
    controller.errors={}
    controller.save=lambda:None
    controller.reconcile_inventory(only=[])
    assert controller.states["unstable"]["state"]=="SCIENTIFIC_FAILURE"

def test_admission_pending_growth_not_double_counted():
    gpu={"uuid":"GPU-A","free_mib":5000}
    apps=[{"uuid":"GPU-A","pid":7,"used_mib":800}]
    active=[{"gpu_uuid":"GPU-A","reserve_mib":1000,"child_pid":7},
            {"gpu_uuid":"GPU-A","reserve_mib":1200,"child_pid":None}]
    assert available_mib(gpu,apps,active,{},512)==3088

def test_gate_does_not_release_failed_or_missing_calibration():
    job={"depends_on":["a"],"gate":{"kind":"cifar_competence",
        "minimum_mean_accuracy":.5,"minimum_individual_accuracy":.4}}
    assert check_gate(job,{"a":{"state":"PENDING"}})[0]=="WAIT"
    assert check_gate(job,{"a":{"state":"SCIENTIFIC_FAILURE"}})[0]=="BLOCKED_DEPENDENCY"
    assert check_gate(job,{"a":{"state":"VERIFIED_COMPLETE","result":{"final_seen_accuracy":.3}}})[0]=="BLOCKED_GATE"
    assert check_gate(job,{"a":{"state":"VERIFIED_COMPLETE","result":{"final_seen_accuracy":.7}}})[0]=="READY"

def test_sgd_binding_requires_independent_receipt():
    job={"config":{"bgd":{"point_lr":.03}},"binding":{"source_job":"a","warmup_steps":200}}
    with pytest.raises(ValueError):resolve_binding(job,{"a":{"result":{}}})
    bound,receipt=resolve_binding(job,{"a":{"result":{"sgd_binding":{
        "point_lr":.1,"source_job":"a","warmup_steps":200}}}})
    assert bound["config"]["bgd"]["point_lr"]==.1
    assert job["config"]["bgd"]["point_lr"]==.03


def test_fleet_admission_spreads_across_all_five_gpus(tmp_path):
    controller=object.__new__(Controller)
    controller.fleet={"minimum_available_ram_mib":2048,"minimum_free_disk_mib":20480,
                      "minimum_gpu_headroom_mib":512}
    specs=[("mtech",0,"M",32768,24000),("v100",0,"V",32768,12000),
           ("iiitd",0,"L",46068,28000),("h100",0,"H0",95830,60000),
           ("h100",1,"H1",95830,53000)]
    controller.hosts={}
    controller.probes={}
    controller.inventory={}
    controller.profiles={}
    controller.states={}
    controller.state={"reserve_overrides":{}}
    for host,index,uuid,total,free in specs:
        controller.hosts.setdefault(host,{"gpu_indices":[]})["gpu_indices"].append(index)
        p=controller.probes.setdefault(host,{"ram":{"MemAvailable":1000000},
            "disk_free_mib":1000000,"apps":[],"gpus":[]})
        p["gpus"].append({"index":index,"uuid":uuid,"total_mib":total,"free_mib":free})
        controller.profiles[f"{host}|{uuid}|family"]={"reserve_mib":2000}
    controller.inventory={name:[] for name in controller.hosts}
    job={"job_id":"sim","profile":"family"}
    selected=[]
    for i in range(5):
        placement=controller.placement(job)
        assert placement is not None
        _,host,gpu,reserve=placement
        selected.append((host,gpu))
        controller.states[f"job-{i}"]={"state":"RUNNING","host":host,
            "gpu_uuid":gpu,"reserve_mib":reserve,"child_pid":None}
    assert len(set(selected))==5
    # With every device holding one reservation, the larger H100 still has
    # enough measured capacity to take another distinct eligible job.
    placement=controller.placement(job)
    assert placement is not None
    assert placement[1:3] in {("h100","H0"),("h100","H1")}


def test_fleet_admission_routes_documented_unstable_seeds_away_from_gpu():
    controller=object.__new__(Controller)
    controller.fleet={"minimum_available_ram_mib":2048,"minimum_free_disk_mib":20480,
        "minimum_gpu_headroom_mib":512,"gpu_training_seed_exclusions":{
            "H0":{"training_seeds":[9711,9715],"reason":"reproduced early numerical divergence"}}}
    controller.hosts={"v100":{"gpu_indices":[0]},"h100":{"gpu_indices":[0]}}
    controller.probes={"v100":{"ram":{"MemAvailable":100000},"disk_free_mib":100000,
        "apps":[],"gpus":[{"index":0,"uuid":"V0","total_mib":32768,"free_mib":30000}]},
        "h100":{"ram":{"MemAvailable":100000},"disk_free_mib":100000,"apps":[],
        "gpus":[{"index":0,"uuid":"H0","total_mib":95830,"free_mib":90000}]}}
    controller.inventory={"v100":[],"h100":[]};controller.profiles={
        "v100|V0|family":{"reserve_mib":2000},"h100|H0|family":{"reserve_mib":2000}}
    controller.states={};controller.state={"reserve_overrides":{}}
    risky={"job_id":"risky","profile":"family","config":{"seed":9711,
        "stream":{"training_seed":9711}}}
    safe={"job_id":"safe","profile":"family","config":{"seed":9712,
        "stream":{"training_seed":9712}}}
    assert controller.placement(risky)[1:3]==("v100","V0")
    assert controller.placement(safe)[1:3]==("h100","H0")


def test_campaign_state_survives_coordinator_restart(tmp_path):
    fleet={"hosts":[]}
    jobs={"j":{"job_id":"j"}}
    path=tmp_path/"state.json"
    first=Controller(fleet,jobs,path)
    first.states["j"].update(state="RETRY_READY",reason="verified correction")
    first.save()
    first.lock.close()
    second=Controller(fleet,jobs,path)
    assert second.states["j"]["state"]=="RETRY_READY"
    second.lock.close()


def test_uncertain_ssh_launch_retries_same_attempt_on_same_host(tmp_path,monkeypatch):
    import scripts.track_b_fleet as fleet_module
    controller=object.__new__(Controller)
    controller.path=tmp_path/"state.json"
    job={"job_id":"j","profile":"family","runner":"bgd","config":{},
         "eval_split":"validation"}
    controller.jobs={"j":job}
    controller.states={"j":{"state":"PENDING","attempts":[]}}
    controller.state={"ledger_sha256":"ledger","jobs":controller.states,"events":[]}
    controller.hosts={"h":{"name":"h","state_root":"/runtime","data_root":"/data"}}
    controller.fleet={}
    controller.probes={"h":{"identity":{"commit":"commit","ledger":"ledger"}}}
    controller.inventory={"h":[]}
    calls=[]
    def fake_remote(host,action,*args,payload=None,**kwargs):
        calls.append((host["name"],action,payload))
        if len(calls)==1:
            raise TimeoutError("response lost after possible launch")
        return {"state":"STARTING","supervisor_pid":123}
    monkeypatch.setattr(fleet_module,"remote",fake_remote)
    controller.launch(job,((0,0),"h","GPU-1",2048))
    aid=controller.states["j"]["attempt_id"]
    assert controller.states["j"]["state"]=="CLAIMED"
    controller.reconcile_claims()
    assert controller.states["j"]["state"]=="STARTING"
    assert [(x[0],x[1]) for x in calls]==[("h","start"),("h","start")]
    assert all(x[2]["attempt_id"]==aid for x in calls)


def test_oom_inventory_raises_reservation_and_prioritizes_retry(tmp_path,monkeypatch):
    import scripts.track_b_fleet as fleet_module
    controller=object.__new__(Controller)
    controller.path=tmp_path/"state.json"
    job={"job_id":"j","profile":"family"}
    request={"mode":"production","job":job,"attempt_id":"a1","gpu_uuid":"GPU-1",
             "reserve_mib":2000,"identity":{"ledger":"ledger"}}
    controller.jobs={"j":job}
    controller.states={"j":{"state":"RUNNING","attempt_id":"a1","host":"h","attempts":[]}}
    controller.state={"ledger_sha256":"ledger","jobs":controller.states,
                      "reserve_overrides":{},"events":[]}
    controller.hosts={"h":{"name":"h"}}
    controller.errors={}
    controller.inventory={}
    attempt={"job_id":"j","attempt_id":"a1","request":request,
             "status":{"state":"RESOURCE_FAILURE","child_pid":7}}
    monkeypatch.setattr(fleet_module,"remote",lambda *a,**k:[attempt])
    controller.reconcile_inventory()
    assert controller.states["j"]["state"]=="RETRY_READY"
    assert controller.state["reserve_overrides"]["h|GPU-1|family"]>=2512


def test_duplicate_live_attempts_require_audit(tmp_path,monkeypatch):
    import scripts.track_b_fleet as fleet_module
    controller=object.__new__(Controller)
    controller.path=tmp_path/"state.json"
    job={"job_id":"j","profile":"family"}
    controller.jobs={"j":job}
    controller.states={"j":{"state":"PENDING","attempts":[]}}
    controller.state={"ledger_sha256":"ledger","jobs":controller.states,"events":[]}
    controller.hosts={"h1":{"name":"h1"},"h2":{"name":"h2"}}
    controller.errors={}
    controller.inventory={}
    def attempt(aid,gpu):
        return {"job_id":"j","attempt_id":aid,"request":{"mode":"production",
            "job":job,"gpu_uuid":gpu,"reserve_mib":1000,"identity":{"ledger":"ledger"}},
            "status":{"state":"RUNNING","child_pid":1}}
    inventories={"h1":[attempt("a1","GPU-1")],"h2":[attempt("a2","GPU-2")]}
    monkeypatch.setattr(fleet_module,"remote",lambda h,*a,**k:inventories[h["name"]])
    controller.reconcile_inventory()
    assert controller.states["j"]["state"]=="NEEDS_AUDIT"


def test_numeric_summaries_include_range_and_keep_missing_values_missing():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    try:
        from run_track_b_auxiliary import descriptive
    finally:
        sys.path.pop(0)
    summary=descriptive([1.0,None,3.0])
    assert summary=={"n":2,"mean":2.0,"median":2.0,"std":pytest.approx(2**.5),
                     "minimum":1.0,"maximum":3.0}
    assert descriptive([None])=={"n":0,"mean":None,"median":None,"std":None,
                                 "minimum":None,"maximum":None}


def test_auxiliary_collection_accepts_revalidated_summary_hash_shape():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    try:
        from run_track_b_auxiliary import recorded_summary_sha256
    finally:
        sys.path.pop(0)
    assert recorded_summary_sha256({"summary_sha256":"direct"})=="direct"
    assert recorded_summary_sha256({"result":{"summary_sha256":"reviewed"}})=="reviewed"
    assert recorded_summary_sha256({"result":{}}) is None


def test_floating_point_exception_is_not_auto_promoted_to_scientific_failure(tmp_path):
    from scripts.track_b_worker import classify_failure
    run=tmp_path/"run"
    run.mkdir()
    (run/"failure.json").write_text('{"type":"FloatingPointError"}')
    log=tmp_path/"train.log"
    log.write_text("FloatingPointError: nonfinite loss")
    state,record=classify_failure(run,log)
    assert state=="EXECUTION_FAILURE"
    assert record["type"]=="FloatingPointError"


def test_cuda_oom_is_classified_as_resource_failure(tmp_path):
    from scripts.track_b_worker import classify_failure
    run=tmp_path/"run"
    run.mkdir()
    log=tmp_path/"train.log"
    log.write_text("CUDA out of memory")
    assert classify_failure(run,log)[0]=="RESOURCE_FAILURE"
