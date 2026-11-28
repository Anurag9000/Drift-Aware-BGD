from scripts.track_b_fleet import available_mib, check_gate, resolve_binding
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
