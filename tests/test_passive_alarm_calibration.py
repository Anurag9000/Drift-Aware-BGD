"""Passive detector threshold calibration and independent stationarity audits."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import passive_alarm_calibration as calibration


def _fake_sources(monkeypatch):
    monkeypatch.setattr(calibration,"source_fingerprint",lambda:"a"*64)
    def fake_source(path,*,role):
        seed=int(str(path).rsplit("_",1)[-1])
        return {"path":str(path),"seed":seed,"training_seed":seed+100000,
            "code_fingerprint":"a"*64,"protocol":{"fixed":"source"},
            "steps":1000,"values":[1.0]*1000,
            "trace_sha256":"b"*64}
    monkeypatch.setattr(calibration,"_trace_source",fake_source)


def test_stationary_threshold_selection_and_independent_audit(tmp_path,monkeypatch):
    _fake_sources(monkeypatch)
    fit=calibration.freeze_passive_alarm_threshold(
        ["source_9703","source_9704","source_9705"],
        str(tmp_path/"frozen.json"),detector="page_hinkley",
        candidates=(2.,5.,10.))
    assert fit["source_count"]==3
    assert fit["selected"]["threshold"]==2.
    assert fit["status"]=="validation_selected_not_yet_independently_audited"
    outcome=calibration.audit_passive_alarm_threshold(
        str(tmp_path/"frozen.json"),["source_9706","source_9707"],
        str(tmp_path/"audit.json"))
    assert outcome["independent_audit_passed"]
    assert outcome["source_steps"]==2000
    assert outcome["calibration_sha256"]


def test_no_arbitrary_threshold_if_stationary_fpr_target_fails(tmp_path,monkeypatch):
    _fake_sources(monkeypatch)
    monkeypatch.setattr(calibration,"_simulate",lambda values,method,threshold,params:[1,2,3])
    with pytest.raises(ValueError,match="No passive detector threshold"):
        calibration.freeze_passive_alarm_threshold(
            ["source_9703","source_9704","source_9705"],
            str(tmp_path/"fail.json"),detector="bocpd",
            candidates=(.1,.5,.9),target_fpr=.5)
    assert not (tmp_path/"fail.json").exists()


def test_audit_does_not_reuse_calibration_seeds(tmp_path,monkeypatch):
    _fake_sources(monkeypatch)
    calibration.freeze_passive_alarm_threshold(
        ["source_9703","source_9704","source_9705"],
        str(tmp_path/"cal.json"),detector="page_hinkley",
        candidates=(2.,5.))
    with pytest.raises(ValueError,match="reused"):
        calibration.audit_passive_alarm_threshold(
            str(tmp_path/"cal.json"),["source_9703","source_9707"],
            str(tmp_path/"bad.json"))


def _manifest(tmp_path,scenario="balanced",split="validation"):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,scenario=scenario,
                      transition_steps=0,num_domains=2,total_steps=6,
                      batch_size=4,training_seed=9703),
                seed=9703)
    root=tmp_path/"stationary_input"
    root.mkdir()
    (root/"manifest.json").write_text(json.dumps({
        "config":cfg.as_dict(),"config_digest":cfg.digest(),
        "evaluation_split":split,"code_fingerprint":"a"*64}))
    (root/"prequential.jsonl").write_text("".join(
        json.dumps({"step":i,"prequential_nll":1.})+"\n"
        for i in range(1,7)))
    return root


def test_change_streams_and_confirmatory_test_split_refused(tmp_path,monkeypatch):
    monkeypatch.setattr(calibration,"validate_run",lambda _:{"valid":True})
    monkeypatch.setattr(calibration,"source_fingerprint",lambda:"a"*64)
    root=_manifest(tmp_path,scenario="balanced")
    with pytest.raises(ValueError,match="stationary"):
        calibration._trace_source(root,role="detector_threshold")
    other=tmp_path/"other"
    other.mkdir()
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,
        scenario="stationary",transition_steps=0,
        num_domains=2,total_steps=6,training_seed=9704),seed=9704)
    (other/"manifest.json").write_text(json.dumps({
        "config":cfg.as_dict(),"config_digest":cfg.digest(),
        "evaluation_split":"test","code_fingerprint":"a"*64}))
    with pytest.raises(ValueError,match="Test-set"):
        calibration._trace_source(other,role="detector_threshold")


def test_unsupported_passive_parameters_and_probability_thresholds_rejected(tmp_path):
    with pytest.raises(ValueError,match="Unrecognized"):
        calibration.freeze_passive_alarm_threshold(
            ["a"],str(tmp_path/"bad.json"),detector="bocpd",
            candidates=(.5,),parameters={"unknown_control":1})
    with pytest.raises(ValueError,match="below one"):
        calibration.freeze_passive_alarm_threshold(
            ["a"],str(tmp_path/"bad2.json"),detector="bocpd",
            candidates=(1.5,))
