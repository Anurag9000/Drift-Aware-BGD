"""Verify passive scoring is scenario-correct and strictly causal."""
import json
from dataclasses import replace
from pathlib import Path
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.passive_detectors import replay_passive, _replay_standard_volatility
from drift_aware_bgd.schedule import make_schedule


def _make_paper_trace(tmp_path, scenario):
    base = RunConfig()
    cfg = replace(base, stream=replace(base.stream, name="synthetic",
                  num_domains=2, scenario=scenario, total_steps=30,
                  transition_steps=2, batch_size=8, validation_size=0))
    root = tmp_path/scenario
    root.mkdir()
    (root/"manifest.json").write_text(json.dumps({
        "config":cfg.as_dict(), "config_digest":cfg.digest(),
        "code_fingerprint":"f"*64, "evaluation_split":"validation",
        "status":"completed",
    }))
    (root/"prequential.jsonl").write_text(
        "".join(json.dumps({"step":i+1,"prequential_nll":1.0})+"\n"
                for i in range(cfg.stream.total_steps)))
    return root,cfg


@pytest.mark.parametrize("scenario",[
    "stationary","recurrence","pulse","rapid_switch","paper_profile",
])
def test_passive_uses_correct_environment_schedule(monkeypatch,tmp_path,scenario):
    root,cfg = _make_paper_trace(tmp_path,scenario)
    monkeypatch.setattr(
        "drift_aware_bgd.experiments.validate_run",
        lambda _: {"valid":True,"problems":[]})
    report = replay_passive(root, detector="page_hinkley")
    assert report["scenario"] == scenario
    assert report["metrics"]["transition_count"] == len(
        make_schedule(cfg.stream).transitions())


def test_invalid_artifacts_must_not_be_scored(tmp_path):
    with pytest.raises((ValueError, OSError)):
        replay_passive(tmp_path, detector="page_hinkley")


def test_conflict_from_current_update_never_enters_current_decision():
    from drift_aware_bgd.config import DetectorConfig
    from drift_aware_bgd.detector import VolatilityDetector
    d1 = VolatilityDetector(DetectorConfig(
        warmup_steps=2, use_gradient_conflict=True))
    d2 = VolatilityDetector(DetectorConfig(
        warmup_steps=2, use_gradient_conflict=True))
    observations=[{"prequential_nll":1.0,"gradient_conflict":0.0},
                  {"prequential_nll":1.0,"gradient_conflict":0.0},
                  {"prequential_nll":1.0,"gradient_conflict":0.0},
                  {"prequential_nll":1.0,"gradient_conflict":1.0}]
    other=[dict(r) for r in observations]
    other[-1]["gradient_conflict"]=0.0
    def collect(detector,rows):
        previous=None
        out=[]
        for row in rows:
            alarm, previous = _replay_standard_volatility(detector,row,previous)
            out.append((alarm,detector.volatility))
        return out
    assert collect(d1,observations)==collect(d2,other)
