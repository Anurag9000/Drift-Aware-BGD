"""Detector operating curves separate descriptive thresholds from learning."""
from dataclasses import replace
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.detector_operating_curve import (
    alarm_indices,detector_operating_curve,audit_completed_detector_curve,
)


def _signal():
    values=(0.,0.,.8,.9,0.,.9,0.,.1,.2,.1)
    rows=[{"step":i,"volatility":v,"rate_proxy":v,
           "surprise_z":v,"applied_volatility":v,
           "lagged_posterior_kl":None if i==1 else v}
          for i,v in enumerate(values,start=1)]
    transitions=[{"index":0,"start":2,"end":4,
                  "from_domain":0,"to_domain":1}]
    return rows,transitions


def test_rising_edge_detector_does_not_fire_continuously_above_threshold():
    values=[0.,0.,.8,.9,0.,.9,0.]
    assert alarm_indices(values,threshold=.5)==[3,6]
    assert alarm_indices(values,threshold=.5,cooldown=3)==[3]
    assert alarm_indices(values,threshold=.5,warmup=4)==[6]


def test_predeclared_threshold_grid_and_onset_sensitivity():
    rows,events=_signal()
    result=detector_operating_curve(rows,events,
        score="volatility",thresholds=(.5,1.),
        onset_tolerances=(0,10))
    assert result["sample_count"]==10
    assert len(result["operating_points"])==4
    assert not result["threshold_selection_allowed"]
    point=next(p for p in result["operating_points"]
               if p["threshold"]==.5 and p["onset_tolerance_batches"]==0)
    assert point["alarm_steps"]==[3,6]
    assert point["event_recall"]==1.
    assert point["mean_detection_delay"]==0.
    assert point["alarm_count"]==2
    assert point["event_precision"]==.5
    none=next(p for p in result["operating_points"]
              if p["threshold"]==1. and p["onset_tolerance_batches"]==0)
    assert none["alarm_count"]==0
    assert none["event_recall"]==0.


@pytest.mark.parametrize("score,threshold",[
    ("unregistered",.5),("volatility",0.),
    ("volatility",float("nan")),
])
def test_invalid_detector_controls_are_rejected(score,threshold):
    rows,events=_signal()
    with pytest.raises(ValueError):
        detector_operating_curve(rows,events,score=score,
            thresholds=(threshold,))


def test_missing_lagged_kl_is_not_fabricated_after_first_update():
    rows,events=_signal()
    rows[3]["lagged_posterior_kl"]=None
    with pytest.raises(ValueError,match="Missing causal"):
        detector_operating_curve(rows,events,score="lagged_posterior_kl",
                                 thresholds=(.5,))


def test_causal_prequential_signal_lag_never_uses_future_events():
    rows,events=_signal()
    left=detector_operating_curve(rows[:5],events,
        score="positive_surprise_z",thresholds=(.5,),
        onset_tolerances=(0,))
    extra=rows[:5]+[
        {"step":i,**{key:0. for key in (
            "volatility","rate_proxy","surprise_z",
            "applied_volatility","lagged_posterior_kl")}}
        for i in range(6,11)]
    right=detector_operating_curve(extra,events,
        score="positive_surprise_z",thresholds=(.5,),
        onset_tolerances=(0,))
    assert left["operating_points"][0]["alarm_steps"]==[3]
    assert right["operating_points"][0]["alarm_steps"]==[3]


def test_completed_run_curve_requires_valid_artifact_and_is_create_only(
        tmp_path,monkeypatch):
    from drift_aware_bgd import detector_operating_curve as module
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,
        scenario="stationary",num_domains=2,total_steps=10,
        transition_steps=0,batch_size=4))
    root=tmp_path/"run"
    root.mkdir()
    (root/"manifest.json").write_text(json.dumps({
        "config":cfg.as_dict(),"code_fingerprint":"a"*64,
        "evaluation_split":"validation"}))
    rows,_=_signal()
    (root/"prequential.jsonl").write_text("".join(
        json.dumps(x)+"\n" for x in rows))
    monkeypatch.setattr(module,"validate_run",
                        lambda _:{"valid":True,"source_code_matches_current":True})
    output=tmp_path/"curve.json"
    result=audit_completed_detector_curve(root,output,score="volatility",
        thresholds=(.5,))
    assert result["sample_count"]==10
    assert output.exists()
    with pytest.raises(FileExistsError):
        audit_completed_detector_curve(root,output,score="volatility",
                                       thresholds=(.5,))
