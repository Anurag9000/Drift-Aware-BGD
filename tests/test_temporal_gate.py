"""Causal time gating of BGD process-Q must be exact and resumable."""
from copy import deepcopy
from dataclasses import replace

import pytest

from drift_aware_bgd.config import DiffusionConfig,RunConfig
from drift_aware_bgd.temporal_gate import TemporalVolatilityGate
from drift_aware_bgd.temporal_audit import audit_temporal_volatility


def _outputs(mode,levels,**options):
    cfg=replace(DiffusionConfig(mode="proposal_selective"),
                temporal_gate=mode,**options)
    gate=TemporalVolatilityGate(cfg)
    return [gate.observe(level) for level in levels],gate


def test_identity_is_exact_original_detector_volatility():
    source=[0.,.2,.8,.1,1.,.6]
    values,gate=_outputs("identity",source)
    assert values==source
    assert gate.state_dict()["steps"]==len(source)


def test_ema_is_strictly_causal_with_exact_first_step_output():
    values,_=_outputs("ema",[.8,0.,1.],
                      temporal_ema_decay=.5)
    assert values==pytest.approx([.4,.2,.6])


def test_delay_injects_only_values_from_declared_previous_steps():
    values,_=_outputs("delay",[.1,.8,0.,.4,1.],
                      temporal_delay_steps=2)
    assert values==pytest.approx([0.,0.,.1,.8,0.])


def test_hysteresis_has_separate_activation_and_release_thresholds():
    values,_=_outputs("hysteresis",[.1,.7,.4,.15,.8],
                      temporal_on_threshold=.6,
                      temporal_off_threshold=.2)
    assert values==pytest.approx([0.,1.,1.,0.,1.])


def test_burst_has_fixed_duration_and_requires_rearm():
    values,_=_outputs("burst",[.8,.8,.8,.1,.8,.8,.8],
                      temporal_on_threshold=.6,
                      temporal_off_threshold=.2,
                      temporal_burst_steps=2)
    assert values==pytest.approx([1.,1.,0.,0.,1.,1.,0.])


@pytest.mark.parametrize("mode",[
    "identity","ema","delay","hysteresis","burst"])
def test_every_temporal_gate_resumes_with_identical_future_outputs(mode):
    cfg=replace(DiffusionConfig(mode="proposal_selective"),
                temporal_gate=mode,temporal_ema_decay=.4,
                temporal_delay_steps=3,
                temporal_on_threshold=.6,temporal_off_threshold=.2,
                temporal_burst_steps=3)
    levels=[0.,.7,.8,.3,.1,.9,.9,0.,.7,0.,1.]
    original=TemporalVolatilityGate(cfg)
    prefix=[original.observe(v) for v in levels[:5]]
    checkpoint=deepcopy(original.state_dict())
    resumed=TemporalVolatilityGate(cfg)
    resumed.load_state_dict(checkpoint)
    expected=[original.observe(v) for v in levels[5:]]
    observed=[resumed.observe(v) for v in levels[5:]]
    assert observed==expected
    assert resumed.state_dict()==original.state_dict()


def test_invalid_input_or_checkpoint_never_changes_gate_state():
    cfg=replace(DiffusionConfig(mode="proposal_selective"),
                temporal_gate="delay",temporal_delay_steps=2)
    gate=TemporalVolatilityGate(cfg)
    gate.observe(.3)
    saved=deepcopy(gate.state_dict())
    with pytest.raises(ValueError):
        gate.observe(float("nan"))
    assert gate.state_dict()==saved
    bad=deepcopy(saved)
    bad["delay_queue"]=[.2,1.8]
    with pytest.raises(ValueError):
        gate.load_state_dict(bad)
    assert gate.state_dict()==saved
    bad=deepcopy(saved)
    bad["mode"]="ema"
    with pytest.raises(ValueError,match="protocol mismatch"):
        gate.load_state_dict(bad)
    assert gate.state_dict()==saved


def test_independent_replay_reconstructs_every_applied_q_signal():
    cfg=replace(DiffusionConfig(mode="proposal_selective"),
                temporal_gate="ema",temporal_ema_decay=.5)
    gate=TemporalVolatilityGate(cfg)
    rows=[]
    for step,v in enumerate([.2,.8,0.,.9,.2],start=1):
        out=gate.observe(v)
        rows.append({
            "step":step,"volatility":v,"rate_proxy":0.,
            "temporal_gate_mode":"ema",
            "temporal_output_volatility":out,
            "applied_volatility":out,
        })
    report=audit_temporal_volatility(
        rows,cfg,{"temporal_gate_state":gate.state_dict()})
    assert report["valid"] and not report["problems"]
    corrupted=deepcopy(rows)
    corrupted[2]["temporal_output_volatility"]+=.02
    diagnosis=audit_temporal_volatility(
        corrupted,cfg,{"temporal_gate_state":gate.state_dict()})
    assert not diagnosis["valid"]
    assert any("replay mismatch" in x for x in diagnosis["problems"])


def test_temporal_policies_are_not_valid_for_oracle_or_disabled_detector():
    cfg=RunConfig()
    cfg=replace(cfg,diffusion=replace(cfg.diffusion,
        mode="oracle",temporal_gate="ema"))
    with pytest.raises(ValueError,match="Temporal Q gates require"):
        cfg.validate()
    cfg=replace(cfg,diffusion=replace(cfg.diffusion,
        mode="proposal_selective",temporal_gate="ema"))
    with pytest.raises(ValueError,match="Temporal Q gates require"):
        cfg.validate()


def test_temporal_gate_parameter_domains_are_validated():
    with pytest.raises(ValueError,match="Invalid temporal"):
        replace(DiffusionConfig(),temporal_ema_decay=1.).validate()
    with pytest.raises(ValueError,match="Invalid temporal"):
        replace(DiffusionConfig(),temporal_off_threshold=.9,
                temporal_on_threshold=.8).validate()
    with pytest.raises(ValueError):
        replace(DiffusionConfig(),temporal_burst_steps=0).validate()
