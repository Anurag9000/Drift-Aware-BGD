from dataclasses import replace
from pathlib import Path
import json
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.reference_targets import protocol_keys, load_adaptation_targets

def test_stationary_domain_is_configured_and_validated():
    base=RunConfig()
    cfg=replace(base.stream,scenario="stationary",stationary_domain=3,
                total_steps=30,transition_steps=0)
    cfg.validate()
    from drift_aware_bgd.schedule import make_schedule
    schedule=make_schedule(cfg)
    assert schedule.exposure_counts()==[0,0,0,30*cfg.batch_size,0]
    with pytest.raises(ValueError):
        replace(cfg,stationary_domain=10).validate()

def test_adaptation_target_contract_disallows_test_and_mismatched_domains(tmp_path):
    cfg=RunConfig()
    manifest={"target_type":"independent_stationary_reference",
              "split":"validation","protocol":protocol_keys(cfg),
              "targets":{str(i):0.7 for i in range(cfg.stream.num_domains)}}
    path=tmp_path/"targets.json"
    path.write_text(json.dumps(manifest))
    assert len(load_adaptation_targets(path,cfg))==cfg.stream.num_domains
    manifest["split"]="test"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="validation"):
        load_adaptation_targets(path,cfg)
    manifest["split"]="validation"
    path.write_text(json.dumps(manifest))
    other=replace(cfg,stream=replace(cfg.stream,severity="mild"))
    with pytest.raises(ValueError,match="protocol mismatch"):
        load_adaptation_targets(path,other)


def test_stationary_reference_supports_continuous_rotation_endpoints():
    cfg=RunConfig()
    for name in ("continuous_rotation","synthetic_rotation"):
        stream=replace(cfg.stream,scenario="stationary",name=name,
                       num_domains=2,total_steps=20,transition_steps=0)
        stream.validate()
        from drift_aware_bgd.schedule import make_schedule
        assert make_schedule(stream).exposure_counts()==[20*stream.batch_size,0]
