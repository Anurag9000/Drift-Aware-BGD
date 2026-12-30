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
    from drift_aware_bgd.provenance import source_fingerprint
    fingerprint=source_fingerprint()
    manifest={"target_type":"independent_stationary_reference",
              "split":"validation", "code_fingerprint":fingerprint,
              "reference_optimizer":"bgd",
              "reference_optimizer_config":cfg.bgd.__dict__,
              "reference_model_config":cfg.model.__dict__,
              "reference_steps":10,
              "protocol":protocol_keys(cfg),
              "targets":{str(i):0.7 for i in range(cfg.stream.num_domains)},
              "references":[{"domain":i,"code_fingerprint":fingerprint,
                             "config_digest":"0"*64,
                             "reference_manifest_sha256":"1"*64,
                             "reference_evaluations_sha256":"2"*64,
                             "validation_accuracy":0.7}
                            for i in range(cfg.stream.num_domains)]}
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


def test_adaptation_reference_source_mismatch_fails_closed(tmp_path):
    from drift_aware_bgd.provenance import source_fingerprint
    cfg=RunConfig()
    report={"target_type":"independent_stationary_reference",
            "split":"validation","code_fingerprint":"f"*64,
            "reference_optimizer":"bgd",
            "protocol":protocol_keys(cfg),
            "targets":{str(i):.7 for i in range(cfg.stream.num_domains)},
            "references":[{"domain":i,"code_fingerprint":"f"*64}
                          for i in range(cfg.stream.num_domains)]}
    path=tmp_path/"old.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different code revision"):
        load_adaptation_targets(path,cfg)


def test_reference_target_rejects_changed_training_split(tmp_path):
    cfg=RunConfig()
    from drift_aware_bgd.provenance import source_fingerprint
    fp=source_fingerprint()
    report={
        "target_type":"independent_stationary_reference",
        "split":"validation","code_fingerprint":fp,
        "reference_optimizer":"bgd",
        "reference_optimizer_config":cfg.bgd.__dict__,
        "reference_model_config":cfg.model.__dict__,
        "reference_steps":10,
        "protocol":protocol_keys(cfg),
        "targets":{str(i):.7 for i in range(cfg.stream.num_domains)},
        "references":[{"domain":i,"code_fingerprint":fp,
                       "config_digest":"0"*64,
                       "reference_manifest_sha256":"1"*64,
                       "reference_evaluations_sha256":"2"*64,
                       "validation_accuracy":.7}
                       for i in range(cfg.stream.num_domains)],
    }
    out=tmp_path/"targets.json"
    out.write_text(json.dumps(report))
    alt=replace(cfg,stream=replace(cfg.stream,training_seed=cfg.stream.training_seed+1))
    with pytest.raises(ValueError,match="protocol mismatch"):
        load_adaptation_targets(out,alt)


def test_directory_of_targets_selects_the_document_for_each_seed(tmp_path):
    """run-plan passes one path for every job, and targets are per seed."""
    from drift_aware_bgd.provenance import source_fingerprint
    fp=source_fingerprint()
    base=RunConfig()
    seeds=[replace(base,stream=replace(base.stream,training_seed=s))
           for s in (41,42)]
    for cfg,value in zip(seeds,(.7,.8)):
        domains=range(cfg.stream.num_domains)
        (tmp_path/f"seed{cfg.stream.training_seed}.json").write_text(json.dumps({
            "target_type":"independent_stationary_reference",
            "split":"validation","code_fingerprint":fp,
            "reference_optimizer":"bgd",
            "reference_optimizer_config":cfg.bgd.__dict__,
            "reference_model_config":cfg.model.__dict__,
            "reference_steps":10,"protocol":protocol_keys(cfg),
            "targets":{str(i):value for i in domains},
            "references":[{"domain":i,"code_fingerprint":fp,
                           "config_digest":"0"*64,
                           "reference_manifest_sha256":"1"*64,
                           "reference_evaluations_sha256":"2"*64,
                           "validation_accuracy":value} for i in domains]}))
    assert load_adaptation_targets(tmp_path,seeds[0])[0]==.7
    assert load_adaptation_targets(tmp_path,seeds[1])[0]==.8
    other=replace(base,stream=replace(base.stream,training_seed=43))
    with pytest.raises(ValueError,match="exactly one"):
        load_adaptation_targets(tmp_path,other)
