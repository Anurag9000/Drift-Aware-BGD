from dataclasses import replace
import json
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.detector_calibration import load_detector_calibration


def test_legacy_calibration_is_explicitly_training_stream(tmp_path):
    cfg=RunConfig()
    report={
        "calibration_kind":"stationary_training_stream_false_alarm",
        "split":"validation",
        "calibration_observation_source":"training_stream_prequential_nll",
        "uses_heldout_validation_examples":False,
        "independent_example_holdout":False,
        "protocol":{
            "dataset":cfg.stream.name,
            "num_domains":cfg.stream.num_domains,
            "batch_size":cfg.stream.batch_size,
            "severity":cfg.stream.severity,
            "validation_size":cfg.stream.validation_size,
            "model":cfg.model.__dict__,
            "prediction_samples":cfg.bgd.prediction_samples,
        },
        "detector":cfg.detector.__dict__,
    }
    path=tmp_path/"old_style.json"
    path.write_text(json.dumps(report))
    assert load_detector_calibration(path,cfg).mode=="ema"
    report["uses_heldout_validation_examples"]=True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="provenance"):
        load_detector_calibration(path,cfg)


def test_old_misleading_label_is_rejected(tmp_path):
    cfg=RunConfig()
    artifact={"calibration_kind":"stationary_validation_false_alarm"}
    path=tmp_path/"improper.json"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError,match="provenance-explicit"):
        load_detector_calibration(path,cfg)
