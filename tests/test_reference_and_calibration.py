from pathlib import Path
import json
import pytest
from drift_aware_bgd.reference_sources import fetch_reference, REFERENCES
from drift_aware_bgd.calibration import freeze_constant_level_from_validation

def test_reference_commit_pins_are_valid_sha():
    for method, source in REFERENCES.items():
        assert len(source["commit"]) == 40
        assert source["integrated"] is False
        assert not fetch_reference(method, run_git=False)["downloaded"]

def test_calibration_rejects_test_data(tmp_path):
    run = tmp_path/"test"
    run.mkdir()
    (run/"manifest.json").write_text(json.dumps({
        "evaluation_split":"test", "status":"completed", "config_digest":"example",
        "config":{"bgd":{"optimizer":"bgd"}}}))
    with pytest.raises(ValueError, match="validation"):
        freeze_constant_level_from_validation(run, tmp_path/"output.json")
