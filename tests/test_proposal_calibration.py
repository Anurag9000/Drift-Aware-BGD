"""Stationary validation calibration constraints."""
import json
import pytest
from drift_aware_bgd.proposal_calibration import fit_cusum_calibration


def make_run(root, scenario="stationary", split="validation",
             diffusion="none", backend="original"):
    path = root/"source"
    path.mkdir()
    manifest = {"config": {"stream": {"scenario": scenario},
                           "diffusion": {"mode": diffusion},
                           "bgd": {"backend": backend},
                           "detector": {"mode": "proposal_cusum", "enabled": False}},
                "evaluation_split": split, "config_digest": "frozen"}
    (path/"manifest.json").write_text(json.dumps(manifest))
    with (path/"prequential.jsonl").open("w") as f:
        for i in range(32):
            f.write(json.dumps({"prequential_nll": 1+i/100,
                "lagged_posterior_kl": .1+i/1000,
                "lagged_gradient_conflict": .03+i/10000})+"\n")
    return path


def test_fit_and_refuse_overwrite(tmp_path):
    source = make_run(tmp_path)
    dest = str(tmp_path/"cal.json")
    result = fit_cusum_calibration([str(source)], dest, min_observations=16)
    assert result["n_observations"] == 32
    assert result["calibration"]["surprise"]["median"] == pytest.approx(1.155)
    with pytest.raises(FileExistsError):
        fit_cusum_calibration([str(source)], dest, min_observations=16)


@pytest.mark.parametrize("kwargs", [
    {"scenario": "balanced"}, {"split": "test"},
    {"diffusion": "proposal_selective"}, {"backend": "independent"}
])
def test_reject_invalid_reference(tmp_path, kwargs):
    source = make_run(tmp_path, **kwargs)
    with pytest.raises(ValueError):
        fit_cusum_calibration([str(source)], str(tmp_path/"cal.json"),
                              min_observations=16)
