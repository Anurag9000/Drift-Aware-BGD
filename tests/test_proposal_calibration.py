"""Stationary validation calibration constraints."""
import json
import pytest
from drift_aware_bgd.proposal_calibration import fit_cusum_calibration


def make_run(root, scenario="stationary", split="validation",
             diffusion="none", backend="original", warmup_steps=0):
    path = root/"source"
    path.mkdir()
    from drift_aware_bgd.provenance import source_fingerprint
    fingerprint = source_fingerprint()
    from drift_aware_bgd.config import RunConfig
    import hashlib
    cfg = RunConfig().as_dict()
    cfg["seed"] = 9701
    cfg["stream"].update({
        "scenario": scenario, "total_steps": 32, "training_seed": 9701,
    })
    cfg["diffusion"]["mode"] = diffusion
    cfg["bgd"].update({"backend": backend, "optimizer": "bgd"})
    cfg["model"].update({"source_architecture": "original",
                         "initialization": "legacy_xavier"})
    cfg["detector"].update({"mode": "proposal_cusum", "enabled": False,
                            "warmup_steps": warmup_steps})
    digest = hashlib.sha256(json.dumps(
        cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    manifest = {"config": cfg, "evaluation_split": split,
                "config_digest": digest,
                "status": "completed", "code_fingerprint": fingerprint}
    (path/"manifest.json").write_text(json.dumps(manifest))
    (path/"summary.json").write_text(json.dumps(
        {"status": "completed", "completed_steps": 32,
         "code_fingerprint": fingerprint}))
    with (path/"prequential.jsonl").open("w") as f:
        for i in range(32):
            f.write(json.dumps({"step": i+1, "prequential_nll": 1+i/100,
                "lagged_posterior_kl": .1+i/1000,
                "lagged_gradient_conflict": .03+i/10000})+"\n")
    return path


def test_fit_and_refuse_overwrite(tmp_path):
    source = make_run(tmp_path)
    dest = str(tmp_path/"cal.json")
    result = fit_cusum_calibration([str(source)], dest, min_observations=16)
    assert result["n_observations"] == 32
    assert result["code_fingerprint"] == result["sources"][0]["code_fingerprint"]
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



def test_partial_or_incomplete_reference_rejected(tmp_path):
    source = make_run(tmp_path)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "partial"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        fit_cusum_calibration([str(source)], str(tmp_path/"cal.json"),
                              min_observations=16)



def test_stationary_normalizer_uses_only_post_warmup_evidence(tmp_path):
    run=make_run(tmp_path,warmup_steps=10)
    frozen=fit_cusum_calibration([str(run)],str(tmp_path/"postwarmup.json"),
                                  min_observations=20)
    assert frozen["n_observations"] == 22
    assert frozen["sources"][0]["excluded_warmup_steps"] == 10
    # Source NLL values 1.10 ... 1.31. Median is 1.205.
    assert frozen["calibration"]["surprise"]["median"] == pytest.approx(1.205)


def test_stationary_normalizer_rejects_manifest_config_tampering(tmp_path):
    run=make_run(tmp_path)
    manifest=run/"manifest.json"
    obj=json.loads(manifest.read_text())
    obj["config"]["seed"]=999
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="digest mismatch"):
        fit_cusum_calibration([str(run)],str(tmp_path/"frozen.json"),
                              min_observations=16)


def test_frozen_signal_policy_records_leak_and_anti_windup(tmp_path):
    source = make_run(tmp_path)
    result = fit_cusum_calibration([str(source)], str(tmp_path/"cal.json"),
                                   min_observations=16)
    assert result["signal_policy"]["cusum_leak"] == 1.0
    assert result["signal_policy"]["cusum_anti_windup"] is False
