"""Stationary CUSUM calibration must isolate both model and stream seeds.

Tests use tiny synthetic traces with valid manifests, not scientific data.
"""
import json
from pathlib import Path

import pytest

from drift_aware_bgd.proposal_calibration import fit_cusum_calibration
from drift_aware_bgd.provenance import source_fingerprint


def stationary_run(root: Path, *, seed: int, training_seed: int,
                   steps: int = 40):
    root.mkdir()
    from drift_aware_bgd.config import RunConfig
    cfg = RunConfig().as_dict()
    cfg["seed"] = seed
    cfg["stream"].update({
        "training_seed": training_seed,
        "total_steps": steps,
        "scenario": "stationary",
    })
    cfg["bgd"]["backend"] = "original"
    cfg["model"].update({"source_architecture": "original",
                         "initialization": "legacy_xavier"})
    cfg["detector"].update({"mode": "proposal_cusum", "enabled": False,
                            "warmup_steps": 0})
    cfg["diffusion"]["mode"] = "none"
    fingerprint = source_fingerprint()
    (root/"manifest.json").write_text(json.dumps({
        "status": "completed", "config": cfg,
        "config_digest": RunConfig.from_dict(cfg).digest(),
        "evaluation_split": "validation",
        "code_fingerprint": fingerprint,
    }))
    (root/"summary.json").write_text(json.dumps({
        "status": "completed", "completed_steps": steps,
        "code_fingerprint": fingerprint,
    }))
    with (root/"prequential.jsonl").open("w") as handle:
        for i in range(1, steps+1):
            handle.write(json.dumps({
                "step": i,
                "prequential_nll": 0.7 + 0.001*(i%7),
                "lagged_posterior_kl": 0.01 + 0.001*(i%5),
                "lagged_gradient_conflict": 0.03 + 0.001*(i%3),
            }) + "\n")
    return root


def test_two_disjoint_stationary_sources_fit_normalizer_and_threshold(tmp_path):
    norm = stationary_run(tmp_path/"normalizer", seed=9701, training_seed=9701)
    hold = stationary_run(tmp_path/"threshold", seed=9703, training_seed=9703)
    frozen = fit_cusum_calibration(
        [str(norm)], str(tmp_path/"frozen.json"),
        min_observations=20, threshold_run_dirs=[str(hold)], target_fpr=2.0)
    assert frozen["threshold_calibration"]["calibrated"]
    assert frozen["threshold_calibration"]["sources"][0]["seed"] == 9703
    assert frozen["threshold_calibration"]["selected"]["false_alarms_per_1000"] <= 2.0


def test_holdout_with_same_stream_seed_as_normalizer_is_rejected(tmp_path):
    norm = stationary_run(tmp_path/"normalizer", seed=9701, training_seed=9701)
    hold = stationary_run(tmp_path/"threshold", seed=9703, training_seed=9701)
    with pytest.raises(ValueError, match="reserved|seeds must be disjoint"):
        fit_cusum_calibration(
            [str(norm)], str(tmp_path/"frozen.json"),
            min_observations=20, threshold_run_dirs=[str(hold)])


def test_two_normalizers_cannot_duplicate_training_seed(tmp_path):
    a = stationary_run(tmp_path/"a", seed=9701, training_seed=9701)
    b = stationary_run(tmp_path/"b", seed=9702, training_seed=9701)
    with pytest.raises(ValueError, match="reserved|reuse"):
        fit_cusum_calibration(
            [str(a), str(b)], str(tmp_path/"frozen.json"),
            min_observations=20)



def test_threshold_source_cannot_change_bgd_posterior_prior(tmp_path):
    from drift_aware_bgd.config import RunConfig
    norm=stationary_run(tmp_path/"normalizer",seed=9701,training_seed=9701)
    hold=stationary_run(tmp_path/"threshold",seed=9703,training_seed=9703)
    manifest_path=hold/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    manifest["config"]["bgd"]["std_init"]=0.12
    manifest["config_digest"]=RunConfig.from_dict(manifest["config"]).digest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="source model/stream protocol"):
        fit_cusum_calibration([str(norm)],str(tmp_path/"frozen.json"),
            min_observations=20,threshold_run_dirs=[str(hold)])
