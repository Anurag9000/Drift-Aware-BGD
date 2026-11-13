from dataclasses import replace

from drift_aware_bgd.analysis import paired_effects
from drift_aware_bgd.comparison_protocol import comparison_protocol_sha256
from drift_aware_bgd.config import RunConfig


def test_treatment_rate_and_seed_do_not_change_normalized_protocol():
    base=RunConfig()
    alt=replace(
        base,
        seed=43,
        output_dir="results/another",
        stream=replace(base.stream,training_seed=43,
                       transformation_seed=100043,transition_steps=800),
        diffusion=replace(base.diffusion,mode="selective"),
    )
    assert comparison_protocol_sha256(base)==comparison_protocol_sha256(alt)


def test_optimizer_and_detector_settings_change_protocol():
    base=RunConfig()
    altered=(
        replace(base,bgd=replace(base.bgd,mean_eta=4.5)),
        replace(base,detector=replace(base.detector,fast_decay=.8)),
        replace(base,stream=replace(base.stream,severity="mild")),
        replace(base,model=replace(base.model,hidden_dim=128)),
        replace(base,diffusion=replace(base.diffusion,strength=.002)),
    )
    assert all(comparison_protocol_sha256(c)!=comparison_protocol_sha256(base)
               for c in altered)


def test_scientific_pairing_rejects_different_protocol_fingerprints():
    rows=[]
    for method,design in (("none","a"*64),("selective","b"*64)):
        rows.append({
            "method":method, "comparison_protocol_sha256":design,
            "adaptation_targets_sha256":"", "code_fingerprint":"f"*64,
            "evaluation_split":"validation",
            "dataset":"synthetic", "scenario":"balanced", "ramp":"linear",
            "severity":"strong", "R":"200", "seed":"41",
            "batch_size":"8", "mc_samples":"1", "prediction_samples":"1",
            "num_domains":"2", "model_hidden":"200",
            "training_seed":"41","transformation_seed":"100041",
            "prequential_nll":"1.0",
        })
    assert paired_effects(rows,bootstrap_samples=100)==[]
