"""Never pair dissimilar optimizer backends or reference-model protocols."""
from drift_aware_bgd.analysis import paired_effects, pareto_front


def make_row(method, backend, source="modern", detector="ema", budget=""):
    return {
        "method": method, "evaluation_split": "validation", "code_fingerprint": "f"*64,
        "dataset": "permuted", "scenario": "balanced", "ramp": "linear",
        "severity": "strong", "batch_size": "128", "total_steps": "20000",
        "validation_size": "5000", "max_eval_examples": "1000",
        "mc_samples": "10", "prediction_samples": "10", "model_hidden": "200",
        "num_domains": "5", "bgd_backend": backend, "model_source": source,
        "model_initialization": "pytorch_default", "detector_mode": detector,
        "constant_budget_sha256": budget,
        "R": "200", "seed": "41", "training_seed": "41",
        "transformation_seed": "100041",
        "prequential_nll": "1.0", "prequential_accuracy": "0.2",
        "final_forgetting": "0.1", "retention_auc": "0.8",
        "final_mean_accuracy": "0.7", "wall_seconds": "10",
    }


def test_mismatched_original_vs_independent_cannot_be_pair():
    rows = [make_row("none", "original"),
            make_row("proposal_selective", "independent")]
    assert paired_effects(rows, treatment="proposal_selective",
                          control="none", bootstrap_samples=100) == []


def test_detector_protocol_difference_is_not_a_pair():
    rows = [make_row("none", "original", detector="ema"),
            make_row("proposal_selective", "original", detector="proposal_cusum")]
    assert paired_effects(rows, treatment="proposal_selective",
                          control="none", bootstrap_samples=100) == []


def test_frozen_budget_fingerprint_separates_groups():
    rows = [make_row("none", "original", detector="proposal_cusum", budget="a"*64),
            make_row("proposal_selective", "original",
                     detector="proposal_cusum", budget="b"*64)]
    assert paired_effects(rows, treatment="proposal_selective",
                          control="none", bootstrap_samples=100) == []
    assert len(pareto_front(rows)) == 2


def test_matching_original_source_protocol_is_paired():
    rows = [make_row("none", "original", detector="proposal_cusum", budget="a"*64),
            make_row("proposal_selective", "original",
                     detector="proposal_cusum", budget="a"*64)]
    effects = paired_effects(rows, treatment="proposal_selective",
                             control="none", bootstrap_samples=100)
    assert len(effects) == 1
    assert effects[0]["n_pairs"] == 1
