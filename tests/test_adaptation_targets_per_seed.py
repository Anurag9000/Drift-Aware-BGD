"""Stationary targets are trained per seed; that must not split seeds into n=1 strata."""
import pytest

from drift_aware_bgd.analysis import paired_effects, rate_interactions, pareto_front
from drift_aware_bgd.paired_multitest import paired_multitest_inference
from drift_aware_bgd.adaptation_event_analysis import analyze_adaptation_events
from test_adaptation_target_pairing import row as base_row
from test_adaptation_event_analysis import row as event_row, setup


def seeded(method, seed, target, rate=200):
    out = base_row(method, target, rate)
    out.update(seed=str(seed), training_seed=str(seed),
               transformation_seed=str(100000+seed),
               dataset_fingerprint_sha256=str(seed)*8,
               final_forgetting="0.1", retention_auc="0.9")
    return out


def per_seed_rows(rate=200):
    return [seeded(m, s, t, rate) for s, t in ((41, "b"*64), (42, "c"*64))
            for m in ("none", "selective")]


def test_paired_effects_pools_seeds_with_their_own_targets():
    out = paired_effects(per_seed_rows(), bootstrap_samples=100)
    assert [(x["n_pairs"], x["seeds"]) for x in out] == [(2, [41, 42])]
    assert out[0]["adaptation_targets_sha256"] == "per_seed"


def test_multitest_and_interactions_and_pareto_pool_seeds():
    rows = per_seed_rows()
    result = paired_multitest_inference(
        rows, treatment="selective", control="none",
        metrics=("prequential_nll",), bootstrap_samples=100)
    assert [x["paired_seed_count"] for x in result["comparisons"]] == [2]
    inter = rate_interactions(per_seed_rows(0)+rows, bootstrap_samples=100)
    assert [x["n_matched_seeds"] for x in inter] == [2]
    assert {x["n_matched_seeds"] for x in pareto_front(rows)} == {2}


def test_one_seed_with_two_target_revisions_is_refused():
    rows = [seeded(m, 41, t) for t in ("b"*64, "c"*64) for m in ("none", "selective")]
    with pytest.raises(ValueError, match="target"):
        paired_effects(rows, bootstrap_samples=100)


def _events(targets):
    events = []
    for method, seed, target in targets:
        item = event_row(method, seed)
        item["adaptation_targets_sha256"] = target
        events.append(item)
    return events


def test_event_survival_pools_per_seed_targets(tmp_path):
    root = setup(tmp_path, _events([(m, s, t) for s, t in ((41, "b"*64), (42, "c"*64))
                                    for m in ("none", "selective")]))
    report = analyze_adaptation_events(root/"adaptation_events.csv",
                                       output=tmp_path/"s.json")
    assert report["num_strata"] == 1
    assert report["strata"][0]["matched_seed_count"] == 2


def test_event_survival_refuses_different_targets_within_a_seed(tmp_path):
    root = setup(tmp_path, _events([("none", 41, "b"*64), ("selective", 41, "c"*64)]))
    with pytest.raises(ValueError, match="target"):
        analyze_adaptation_events(root/"adaptation_events.csv", output=tmp_path/"s.json")
