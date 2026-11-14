"""Plan-derived hypothesis counts must not multiply by replicated seeds."""
from dataclasses import replace
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.study_planner import plan_study
from drift_aware_bgd.signflip_plan_preflight import inspect_signflip_plan

METHODS=("none","constant","uniform","selective")
TREATMENTS=METHODS[1:]
METRICS=("prequential_nll","final_mean_accuracy")


def _jobs(tmp_path, seeds=(901,902)):
    base=replace(RunConfig(),output_dir=str(tmp_path/"runs"))
    return plan_study(base,study="transients",seeds=tuple(seeds))


def _inspect(jobs,**overrides):
    arguments=dict(control="none",treatments=TREATMENTS,metrics=METRICS)
    arguments.update(overrides)
    return inspect_signflip_plan(jobs,**arguments)


def test_derive_correct_replicates_and_hypotheses_from_plan(tmp_path):
    jobs=_jobs(tmp_path)
    assert len(jobs)==32
    report=_inspect(jobs,expected_jobs=32,expected_conditions=4)
    assert report["conditions"]==4
    assert report["hypothesis_family_size"]==4*3*2
    assert report["paired_seed_count_min"]==2
    assert report["paired_seed_count_max"]==2
    assert report["all_conditions_same_seed_set"]
    assert not report["all_conditions_holm_reachable"]
    assert all(r["paired_seeds"]==[901,902]
               for r in report["conditions_detail"])


def test_necessary_seed_threshold_not_equivalent_to_power(tmp_path):
    jobs=_jobs(tmp_path,seeds=range(901,913))
    report=_inspect(jobs,expected_jobs=4*4*12,expected_conditions=4)
    assert report["all_conditions_holm_reachable"]
    assert report["minimum_paired_seeds_first_holm"]==10
    assert report["hypothesis_family_size"]==24
    assert report["status"]=="all_conditions_holm_reachable_on_resolution_only"


def test_missing_method_within_one_seed_fails_before_gpu_dispatch(tmp_path):
    with pytest.raises(ValueError,match="Missing required methods"):
        _inspect(_jobs(tmp_path)[:-1])


def test_whole_condition_omission_requires_expected_grid_declaration(tmp_path):
    jobs=_jobs(tmp_path)
    # A whole condition is absent: no within-condition pair can reveal it.
    short=[job for job in jobs if job.stream.pulse_steps!=200]
    report=_inspect(short)
    assert report["conditions"]==3
    with pytest.raises(ValueError,match="condition count"):
        _inspect(short,expected_conditions=4)


def test_methods_must_use_identical_rng_within_seed(tmp_path):
    jobs=_jobs(tmp_path)
    index=next(i for i,job in enumerate(jobs)
               if job.diffusion.mode=="selective")
    cfg=jobs[index]
    changed=replace(cfg,stream=replace(
        cfg.stream,transformation_seed=cfg.stream.transformation_seed+1))
    jobs[index]=changed
    with pytest.raises(ValueError,match="different RNG streams"):
        _inspect(jobs)


def test_unbalanced_condition_seeds_not_silently_mixed(tmp_path):
    jobs=_jobs(tmp_path)
    short=[cfg for cfg in jobs
           if not (cfg.stream.pulse_steps==200 and cfg.seed==902)]
    with pytest.raises(ValueError,match="different seed sets"):
        _inspect(short)
    summary=_inspect(short,same_seeds_across_conditions=False)
    assert summary["paired_seed_count_min"]==1
    assert not summary["all_conditions_same_seed_set"]


def test_duplicate_plan_identifiers_and_unexpected_method_rejected(tmp_path):
    jobs=_jobs(tmp_path)
    with pytest.raises(ValueError,match="Duplicate job configuration"):
        _inspect(jobs+[jobs[0]])
    without_last=jobs[:-1]
    extra=replace(jobs[-1],diffusion=replace(jobs[-1].diffusion,
                                             mode="rate_selective"))
    with pytest.raises(ValueError,match="Unexpected planned method"):
        _inspect(without_last+[extra])


def test_validate_family_arguments_and_expected_counts(tmp_path):
    jobs=_jobs(tmp_path)
    for change in (
        {"treatments":("constant","constant")},
        {"treatments":("none",)},
        {"treatments":()},
        {"metrics":("prequential_nll","prequential_nll")},
        {"metrics":()},
        {"expected_jobs":True},
        {"expected_conditions":-1},
    ):
        with pytest.raises(ValueError):
            _inspect(jobs,**change)


def test_declared_family_size_and_metric_registry_are_authoritative(tmp_path):
    jobs=_jobs(tmp_path)
    with pytest.raises(ValueError,match="statistical hypotheses"):
        _inspect(jobs,expected_hypotheses=90)
    with pytest.raises(ValueError,match="Unregistered outcome metric"):
        _inspect(jobs,metrics=("fabricated_metric",))
    actual=_inspect(jobs,expected_hypotheses=24)
    assert actual["hypothesis_family_size"]==24


def test_large_seed_plan_monte_carlo_resolution_requires_sufficient_iterations(tmp_path):
    jobs=_jobs(tmp_path,seeds=range(901,921))
    # 20 paired seeds trigger MC mode (n>18), whereas a low
    # permutation budget cannot resolve the Holm first rejection.
    report=_inspect(jobs,mc_iterations=100,exact_max_n=18)
    assert report["all_conditions_holm_reachable"]
    assert not report["all_conditions_estimator_holm_reachable"]
    adequate=_inspect(jobs,mc_iterations=50000,exact_max_n=18)
    assert adequate["all_conditions_estimator_holm_reachable"]
    assert adequate["conditions_detail"][0]["signflip_resolution"][
        "estimator_mode"]=="monte_carlo"
