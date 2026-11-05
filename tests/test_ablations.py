from dataclasses import replace
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import planned_configs

def test_mc_ablation_is_pairable():
    jobs=planned_configs(RunConfig(),stage="mc_ablation",seeds=(41,))
    assert len(jobs)==8
    assert set(j.bgd.mc_samples for j in jobs)=={1,5,10,20}
    assert set(j.bgd.optimizer for j in jobs)=={"bgd"}

def test_batch_ablation_fixed_sample_exposure():
    jobs=planned_configs(RunConfig(),stage="batch_ablation",seeds=(41,))
    assert len(jobs)==6
    assert set(j.stream.batch_size for j in jobs)=={16,32,128}
    assert set(j.stream.total_steps*j.stream.batch_size for j in jobs)=={2560000}
    assert set(j.stream.transition_steps*j.stream.batch_size for j in jobs)=={25600}
    assert len({j.digest() for j in jobs})==len(jobs)
