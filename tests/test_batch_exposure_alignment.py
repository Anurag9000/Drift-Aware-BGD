from dataclasses import replace
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import planned_configs

def test_batch_sweep_aligns_measurement_in_number_of_examples():
    base=RunConfig()
    jobs=planned_configs(base,stage="batch_ablation",seeds=(41,))
    assert len(jobs)==6
    for job in jobs:
        assert job.stream.total_steps*job.stream.batch_size == 2_560_000
        assert job.stream.transition_steps*job.stream.batch_size == 25_600
        assert job.evaluation_interval*job.stream.batch_size == (
            base.evaluation_interval*base.stream.batch_size)
        assert job.checkpoint_interval*job.stream.batch_size == (
            base.checkpoint_interval*base.stream.batch_size)
        assert job.detector.warmup_steps*job.stream.batch_size == (
            base.detector.warmup_steps*base.stream.batch_size)
