from dataclasses import replace
import pytest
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


def test_batch_sweep_keeps_per_example_time_constants_and_diffusion():
    """Per-update rates must be rescaled like step counts, or the sweep confounds
    batch size with detector memory, cooldown and total injected variance."""
    base = RunConfig()
    for job in planned_configs(base, stage="batch_ablation", seeds=(41,)):
        ratio = base.stream.batch_size // job.stream.batch_size
        for name in ("fast_decay", "persistent_decay", "gradient_decay"):
            assert getattr(job.detector, name)**ratio == pytest.approx(
                getattr(base.detector, name))
        assert 1-(1-job.detector.reference_rate)**ratio == pytest.approx(
            base.detector.reference_rate)
        for name in ("cooldown_steps", "alarm_consecutive", "quiet_consecutive"):
            assert getattr(job.detector, name) == getattr(base.detector, name)*ratio
        assert job.diffusion.strength*ratio == pytest.approx(base.diffusion.strength)


def test_batch_sweep_refuses_a_calibration_fitted_at_one_batch_size():
    base = RunConfig()
    stat = {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
    calibration = {name: stat for name in ("surprise", "kl", "conflict")}
    base = replace(base, detector=replace(
        base.detector, mode="proposal_cusum", enabled=True, calibration=calibration))
    with pytest.raises(ValueError, match="batch size"):
        planned_configs(base, stage="batch_ablation", seeds=(41,))
