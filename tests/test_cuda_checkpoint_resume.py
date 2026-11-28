"""CUDA checkpoints must preserve CPU and CUDA RNG state during resume."""
from dataclasses import replace

import pytest
import torch

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_training_checkpoint_can_resume(tmp_path):
    base = RunConfig()
    cfg = replace(
        base,
        stream=replace(
            base.stream,
            name="synthetic",
            num_domains=2,
            total_steps=4,
            transition_steps=0,
            batch_size=4,
            validation_size=0,
            max_eval_examples=8,
        ),
        bgd=replace(base.bgd, mc_samples=1, prediction_samples=1),
        detector=replace(base.detector, warmup_steps=2),
        output_dir=str(tmp_path / "cuda-resume"),
        device="cuda",
        checkpoint_interval=2,
        evaluation_interval=2,
    )

    partial = train_run(cfg, download=False, stop_after=2)
    assert partial["status"] == "partial"

    resumed = train_run(cfg, download=False, resume=True)
    assert resumed["status"] == "completed"
