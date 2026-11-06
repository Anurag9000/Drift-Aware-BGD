"""No silent reuse across held-out splits or changed code revisions."""
from pathlib import Path
import pytest
from drift_aware_bgd.cli import main

def test_run_plan_declines_invalid_command_split(tmp_path):
    # Contract test: the CLI must accept explicitly selected validation/test
    # but must never silently combine them in a completed manifest.
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.experiments import write_plan
    from dataclasses import replace
    cfg=RunConfig()
    job=replace(cfg,stream=replace(cfg.stream,name="synthetic",num_domains=2,
            total_steps=8,batch_size=8,transition_steps=2,validation_size=0,
            max_eval_examples=10),
            bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
            detector=replace(cfg.detector,warmup_steps=2),
            output_dir=str(tmp_path/"one"),device="cpu",
            evaluation_interval=4,checkpoint_interval=4)
    plan=tmp_path/"plan.jsonl"
    write_plan([job],plan)
    main(["run-plan","--plan-path",str(plan),"--limit","1",
          "--eval-split","test"])
    with pytest.raises(ValueError,match="uses test rather than requested validation"):
        main(["run-plan","--plan-path",str(plan),"--limit","1",
              "--eval-split","validation"])
