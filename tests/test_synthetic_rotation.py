from dataclasses import replace
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.data import make_synthetic
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run

def test_synthetic_continuous_rotation_trains_offline(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,name="synthetic_rotation",
                scenario="trajectory",num_domains=2,total_steps=8,
                transition_steps=2,batch_size=6,validation_size=0,
                max_eval_examples=10),
                bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
                detector=replace(cfg.detector,warmup_steps=2),
                output_dir=str(tmp_path/"rotate"),device="cpu",
                evaluation_interval=4,checkpoint_interval=4)
    result=train_run(cfg,download=False)
    assert result["status"]=="completed"
    assert result["rate_tracking"]["status"] in ("ok","stationary")
    assert validate_run(cfg.output_dir)["valid"]
