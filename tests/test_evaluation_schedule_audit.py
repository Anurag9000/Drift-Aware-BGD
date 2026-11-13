from dataclasses import replace
import json
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.evaluation_schedule import required_evaluation_steps
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run

def test_first_stable_reference_remains_chronological():
    cfg=RunConfig()
    stream=replace(cfg.stream,name="synthetic",scenario="recurrence",
                   num_domains=2,total_steps=20,transition_steps=2,batch_size=8)
    schedule=make_schedule(stream)
    refs,needed=required_evaluation_steps(schedule,num_domains=2,interval=4)
    assert refs[0]<schedule.transitions()[-1]["start"]
    assert 0 in needed and 20 in needed

def test_validator_rejects_missing_intermediate_evaluation(tmp_path):
    base=RunConfig()
    cfg=replace(base,stream=replace(base.stream,name="synthetic",
                   num_domains=2,total_steps=8,transition_steps=2,
                   batch_size=8,validation_size=0,max_eval_examples=12),
                   bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
                   detector=replace(base.detector,warmup_steps=2),
                   output_dir=str(tmp_path/"run"),device="cpu",
                   evaluation_interval=4,checkpoint_interval=4)
    train_run(cfg,download=False)
    assert validate_run(cfg.output_dir)["valid"]
    path=tmp_path/"run"/"evaluations.jsonl"
    rows=[json.loads(v) for v in path.read_text().splitlines() if v.strip()]
    assert any(v["step"]==4 for v in rows)
    path.write_text("".join(json.dumps(v)+"\n" for v in rows if v["step"]!=4))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("scheduled evaluator checkpoints" in x for x in report["problems"])
