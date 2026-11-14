"""Zero-based job execution reuses the existing serial validation path."""
from dataclasses import replace
import pytest

from drift_aware_bgd import cli
from drift_aware_bgd.config import RunConfig


def test_indexed_run_plan_executes_exact_job_and_disables_downloads(tmp_path,monkeypatch):
    base=RunConfig()
    jobs=[replace(base,seed=901+i,
        output_dir=str(tmp_path/f"job_{i}")) for i in range(3)]
    monkeypatch.setattr(cli,"read_plan",lambda _:jobs)
    called=[]
    def fake_train(job,**kwargs):
        called.append((job.seed,kwargs["download"],kwargs["resume"]))
        return {"status":"completed"}
    monkeypatch.setattr(cli,"train_run",fake_train)
    monkeypatch.setattr(cli,"validate_run",lambda path:{
        "valid":True,"source_code_matches_current":True,
        "config_digest":next(j.digest() for j in jobs
                             if j.output_dir==str(path)),
        "problems":[]})
    cli.main(["run-plan","--plan-path","unneeded.jsonl",
              "--job-index","1","--no-download"])
    assert called==[(902,False,False)]


def test_job_index_guard_refuses_plan_truncation_or_invalid_index(tmp_path,monkeypatch):
    jobs=[replace(RunConfig(),output_dir=str(tmp_path/"single"))]
    monkeypatch.setattr(cli,"read_plan",lambda _:jobs)
    for index in ("-1","1"):
        with pytest.raises(ValueError,match="job-index"):
            cli.main(["run-plan","--plan-path","unneeded","--job-index",index])
    with pytest.raises(ValueError,match="combined"):
        cli.main(["run-plan","--plan-path","unneeded",
                  "--job-index","0","--limit","1"])
