"""Experimental matrix FOO-VB shared-trainer integration on a tiny CPU stream.

These check interface and deterministic checkpoint correctness; they DO NOT
establish source-author benchmark reproduction or compute matching.
"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

from drift_aware_bgd.cli import _base_config
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.training import train_run


def tiny_foo_config(path):
    base=RunConfig()
    cfg=replace(
        base,
        model=replace(base.model,hidden_dim=3),
        bgd=replace(base.bgd,optimizer="foo_vb",backend="independent",
                    mc_samples=1,prediction_samples=1,
                    foo_alpha=0.5,foo_eta=0.2),
        detector=replace(base.detector,enabled=False,warmup_steps=2,
                         record_full_posterior_kl=True),
        diffusion=replace(base.diffusion,mode="none"),
        stream=replace(base.stream,name="synthetic",num_domains=2,
                       scenario="balanced",total_steps=4,batch_size=4,
                       transition_steps=0,validation_size=0,
                       max_eval_examples=6),
        output_dir=str(path),device="cpu",
        evaluation_interval=2,checkpoint_interval=2)
    cfg.validate()
    return cfg


def test_foo_vb_rejects_incompatible_diagonal_bgd_rules():
    cfg=tiny_foo_config("results/unused")
    with pytest.raises(ValueError,match="separate experimental Bayesian baseline"):
        replace(cfg,diffusion=replace(cfg.diffusion,mode="constant")).validate()
    with pytest.raises(ValueError,match="separate experimental Bayesian baseline"):
        replace(cfg,bgd=replace(cfg.bgd,backend="original")).validate()
    frozen={signal:{"median":0.0,"mad":1.0,"scale_floor":0.01}
            for signal in ("surprise","kl","conflict")}
    with pytest.raises(ValueError,match="Three-signal posterior CUSUM"):
        replace(cfg,detector=replace(cfg.detector,
            mode="proposal_cusum",calibration=frozen)).validate()
    with pytest.raises(ValueError,match="Invalid matrix FOO-VB"):
        replace(cfg,bgd=replace(cfg.bgd,foo_alpha=1.0)).validate()


def test_cli_selects_matrix_normal_backend_without_collapsing_mc_budget(tmp_path):
    cfg=tiny_foo_config(tmp_path/"run")
    conf=tmp_path/"foo.json"
    cfg.save(conf)
    loaded=_base_config(SimpleNamespace(
        config=str(conf),optimizer="foo_vb",foo_alpha=0.6,
        foo_eta=0.9,mc_samples=2,prediction_samples=3))
    assert loaded.bgd.optimizer=="foo_vb"
    assert loaded.bgd.foo_alpha==pytest.approx(0.6)
    assert loaded.bgd.foo_eta==pytest.approx(0.9)
    assert loaded.bgd.mc_samples==2
    assert loaded.bgd.prediction_samples==3


def test_foo_vb_full_cpu_training_and_validator(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(4,old_threads))
    try:
        cfg=tiny_foo_config(tmp_path/"full")
        report=train_run(cfg,eval_split="validation")
        assert report["status"]=="completed"
        assert report["optimizer"]=="foo_vb"
        assert report["bgd_backend"]=="matrix_foo_vb"
        assert report["posterior"]["kind"]=="foo_vb_matrix"
        assert report["posterior"]["has_bayesian_posterior"]
        assert report["training_backwards"]==4
        audit=validate_run(cfg.output_dir)
        assert audit["valid"], audit
        assert audit["config_digest"]==cfg.digest()
        rows=[json.loads(line) for line in (
            Path(cfg.output_dir)/"prequential.jsonl").read_text().splitlines()]
        assert len(rows)==4
        assert rows[0]["posterior_kl"] is not None
        assert all(r["added_variance_mean"]==0.0 for r in rows)
    finally:
        torch.set_num_threads(old_threads)


def test_foo_vb_interrupted_resume_matches_uninterrupted(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(4,old_threads))
    try:
        left=tiny_foo_config(tmp_path/"resumed")
        right=replace(left,output_dir=str(tmp_path/"uninterrupted"))
        partial=train_run(left,eval_split="validation",stop_after=2)
        assert partial["status"]=="partial"
        result=train_run(left,eval_split="validation",resume=True)
        control=train_run(right,eval_split="validation")
        assert result["status"]==control["status"]=="completed"
        assert validate_run(left.output_dir)["valid"]
        assert validate_run(right.output_dir)["valid"]
        for file in ("prequential.jsonl","evaluations.jsonl"):
            assert ((Path(left.output_dir)/file).read_bytes() ==
                    (Path(right.output_dir)/file).read_bytes())
        a=torch.load(Path(left.output_dir)/"training_checkpoint.pt",
                     map_location="cpu",weights_only=False)
        b=torch.load(Path(right.output_dir)/"training_checkpoint.pt",
                     map_location="cpu",weights_only=False)
        for name,st in a["optimizer"]["layers"].items():
            for key in ("mean","a","b","avg_g","ea","eb"):
                torch.testing.assert_close(
                    st[key],b["optimizer"]["layers"][name][key],atol=0,rtol=0)
    finally:
        torch.set_num_threads(old_threads)
