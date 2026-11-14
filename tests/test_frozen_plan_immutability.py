"""Predeclared scientific plan files must never be silently overwritten."""
from dataclasses import replace
import hashlib

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import read_plan,write_plan


def _cfg(tmp_path,seed):
    base=RunConfig()
    return replace(base,seed=seed,
                   output_dir=str(tmp_path/f"seed_{seed}"))


def test_identical_plan_can_be_reused_without_changing_bytes_or_modtime(tmp_path):
    path=tmp_path/"frozen.jsonl"
    jobs=[_cfg(tmp_path,901),_cfg(tmp_path,902)]
    write_plan(jobs,path)
    data=path.read_bytes()
    mtime=path.stat().st_mtime_ns
    write_plan(jobs,path)
    assert path.read_bytes()==data
    assert path.stat().st_mtime_ns==mtime
    assert [c.digest() for c in read_plan(path)]==[j.digest() for j in jobs]


def test_different_seed_or_output_is_never_overwritten(tmp_path):
    path=tmp_path/"frozen.jsonl"
    old=[_cfg(tmp_path,901)]
    write_plan(old,path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError,match="Frozen experiment plan"):
        write_plan([_cfg(tmp_path,902)],path)
    with pytest.raises(FileExistsError):
        write_plan([replace(old[0],output_dir=str(tmp_path/"alternate"))],path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    assert read_plan(path)[0].digest()==old[0].digest()


def test_reordering_paired_jobs_is_not_silently_accepted(tmp_path):
    path=tmp_path/"frozen.jsonl"
    jobs=[_cfg(tmp_path,901),_cfg(tmp_path,902)]
    write_plan(jobs,path)
    original=path.read_bytes()
    with pytest.raises(FileExistsError):
        write_plan(list(reversed(jobs)),path)
    assert path.read_bytes()==original
