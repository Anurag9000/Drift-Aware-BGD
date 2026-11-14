"""Default runs do not consume held-out test labels unless explicitly requested."""
import inspect
from drift_aware_bgd.training import train_run

def test_library_runner_defaults_to_validation():
    assert inspect.signature(train_run).parameters["eval_split"].default=="validation"

def test_final_test_run_requires_explicit_cli_selection():
    from pathlib import Path
    from drift_aware_bgd import cli
    source=Path(cli.__file__).read_text()
    for prefix in ("run.add_argument", "ensured.add_argument", "suite.add_argument"):
        assert (prefix+'("--eval-split", choices=("validation","test"), default="validation")') in source



def test_zero_holdout_real_data_rejects_validation_before_creating_artifacts(tmp_path):
    from dataclasses import replace
    import pytest
    from drift_aware_bgd.config import RunConfig

    original=RunConfig()
    cfg=replace(
        original,
        stream=replace(original.stream,validation_size=0),
        output_dir=str(tmp_path/"must_not_be_created"),device="cpu")
    with pytest.raises(ValueError,match="zero held-out validation examples"):
        train_run(cfg,download=False,eval_split="validation")
    assert not (tmp_path/"must_not_be_created").exists()


def test_legacy_zero_validation_split_is_not_reinterpreted_as_test_implicitly():
    import inspect
    assert inspect.signature(train_run).parameters["eval_split"].default=="validation"
    # The explicitly selected test protocol remains supported by train_run.
    from pathlib import Path
    from drift_aware_bgd import training
    text=Path(training.__file__).read_text()
    assert "explicitly request eval_split='test'" in text
