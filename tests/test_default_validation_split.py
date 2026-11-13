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
