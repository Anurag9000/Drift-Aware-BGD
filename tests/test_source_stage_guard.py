"""Source-first shell entrypoint guards held-out scientific test evaluation."""
from pathlib import Path


def test_primary_mode_uses_final_test_and_pilot_uses_validation():
    root = Path(__file__).resolve().parents[1]
    script = (root/"scripts"/"run_source_first_pipeline.sh").read_text()
    assert 'local EVAL_SPLIT="validation"' in script
    assert 'if [[ "$STAGE" == "proposal" ]]' in script
    assert 'EVAL_SPLIT="test"' in script
    assert '--eval-split "$EVAL_SPLIT"' in script
    assert 'pilot) plan_and_run proposal_pilot "901"' in script
    assert 'primary) plan_and_run proposal "41,42,43,44,45"' in script
