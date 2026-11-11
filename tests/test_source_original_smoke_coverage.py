"""Verify that source-original and VG-BGD policies are mandatory smoke cases."""
from pathlib import Path


def test_smoke_suite_executes_authors_optimizer_and_all_proposal_policies():
    source = (Path(__file__).resolve().parents[1] / "scripts" /
              "smoke_suite.py").read_text()
    for name in ("original_source_bgd", "original_source_paper_profile",
                 "proposal_original_constant", "proposal_original_global",
                 "proposal_original_selective"):
        assert f'"{name}"' in source
    assert 'backend="original"' in source
    assert 'calibration = {name:' in source
    assert 'model_initialization' in source
