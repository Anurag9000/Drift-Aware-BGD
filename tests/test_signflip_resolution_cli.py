"""Statistical feasibility command must not train, tune or use test outcomes."""
import json
from pathlib import Path
import pytest

from drift_aware_bgd.cli import main


def test_signflip_resolution_cli_reports_five_seed_limit(capsys, tmp_path):
    main(["signflip-resolution","--paired-seeds","5",
          "--hypotheses","30","--alpha","0.05"])
    payload=json.loads(capsys.readouterr().out)
    assert payload["minimal_two_sided_exact_p"]==.0625
    assert payload["hypothesis_family_size"]==30
    assert not payload["holm_any_rejection_possible"]
    assert payload["minimum_pairs_first_holm"]==11
    assert not list(tmp_path.iterdir())


def test_strict_holm_preflight_refuses_unattainable_design(capsys):
    with pytest.raises(RuntimeError,match="cannot attain"):
        main(["signflip-resolution","--paired-seeds","5",
              "--hypotheses","30","--strict-holm"])
    report=json.loads(capsys.readouterr().out)
    assert not report["holm_any_rejection_possible"]


def test_strict_holm_preflight_accepts_mathematically_possible_design(capsys):
    main(["signflip-resolution","--paired-seeds","11",
          "--hypotheses","30","--strict-holm"])
    report=json.loads(capsys.readouterr().out)
    assert report["holm_any_rejection_possible"]


def test_primary_shell_plan_warns_before_any_training_verification():
    script=Path(__file__).resolve().parents[1]/"scripts/run_source_first_pipeline.sh"
    source=script.read_text()
    begin=source.index("plan_and_run()")
    preflight=source.index("python -m drift_aware_bgd signflip-resolution",begin)
    verification=source.index("  verify",begin)
    running=source.index("python -m drift_aware_bgd run-plan",begin)
    assert begin < preflight < verification < running
