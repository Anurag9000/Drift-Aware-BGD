from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_track_b_auxiliary import aggregate


def _job(seed: int) -> dict:
    return {
        "block": "B05",
        "runner": "bgd",
        "eval_split": "validation",
        "config": {
            "seed": seed,
            "device": "cuda",
            "output_dir": f"results/{seed}",
            "checkpoint_interval": 10,
            "bgd": {"optimizer": "bgd", "gradient_reduction": "sum"},
            "stream": {
                "name": "cifar10",
                "training_seed": seed,
                "transformation_seed": seed + 100,
                "total_steps": 20,
            },
        },
    }


def _record(seed: int) -> dict:
    return {
        "runner": "bgd",
        "summary": {"retention": {}},
        "manifest": {
            "config": _job(seed)["config"],
            "code_fingerprint": "source-sha",
        },
        "summary_sha256": f"summary-{seed}",
    }


def test_aggregate_preserves_and_separates_waived_gate_scope():
    jobs = {"registered": _job(1), "waived": _job(2)}
    states = {
        "registered": {"state": "VERIFIED_COMPLETE"},
        "waived": {
            "state": "VERIFIED_COMPLETE",
            "evidence_scope": "exploratory_gate_waived",
        },
    }

    result = aggregate(jobs, states, {"registered": _record(1), "waived": _record(2)})

    assert {row["evidence_scope"] for row in result["seed_level"]} == {
        "registered",
        "exploratory_gate_waived",
    }
    assert len(result["condition_summaries"]) == 2
    scopes = {row["condition"]["evidence_scope"] for row in result["condition_summaries"]}
    assert scopes == {"registered", "exploratory_gate_waived"}
