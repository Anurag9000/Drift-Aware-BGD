import json
from pathlib import Path
import pytest
from drift_aware_bgd.track_b_plan import audit_ledger,read_ledger

ROOT=Path(__file__).resolve().parents[1]
def test_frozen_reduced_campaign():
    a=audit_ledger(ROOT/"configs/track_b/jobs.jsonl",ROOT/"configs/track_b/manifest.json")
    assert a["logical_jobs"]==292
    assert a["planned_nonterminal"]==279
    assert a["blocks"]["B01"]==88
    assert a["blocks"]["B02"]==20

def test_reject_duplicate_scientific_config(tmp_path):
    rows=read_ledger(ROOT/"configs/track_b/jobs.jsonl")
    a=rows[0]
    b=dict(a,job_id="duplicate")
    path=tmp_path/"bad.jsonl"
    path.write_text(json.dumps(a)+"\n"+json.dumps(b)+"\n")
    with pytest.raises(ValueError,match="Duplicate scientific"):
        read_ledger(path)
