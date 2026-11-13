import json
import hashlib
import pytest
from drift_aware_bgd.trace_integrity import (
    committed_prefix, prefix_record, assert_committed_record,
    restore_committed_prefix,
)


def _write(path, steps):
    path.write_bytes(b"".join((json.dumps({"step":i,"value":i})+"\n").encode()
                               for i in steps))


def test_exact_checkpoint_prefix_and_suffix_recovery(tmp_path):
    path=tmp_path/"prequential.jsonl"
    _write(path,[1,2,3])
    original=path.read_bytes()
    saved=prefix_record(original)
    path.write_bytes(original+b'{"step":4,"half":')
    prefix=committed_prefix(path,[1,2,3])
    assert_committed_record(prefix,saved)
    restore_committed_prefix(path,prefix)
    assert path.read_bytes()==original


def test_committed_record_mutation_rejected(tmp_path):
    path=tmp_path/"prequential.jsonl"
    _write(path,[1,2])
    original=prefix_record(path.read_bytes())
    path.write_text(path.read_text().replace('"value": 2','"value": 7'))
    prefix=committed_prefix(path,[1,2])
    with pytest.raises(ValueError,match="SHA256"):
        assert_committed_record(prefix,original)


@pytest.mark.parametrize("content", [
    b'{"step":1}\n{"step":3}\n',
    b'{"step":1}\n{"step":2',
    b'{"step":1}\ninvalid\n',
])
def test_corrupt_committed_prefix_fails(tmp_path,content):
    path=tmp_path/"x.jsonl"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        committed_prefix(path,[1,2])


def test_sparse_evaluation_steps_and_empty_initial_prefix(tmp_path):
    path=tmp_path/"evaluation.jsonl"
    _write(path,[0,7,15])
    assert committed_prefix(path,[0,7,15])==path.read_bytes()
    other=tmp_path/"empty.jsonl"
    other.write_bytes(b"bad crash suffix")
    assert committed_prefix(other,[])==b""
    restore_committed_prefix(other,b"")
    assert other.read_bytes()==b""


def test_malformed_attestation_rejected(tmp_path):
    path=tmp_path/"x.jsonl"
    _write(path,[1])
    with pytest.raises(ValueError):
        assert_committed_record(path.read_bytes(),{"sha256":"0"*64,"bytes":2})
    with pytest.raises(ValueError):
        committed_prefix(path,[2,1])
