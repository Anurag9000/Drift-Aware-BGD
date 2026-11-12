from pathlib import Path
import hashlib
import json
import os

import pytest
import torch
from drift_aware_bgd.vbs_artifact_integrity import (
    checkpointed_trace_prefix, restore_attested_vbs_trace_prefix,
    dataset_content_fingerprint,
)


def datasets():
    x = torch.arange(20, dtype=torch.uint8).reshape(5, 2, 2)
    y = torch.arange(5, dtype=torch.long)
    return (x, y), (x[:2].clone(), y[:2].clone()), (x[2:].clone(), y[2:].clone())


def test_dataset_hash_deterministic_and_split_sensitive():
    a, b, c = datasets()
    h = dataset_content_fingerprint(a, b, c)
    assert len(h) == 64
    assert h == dataset_content_fingerprint(a, b, c)
    assert h != dataset_content_fingerprint(a, c, b)
    assert h != dataset_content_fingerprint((a[0].long(), a[1]), b, c)
    yy = a[1].clone(); yy[0] += 1
    assert h != dataset_content_fingerprint((a[0], yy), b, c)


def test_dataset_hash_preserves_global_torch_rng():
    a, b, c = datasets()
    torch.manual_seed(109)
    rng = torch.get_rng_state().clone()
    dataset_content_fingerprint(a, b, c)
    assert torch.equal(rng, torch.get_rng_state())


def rows(path):
    with path.open('wb') as f:
        for i in range(1, 4):
            f.write((json.dumps({'step': i, 'loss': i / 10}) + '\n').encode())


def test_checkpoint_prefix_ignores_incomplete_uncommitted_suffix(tmp_path):
    file = tmp_path / 'prequential.jsonl'
    rows(file)
    stable = checkpointed_trace_prefix(file, 2)
    wanted = hashlib.sha256(stable).hexdigest()
    with file.open('ab') as f:
        f.write(b'{"step":4, "broken":')
    assert hashlib.sha256(checkpointed_trace_prefix(file, 2)).hexdigest() == wanted
    restore_attested_vbs_trace_prefix(file, stable)
    assert file.read_bytes() == stable
    assert len(file.read_text().splitlines()) == 2


def test_wrong_committed_content_detects_sha_mismatch(tmp_path):
    file = tmp_path / 'prequential.jsonl'
    rows(file)
    original = hashlib.sha256(checkpointed_trace_prefix(file, 2)).hexdigest()
    file.write_text(file.read_text().replace('0.1', '0.9'))
    assert hashlib.sha256(checkpointed_trace_prefix(file, 2)).hexdigest() != original


@pytest.mark.parametrize('content', [b'{"step":1}', b'{"step":2}\n', b'{bad}\n', b'{"step":1}\n{"step":1}\n'])
def test_malformed_committed_rows_are_rejected(tmp_path, content):
    file = tmp_path / 'prequential.jsonl'
    file.write_bytes(content)
    with pytest.raises(ValueError):
        checkpointed_trace_prefix(file, 2 if b'\n' in content and content.count(b'\n') > 1 else 1)


def test_truncated_committed_file_cannot_be_recovered(tmp_path):
    file = tmp_path / 'prequential.jsonl'; rows(file)
    with pytest.raises(ValueError, match='shorter'):
        checkpointed_trace_prefix(file, 4)


def test_atomic_restore_cleans_temporary_files(tmp_path):
    file = tmp_path / 'prequential.jsonl'; rows(file)
    stable = checkpointed_trace_prefix(file, 2)
    restore_attested_vbs_trace_prefix(file, stable)
    assert not list(tmp_path.glob('.vbs_recovery_*'))
    restore_attested_vbs_trace_prefix(file, stable)
    assert file.read_bytes() == stable
