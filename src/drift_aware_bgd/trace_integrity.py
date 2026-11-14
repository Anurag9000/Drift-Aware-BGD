"""Checkpointed JSONL prefix attestation and crash-safe recovery.

Only the exact committed prefix may be restored. Uncheckpointed suffix bytes
may be arbitrarily malformed and must never be parsed during recovery.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def committed_prefix(path: str | Path, expected_steps) -> bytes:
    """Read a valid committed ordered JSONL prefix, ignoring later bytes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing committed trace {path}")
    steps = tuple(expected_steps)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0
           for v in steps) or list(steps) != sorted(set(steps)):
        raise ValueError("Expected JSONL steps must be ordered, unique and nonnegative")
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) < len(steps):
        raise ValueError(f"Committed trace is shorter than checkpoint: {path}")
    for expected, line in zip(steps, lines):
        if not line.endswith(b"\n"):
            raise ValueError(f"Nonterminated committed JSONL row: {path}")
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid committed JSONL row: {path}") from exc
        if not isinstance(row, dict) or row.get("step") != expected:
            raise ValueError(f"Unexpected committed trace step in {path}")
    return b"".join(lines[:len(steps)])


def prefix_record(prefix: bytes) -> dict[str, int | str]:
    if not isinstance(prefix, bytes):
        raise ValueError("Committed trace must be bytes")
    return {"sha256": hashlib.sha256(prefix).hexdigest(),
            "bytes": len(prefix)}


def assert_committed_record(prefix: bytes, record: dict) -> None:
    if not isinstance(record, dict) or prefix_record(prefix) != record:
        raise ValueError("Checkpointed JSONL prefix SHA256/length mismatch")


def restore_committed_prefix(path: str | Path, prefix: bytes) -> None:
    """Atomically remove ONLY the already verified uncommitted suffix."""
    path = Path(path)
    if not isinstance(prefix, bytes):
        raise ValueError("Verified committed prefix must be bytes")
    data = path.read_bytes()
    if not data.startswith(prefix):
        raise ValueError("Cannot restore a modified committed prefix")
    if data == prefix:
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".drift_bgd_trace_", suffix=".tmp",
                dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(prefix)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def file_record(path: str | Path, *, chunk_bytes: int=8*1024*1024) -> dict[str,int|str]:
    """Stream a large immutable artifact digest without loading it into RAM."""
    if (isinstance(chunk_bytes,bool) or not isinstance(chunk_bytes,int)
            or chunk_bytes<1):
        raise ValueError("SHA256 chunk size must be a positive integer")
    source=Path(path)
    digest=hashlib.sha256()
    count=0
    with source.open("rb") as stream:
        while chunk:=stream.read(chunk_bytes):
            count+=len(chunk)
            digest.update(chunk)
    if count<=0:
        raise ValueError("Scientific checkpoint cannot be empty")
    return {"sha256":digest.hexdigest(),"bytes":count}
