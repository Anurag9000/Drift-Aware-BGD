"""Data and crash-recovery integrity primitives for experimental neural VBS.

These helpers do not know about task/domain identities or model internals.
They verify exact tensor bytes and immutable checkpointed JSONL prefixes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


def dataset_content_fingerprint(train, validation, test) -> str:
    """SHA256 across named train/validation/test image and label arrays."""
    digest = hashlib.sha256()
    for split, dataset in (("train", train), ("validation", validation), ("test", test)):
        if not isinstance(dataset, (tuple, list)) or len(dataset) != 2:
            raise ValueError("VBS dataset requires paired images and labels")
        digest.update(split.encode("utf-8") + b"\x00")
        for field, tensor in zip(("images", "labels"), dataset):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError("VBS dataset hashing requires torch tensors")
            raw = tensor.detach().cpu().contiguous().numpy()
            meta = json.dumps({"field": field, "shape": list(raw.shape),
                               "dtype": str(raw.dtype)}, sort_keys=True).encode("utf-8")
            digest.update(len(meta).to_bytes(8, "little"))
            digest.update(meta)
            view = memoryview(raw).cast("B")
            digest.update(len(view).to_bytes(8, "little"))
            digest.update(view)
    return digest.hexdigest()


def checkpointed_trace_prefix(path: Path, committed: int) -> bytes:
    """Return exact bytes of N consecutive complete, valid JSONL steps.

    Trailing uncheckpointed crash bytes are intentionally not parsed.
    """
    if isinstance(committed, bool) or not isinstance(committed, int) or committed < 1:
        raise ValueError("Invalid VBS committed step cursor")
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpointed VBS trace: {path}")
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) < committed:
        raise ValueError("VBS trace shorter than checkpointed cursor")
    selected = lines[:committed]
    for i, line in enumerate(selected, 1):
        if not line.endswith(b"\n"):
            raise ValueError("Incomplete committed VBS JSONL line")
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Corrupted committed VBS JSONL line") from exc
        if not isinstance(row, dict) or row.get("step") != i:
            raise ValueError("Missing or duplicate committed VBS step")
    return b"".join(selected)


def restore_attested_vbs_trace_prefix(path: Path, prefix: bytes) -> None:
    """Atomically discard only noncommitted suffix after SHA256 attestation.

    Caller must compare SHA256(prefix) against the frozen checkpoint first.
    """
    if not isinstance(prefix, bytes):
        raise ValueError("VBS committed trace prefix must be bytes")
    if path.read_bytes() == prefix:
        return
    # tempfile in the same directory guarantees same-filesystem os.replace.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".vbs_recovery_", suffix=".tmp",
                dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(prefix)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
