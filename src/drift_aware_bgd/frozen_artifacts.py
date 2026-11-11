"""Immutable scientific artifact writing with safe deterministic re-verification.

A calibration or audit can be rerun in a long multi-stage job without mutating
a previously frozen artifact ONLY IF recomputation from the same source traces
and settings produces exactly the same bytes. No unseen change is tolerated.
"""
from __future__ import annotations
from pathlib import Path
import os
import tempfile
from typing import Callable


def write_or_revalidate(
    producer: Callable[[str], dict], output: str,
    *, reuse_if_valid: bool = False,
) -> dict:
    """Run producer(output), or rederive and byte-compare existing output.

    The producer must be a deterministic scientific artifact writer and
    return a JSON-serializable result. Its output path must not enter the
    serialized scientific document. Existing documents are never overwritten.
    """
    destination = Path(output)
    if not destination.exists():
        # Serialize into a temporary file on the target filesystem, then
        # publish with a single atomic, no-clobber hard-link creation.
        # A failed producer or JSON serializer must not leave a partial
        # file at the permanent artifact path.
        destination.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(
                prefix=".drift_bgd_atomic_freeze_",
                dir=destination.parent) as temporary:
            candidate = Path(temporary)/"candidate.json"
            result = producer(str(candidate))
            if not candidate.is_file():
                raise RuntimeError("Frozen artifact producer did not create its document")
            # Unlike os.replace, link fails if another process already
            # published at this path; never silently overwrite evidence.
            os.link(candidate,destination)
        return result
    if not destination.is_file():
        raise ValueError(f"Frozen artifact path is not a file: {destination}")
    if not reuse_if_valid:
        raise FileExistsError(
            f"Refusing to overwrite frozen scientific artifact: {destination}")
    with tempfile.TemporaryDirectory(prefix="drift_bgd_artifact_reverify_") as tmp:
        candidate = Path(tmp) / "rederived.json"
        result = producer(str(candidate))
        if not candidate.is_file():
            raise RuntimeError("Frozen artifact producer did not create its document")
        if destination.read_bytes() != candidate.read_bytes():
            raise ValueError(
                "Previously frozen scientific artifact differs from current "
                "rederived evidence; use a NEW output path after source or "
                "parameter changes, never silently overwrite")
    return {**result, "reused_byte_identical": True}
