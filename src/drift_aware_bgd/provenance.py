"""Fingerprint the exact importable learning implementation, not merely a version label.

The SHA256 is stable across checkout paths, and changes when ANY packaged
Python source changes. This is useful when an experiment is resumed after
implementation work or aggregated across multiple repository revisions.
"""
from __future__ import annotations
from pathlib import Path
import hashlib


def source_fingerprint(package_dir: str | Path | None = None) -> str:
    base = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    files = sorted(base.rglob("*.py"), key=lambda p: p.relative_to(base).as_posix())
    upstream = (base.parents[1] / "upstream" / "bgd_original") if package_dir is None else None
    if upstream is not None and upstream.is_dir():
        files += sorted(upstream.rglob("*.py")) + sorted(
            p for p in upstream.rglob("*") if p.name in {"LICENSE", "requirements.txt"})
    if not files:
        raise ValueError(f"No Python source files found under {base}")
    h = hashlib.sha256()
    for path in files:
        rel = (path.relative_to(base).as_posix() if path.is_relative_to(base)
               else "upstream/bgd_original/" + path.relative_to(upstream).as_posix()).encode("utf-8")
        data = path.read_bytes()
        h.update(len(rel).to_bytes(4, "little"))
        h.update(rel)
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()
