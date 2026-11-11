"""Stable SHA256 of packaged learning code and pinned external reference sources.

With an explicit package_dir argument, fingerprint only that directory, so
content/path invariance tests are unaffected. Normal experimental fingerprints
also cover both vendored official BGD and official FOO-VB source snapshots.
"""
from __future__ import annotations

from pathlib import Path
import hashlib


def source_fingerprint(package_dir: str | Path | None = None) -> str:
    base = (Path(package_dir) if package_dir is not None
            else Path(__file__).resolve().parent)
    if not base.is_dir():
        raise ValueError(f"Missing learning source directory: {base}")
    files: list[tuple[str, Path]] = [
        (p.relative_to(base).as_posix(), p)
        for p in base.rglob("*.py")
    ]
    if package_dir is None:
        root = base.parents[1] / "upstream"
        for name in ("bgd_original", "foo_vb_original"):
            upstream = root / name
            if not upstream.is_dir():
                # A complete source-first clone must contain both snapshots.
                raise FileNotFoundError(f"Missing pinned upstream baseline: {upstream}")
            included = [
                p for p in upstream.rglob("*")
                if p.is_file() and (p.suffix == ".py" or
                    p.name in {"LICENSE", "requirements.txt"})
            ]
            files.extend(
                ("upstream/"+name+"/"+p.relative_to(upstream).as_posix(), p)
                for p in included
            )
    if not files:
        raise ValueError(f"No Python learning source files under {base}")
    hasher = hashlib.sha256()
    for name, path in sorted(files, key=lambda item: item[0]):
        rel = name.encode("utf-8")
        data = path.read_bytes()
        hasher.update(len(rel).to_bytes(4, "little"))
        hasher.update(rel)
        hasher.update(len(data).to_bytes(8, "little"))
        hasher.update(data)
    return hasher.hexdigest()
