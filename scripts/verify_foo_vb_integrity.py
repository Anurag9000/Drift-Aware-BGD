"""Check all original FOO-VB tracked blobs against pinned upstream Git IDs."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import sys

REVISION = "5aa9aaa4ce10705b0ef40a8e52076486c33df854"
BLOBS = {
    "LICENSE": "e3d8886f6143d591693d11f545edcbbdaf29ba3a",
    "README.md": "3aac2ad1edaf76ae5b3ad4187d2e2fdccc01ec5a",
    "datasets.py": "021ab5ab3b8ab6b505abe8d6e40c092a90d45fbe",
    "main.py": "0609ad265774d8870253e0e3b3f8d7ba3bdebd6b",
    "utils.py": "c734d68f00aceca4d32ad47061e836b4c0afeb4e",
}


def verify(root: Path | None = None) -> dict:
    if root is None:
        root = Path(__file__).resolve().parents[1]/"upstream"/"foo_vb_original"
    missing, wrong = [], []
    for path, expected in BLOBS.items():
        file = root / path
        if not file.is_file():
            missing.append(path)
            continue
        data = file.read_bytes()
        blob = hashlib.sha1(
            b"blob " + str(len(data)).encode("ascii") + b"\x00" + data
        ).hexdigest()
        if blob != expected:
            wrong.append({"path": path, "expected": expected, "actual": blob})
    return {
        "valid": not missing and not wrong,
        "revision": REVISION, "expected_files": len(BLOBS),
        "matched_files": len(BLOBS)-len(missing)-len(wrong),
        "missing": missing, "mismatches": wrong,
    }


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        sys.exit(2)
