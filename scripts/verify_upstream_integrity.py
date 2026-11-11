"""Verify byte-for-byte pinned original BGD source with Git blob hashes."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import sys

UPSTREAM_REVISION = "275cab5dfd653d45863ba86fd547dec8d3e4f272"
EXPECTED_BLOBS = {
  "LICENSE": "45fd4ea7355ecd0accc119de4336828b995e1423",
  "images/tasks_distribution.png": "139b4dc5e25a78c655c84cfc864088eb2094aa85",
  "main.py": "66c73b961e96516e99e357a661b8bda4742b6aed",
  "models/__init__.py": "156e7ef60f9005a070980460cacfce1cc423d8b4",
  "models/lenet.py": "35bf7171cc06053c2de727fe6a10dc72381ae46c",
  "models/mnist_simple.py": "4c2ab2b53825b4dfa803fcbd45f0b572c26bc47b",
  "models/vgg.py": "df4a1d2091f3f028e9b34accd384330cd1c8e41c",
  "models/zenke_net.py": "560be4bf161d4ff7101463020f8e3ff2a4b063a8",
  "nn_utils/NNTrainer.py": "8feb317af2eab6838aadaf9561810c05213cc981",
  "nn_utils/init_utils.py": "e00d6e1f8720ea66cc34f6092f3820b5bfe9ca1b",
  "nn_utils/labels_trick.py": "1fd119077018e748a7e6d1a885e5e3060d768061",
  "optimizers_lib/__init__.py": "0bb9160d96230ae63ef0ede1a67fbb8136a9d8b8",
  "optimizers_lib/bgd_optimizer.py": "35c83810d6a29abd9cf987e387ead5920981ef98",
  "optimizers_lib/optimizers_lib.py": "6dcd599493961f8f62171efdb8fafbc98cceafd7",
  "probes_lib/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
  "probes_lib/basic.py": "206e9b8eac2f38b7660cfcfdf926fca98e6d30fb",
  "probes_lib/top.py": "ce23ca993868d7f1fd2842e55c197d8c8403f86d",
  "readme.md": "3b12c9cee6639261e1481a382fbbdae216384d1a",
  "requirements.txt": "48fe9d32c0148e1d27c553b923eb06479ead1173",
  "run_exps.sh": "b1aeb9c213fbebd0e7305c1ddde525c67675ae26",
  "utils/datasets.py": "808141d334db5e4fb0356589e8167751b405ca34",
  "utils/logging_utils.py": "fc4b123a639e1c75134c4323fee6c495076fac1f",
  "utils/utils.py": "ded5169f52229e26c521df9572d60d5323bc5544"
}


def git_blob_sha(data: bytes) -> str:
    header = b"blob " + str(len(data)).encode("ascii") + b"\x00"
    return hashlib.sha1(header+data).hexdigest()


def verify(root: Path | None = None) -> dict:
    if root is None:
        root = (Path(__file__).resolve().parents[1] /
                "upstream" / "bgd_original")
    missing, mismatched = [], []
    for relative_path, expected in EXPECTED_BLOBS.items():
        filename = root / relative_path
        if not filename.is_file():
            missing.append(relative_path)
            continue
        actual = git_blob_sha(filename.read_bytes())
        if actual != expected:
            mismatched.append({"path": relative_path, "expected": expected,
                               "actual": actual})
    return {"valid": not missing and not mismatched,
            "revision": UPSTREAM_REVISION, "total_expected": len(EXPECTED_BLOBS),
            "matched": len(EXPECTED_BLOBS)-len(missing)-len(mismatched),
            "missing": missing, "mismatched": mismatched,
            "scope": "all original tracked files except four macOS .DS_Store metadata files"}


def main() -> None:
    result = verify()
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
