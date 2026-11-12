"""Check pinned VBS authors' original files against Git blob SHA-1 IDs."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import sys

REVISION = "e48456d852b51594a053ae5d7ed59684cb0f8eaf"
BLOBS = {
  "LICENSE": "f5b5d383f28da7eebb364efe779020b2aec05270",
  "README.md": "5b71592150be51997c3573e62ee7963807a5e0b9",
  "requirements.txt": "f04999e1dfbb71b3ec2448b3e5b66a539dfb0cac",
  "toy_example/main.py": "ac2ccf2e8d520876f827fe81d031a42f64108379",
  "toy_example/variational_beam_search.py": "cb49fe2f4dc3835ba35474aeb76bb49336a5f12f",
  "real_data/main.py": "c290c3862a6ab59fa522efb79d49ddef331ac15f",
  "real_data/vbs.py": "5767747c27b323c8ca80c56b84af5b157587fade",
  "real_data/filters.py": "470afc3ea7bf2fdd066b8c3a5f44b47c6108690f",
  "real_data/bayes_linear_regression.py": "15a21652ee962a740d01d8590d04e5bc6242dbcc",
  "real_data/bocd.py": "7c27af4bfa84cac232e8e531efa53a113ba09071",
  "real_data/dataloader.py": "2a60e14f4974aa721d96b4626cd8a81ef23203cc",
  "bayesian_deep_learning/README.md": "bca12a4a1cd50d9031e416426e7458cd1f1d129c",
  "bayesian_deep_learning/vbs.py": "6cc0a8c3af7192f907d197b38f339f445b6c9838",
  "bayesian_deep_learning/bocd.py": "52c91225a69ebadd63098756dee23a2724a15758",
  "bayesian_deep_learning/libs/distribution_shift_generator.py": "8c549c95fea72c967f3e44d56696e639a9c44785",
  "bayesian_deep_learning/libs/model.py": "ea1d9946f766ba83b37a482ee0516c7771e81a47",
  "bayesian_deep_learning/libs/util.py": "5bf86d7fdadbcabf0b1c8cc90f6f0605e1f1545a"
}


def verify(root: Path | None = None) -> dict:
    base = (root if root is not None else
            Path(__file__).resolve().parents[1]/"upstream"/"vbs_original")
    missing, wrong = [], []
    for path, expected in BLOBS.items():
        file = base/path
        if not file.is_file():
            missing.append(path)
            continue
        raw=file.read_bytes()
        actual=hashlib.sha1(
            b"blob "+str(len(raw)).encode("ascii")+b"\x00"+raw).hexdigest()
        if actual != expected:
            wrong.append({"path":path,"expected":expected,"actual":actual})
    return {
        "valid":not missing and not wrong, "revision":REVISION,
        "expected_files":len(BLOBS),
        "matched_files":len(BLOBS)-len(missing)-len(wrong),
        "missing":missing, "mismatches":wrong,
    }


if __name__=="__main__":
    result=verify()
    print(json.dumps(result,indent=2))
    if not result["valid"]:
        sys.exit(2)
