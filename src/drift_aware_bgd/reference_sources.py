"""Published reference provenance. Fetch is explicit; no algorithmic substitution."""
from __future__ import annotations
from pathlib import Path
import json
import subprocess

REFERENCES = {
    "bgd": {
        "url": "https://github.com/igolan/bgd.git",
        "commit": "275cab5dfd653d45863ba86fd547dec8d3e4f272",
        "paper": "https://arxiv.org/abs/1803.10123",
        "integrated": False,
    },
    "foo_vb": {
        "url": "https://github.com/chenzeno/FOO-VB.git",
        "commit": "5aa9aaa4ce10705b0ef40a8e52076486c33df854",
        "paper": "https://arxiv.org/abs/2010.00373",
        "integrated": False,
    },
}

def fetch_reference(method: str, directory: str | Path = "third_party",
                    *, run_git: bool = True) -> dict:
    if method not in REFERENCES:
        raise ValueError("Unknown official reference")
    desc = REFERENCES[method]
    target = Path(directory)/method
    if not run_git:
        return {**desc, "target": str(target), "downloaded": False}
    if target.exists():
        if not (target/".git").exists():
            raise FileExistsError("Target is not a Git repository")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", desc["url"], str(target)],
                       check=True)
    subprocess.run(["git", "-C", str(target), "fetch", "origin", desc["commit"]],
                   check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", desc["commit"]],
                   check=True)
    sha = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"],
                                  text=True).strip()
    if sha != desc["commit"]:
        raise RuntimeError("Reference commit SHA mismatch")
    info = {**desc, "target": str(target), "downloaded": True}
    (target/"DRIFT_BGD_REFERENCE_PROVENANCE.json").write_text(
        json.dumps(info, indent=2)+"\n")
    return info
