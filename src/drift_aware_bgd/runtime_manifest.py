"""Deterministic runtime environment and dependency inventory for provenance.

The scientific source hash alone does not capture Python wheels, CUDA driver,
PyTorch runtime, GPU hardware or numerical backend. This report complements
source/data/artifact hashes rather than replacing them.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


PACKAGES=("torch","torchvision","numpy","scipy","river",
          "pandas","matplotlib","pytest")


def _package_versions() -> dict[str,str | None]:
    versions={}
    for name in PACKAGES:
        try:
            versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name]=None
    return versions


def runtime_environment(root: str | Path = ".") -> dict:
    import torch
    root=Path(root).resolve()
    try:
        result=subprocess.run(
            ["git","-C",str(root),"rev-parse","HEAD"],
            check=True,capture_output=True,text=True,timeout=5)
        git_commit=result.stdout.strip()
    except (OSError,subprocess.SubprocessError):
        git_commit=None
    available=bool(torch.cuda.is_available())
    gpu_names=(tuple(torch.cuda.get_device_name(i)
                 for i in range(torch.cuda.device_count()))
                 if available else ())
    try:
        cudnn=torch.backends.cudnn.version()
    except (RuntimeError,AttributeError):
        cudnn=None
    return {
        "schema":"drift-bgd-runtime-environment-v1",
        "python_version":platform.python_version(),
        "python_implementation":platform.python_implementation(),
        "python_executable":sys.executable,
        "platform_system":platform.system(),
        "platform_machine":platform.machine(),
        "platform_release":platform.release(),
        "git_head":git_commit,
        "package_versions":_package_versions(),
        "torch_cuda_build":torch.version.cuda,
        "torch_cudnn_version":cudnn,
        "cuda_available":available,
        "gpu_names":list(gpu_names),
    }


def environment_sha256(report: dict) -> str:
    if report.get("schema")!="drift-bgd-runtime-environment-v1":
        raise ValueError("Unknown runtime environment manifest schema")
    # Ignore the stored digest itself so a saved report is self-verifiable.
    canonical={k:v for k,v in report.items() if k!="runtime_sha256"}
    payload=json.dumps(canonical,sort_keys=True,separators=(",",":"),
                       allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_environment(root: str | Path, output: str | Path) -> dict:
    report=runtime_environment(root)
    report["runtime_sha256"]=environment_sha256(report)
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as handle:
        handle.write(json.dumps(report,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return report
