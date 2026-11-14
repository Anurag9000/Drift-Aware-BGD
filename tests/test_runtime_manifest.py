"""Runtime environment identity is a separate reproducibility contract."""
from copy import deepcopy
import json

import pytest

from drift_aware_bgd.runtime_manifest import (
    runtime_environment,environment_sha256,save_environment,
)


def test_runtime_environment_contains_versions_and_hardware(tmp_path):
    report=runtime_environment(tmp_path)
    assert report["schema"]=="drift-bgd-runtime-environment-v1"
    assert report["python_version"]
    assert report["python_executable"]
    assert report["package_versions"]["torch"]
    assert isinstance(report["cuda_available"],bool)
    assert isinstance(report["gpu_names"],list)
    assert len(environment_sha256(report))==64


def test_runtime_hash_changes_with_dependency_version():
    a=runtime_environment(".")
    b=deepcopy(a)
    b["package_versions"]["torch"]="incompatible-wheel"
    assert environment_sha256(a)!=environment_sha256(b)


def test_runtime_manifest_is_create_only(tmp_path):
    out=tmp_path/"runtime.json"
    report=save_environment(tmp_path,out)
    saved=json.loads(out.read_text())
    assert saved["runtime_sha256"]==report["runtime_sha256"]
    assert environment_sha256(saved)==saved["runtime_sha256"]
    with pytest.raises(FileExistsError):
        save_environment(tmp_path,out)
