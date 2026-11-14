"""Original author pinned BGD source must numerically match multi-step updates."""
import json

import pytest

from drift_aware_bgd.bgd_sequential_parity import (
    sequential_bgd_parity,export_sequential_bgd_parity,
)


@pytest.mark.parametrize("mc_samples,updates,batch_size",[
    (1,5,2),(2,7,5),(3,8,7),
])
def test_original_and_independent_updates_agree_across_multiple_iterations(
        mc_samples,updates,batch_size):
    report=sequential_bgd_parity(seed=100,mc_samples=mc_samples,
        updates=updates,batch_size=batch_size,backbone="toy")
    assert report["all_steps_passed"]
    assert len(report["per_step"])==updates
    assert report["null_process_noise_verified"]
    assert all(row["passed"] for row in report["per_step"])
    assert all(row["original_samples_taken"]==0 and
               row["independent_samples_taken"]==0
               for row in report["per_step"])


def test_pinned_original_mnist_mlp_numerical_parity():
    report=sequential_bgd_parity(
        seed=22,updates=2,mc_samples=1,
        batch_size=3,backbone="original_mnist_mlp")
    assert report["all_steps_passed"]
    assert report["backbone"]=="original_mnist_mlp"
    assert len(report["per_step"])==2
    assert sum(len(row["per_tensor"]) for row in report["per_step"])>=6


def test_parity_report_is_create_only_and_records_source_identity(tmp_path):
    path=tmp_path/"parity.json"
    report=export_sequential_bgd_parity(
        path,seed=4,updates=2,mc_samples=1,batch_size=3)
    saved=json.loads(path.read_text())
    assert saved==report
    assert len(saved["source_fingerprint"])==64
    assert saved["pinned_optimizer"].endswith("bgd_optimizer.py")
    with pytest.raises(FileExistsError):
        export_sequential_bgd_parity(
            path,seed=4,updates=2,mc_samples=1,batch_size=3)


@pytest.mark.parametrize("settings",[
    {"updates":0},{"mc_samples":0},{"batch_size":0},
    {"seed":-1},{"backbone":"unknown"},{"atol":0.,"rtol":0.},
])
def test_invalid_parity_protocol_rejected(settings):
    with pytest.raises(ValueError):
        sequential_bgd_parity(**settings)
