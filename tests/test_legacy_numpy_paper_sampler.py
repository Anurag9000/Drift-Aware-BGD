"""Legacy NumPy source sampling and checkpoint integrity in paper-profile stream."""
from dataclasses import replace
import numpy as np
import torch
import pytest
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.paper_profile import OriginalPaperStream


def tiny_stream(*, sampler="legacy_numpy", seed=912):
    cfg = StreamConfig(
        scenario="paper_profile", paper_sampler_backend=sampler,
        num_domains=3, total_steps=24, batch_size=8,
        transition_steps=0, training_seed=seed, transformation_seed=2019)
    images = torch.arange(128*28*28, dtype=torch.int64).remainder(255).to(torch.uint8)
    images = images.reshape(128,28,28)
    labels = torch.arange(128, dtype=torch.long).remainder(10)
    return OriginalPaperStream(cfg, images, labels)


def test_legacy_numpy_full_permutation_matches_source_algorithm():
    stream = tiny_stream()
    expected_numpy = np.random.RandomState(stream.cfg.training_seed)
    expected_assignments = torch.Generator().manual_seed(
        stream.cfg.training_seed+34871)
    for _ in range(12):
        p = stream.schedule.probs[stream.cursor].float()
        assigned = torch.multinomial(p, stream.cfg.batch_size,
                                    replacement=True,
                                    generator=expected_assignments)
        expected = []
        expected_source = []
        for domain in range(stream.cfg.num_domains):
            if p[domain] <= 0:
                continue
            count = int((assigned == domain).sum().item())
            full_permutation = expected_numpy.permutation(len(stream.labels))
            expected.extend(full_permutation[:count].tolist())
            expected_source.extend([domain]*count)
        envelope = stream.next_batch()
        assert envelope.truth.source_indices.tolist() == expected
        assert envelope.truth.source_domains.tolist() == expected_source


def test_original_numpy_sampler_checkpoint_resumes_exactly():
    stream = tiny_stream()
    for _ in range(8):
        stream.next_batch()
    snapshot = stream.state_dict()
    observed = [stream.next_batch().truth.source_indices.clone() for _ in range(5)]
    replay = tiny_stream()
    replay.load_state_dict(snapshot)
    for expected in observed:
        assert torch.equal(replay.next_batch().truth.source_indices, expected)


def test_torch_sampler_legacy_option_remains_independent():
    torch_stream = tiny_stream(sampler="torch")
    numpy_stream = tiny_stream(sampler="legacy_numpy")
    assert torch_stream.cfg.paper_sampler_backend == "torch"
    assert numpy_stream.cfg.paper_sampler_backend == "legacy_numpy"
    assert torch_stream.numpy_rng is None
    assert numpy_stream.numpy_rng is not None


def test_legacy_numpy_sampler_disallowed_in_exposure_balanced_stream():
    cfg = StreamConfig(scenario="balanced", paper_sampler_backend="legacy_numpy")
    with pytest.raises(ValueError, match="only valid for paper_profile"):
        cfg.validate()


def test_sampler_checkpoint_refuses_changed_backend():
    orig = tiny_stream(sampler="legacy_numpy")
    new = tiny_stream(sampler="torch")
    with pytest.raises(ValueError, match="backend"):
        new.load_state_dict(orig.state_dict())
