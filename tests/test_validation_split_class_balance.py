"""Prevent class-ordered validation prefixes and preserve historical MNIST order."""
from dataclasses import replace
import torch

from drift_aware_bgd.data import _stratified_indices, build_eval_sets
from drift_aware_bgd.config import StreamConfig


def synthetic_mnist_labels(n_per_class=600):
    return torch.arange(10, dtype=torch.long).repeat_interleave(n_per_class)


def test_stratification_still_exact_and_disjoint():
    y = synthetic_mnist_labels()
    train_idx, val_idx = _stratified_indices(y, val_size=1200, seed=514)
    assert len(train_idx) == 4800 and len(val_idx) == 1200
    assert not (set(train_idx.tolist()) & set(val_idx.tolist()))
    assert torch.equal(torch.sort(torch.cat((train_idx, val_idx))).values,
                       torch.arange(len(y)))
    assert (torch.bincount(y[val_idx], minlength=10) == 120).all()
    assert (torch.bincount(y[train_idx], minlength=10) == 480).all()


def test_first_validation_prefix_contains_every_digit_class():
    y = synthetic_mnist_labels()
    _, val_idx = _stratified_indices(y, val_size=1200, seed=514)
    # This is the same prefix-selection mechanism used by build_eval_sets.
    prefix = y[val_idx[:300]]
    counts = torch.bincount(prefix, minlength=10)
    assert int((counts > 0).sum()) == 10
    # Class-grouped old validation order would yield only digits 0..2.
    assert int(counts.min()) >= 10


def test_stratified_split_and_order_reproduce_from_seed():
    y = synthetic_mnist_labels()
    a = _stratified_indices(y, val_size=1200, seed=101)
    b = _stratified_indices(y, val_size=1200, seed=101)
    assert all(torch.equal(left, right) for left, right in zip(a,b))
    c = _stratified_indices(y, val_size=1200, seed=102)
    assert not torch.equal(a[1], c[1])


def test_zero_validation_preserves_original_dataset_order():
    y = synthetic_mnist_labels()
    train_idx, val_idx = _stratified_indices(y, val_size=0, seed=2019)
    assert torch.equal(train_idx, torch.arange(len(y)))
    assert val_idx.numel() == 0


def test_build_eval_sets_keeps_seeded_validation_prefix():
    y = synthetic_mnist_labels(n_per_class=50)
    images = torch.zeros(len(y), 28, 28, dtype=torch.uint8)
    _, val_idx = _stratified_indices(y, val_size=200, seed=51)
    cfg = StreamConfig(max_eval_examples=120, num_domains=2)
    sets = build_eval_sets(cfg, (images[val_idx], y[val_idx]))
    for _, labels in sets:
        assert torch.equal(labels, y[val_idx[:120]])
        assert int(torch.bincount(labels, minlength=10).min()) > 0
