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
    # The validation pool should remain representative before evaluator re-sampling.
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


def test_build_eval_sets_restratifies_with_fixed_evaluator_seed():
    y = synthetic_mnist_labels(n_per_class=50)
    images = torch.zeros(len(y), 28, 28, dtype=torch.uint8)
    _, val_idx = _stratified_indices(y, val_size=200, seed=51)
    cfg = StreamConfig(max_eval_examples=120, num_domains=2)
    sets = build_eval_sets(cfg, (images[val_idx], y[val_idx]))
    _, chosen = _stratified_indices(y[val_idx], val_size=120, seed=131071)
    for _, labels in sets:
        assert torch.equal(labels, y[val_idx][chosen])
        assert (torch.bincount(labels, minlength=10) == 12).all()


def test_full_historical_evaluation_retains_native_example_order():
    y = synthetic_mnist_labels(n_per_class=8)
    images = torch.zeros(len(y), 28, 28, dtype=torch.uint8)
    cfg = StreamConfig(num_domains=2, scenario="paper_profile",
                       max_eval_examples=len(y))
    sets = build_eval_sets(cfg, (images, y))
    for _, labels in sets:
        assert torch.equal(labels, y)


def test_evaluator_subset_is_training_seed_independent():
    from dataclasses import replace
    y = synthetic_mnist_labels(n_per_class=50)
    images = torch.zeros(len(y), 28, 28, dtype=torch.uint8)
    cfg = StreamConfig(max_eval_examples=120, num_domains=2)
    a = build_eval_sets(cfg, (images, y))
    b = build_eval_sets(replace(cfg, training_seed=9001), (images, y))
    assert torch.equal(a[0][1], b[0][1])
