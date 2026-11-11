"""Published original Permuted-MNIST permutation semantics."""
import random
import torch
import pytest
from dataclasses import replace
from drift_aware_bgd.data import DomainTransformer
from drift_aware_bgd.config import StreamConfig


@pytest.mark.parametrize("seed,num_domains", [(2019, 5), (2019, 10), (2020, 3)])
def test_published_python_random_shuffle_permutations(seed, num_domains):
    cfg = StreamConfig(scenario="paper_profile", num_domains=num_domains,
                       transformation_seed=seed)
    transform = DomainTransformer(cfg)
    source_random = random.Random(seed)
    assert torch.equal(transform.permutations[0], torch.arange(1024))
    for j in range(1, num_domains):
        expected = list(range(1024))
        source_random.shuffle(expected)
        assert torch.equal(transform.permutations[j],
                           torch.tensor(expected, dtype=torch.long))


def test_controlled_permutations_remain_distinct():
    cfg = StreamConfig(scenario="balanced", total_steps=1000,
                       num_domains=5, transition_steps=200)
    historical = replace(cfg, scenario="paper_profile")
    controlled = DomainTransformer(cfg)
    original = DomainTransformer(historical)
    assert torch.equal(controlled.permutations[0], original.permutations[0])
    assert not torch.equal(controlled.permutations[1], original.permutations[1])


def test_original_permutations_do_not_consume_global_random_state():
    cfg = StreamConfig(scenario="paper_profile", transformation_seed=2019)
    state = random.getstate()
    try:
        DomainTransformer(cfg)
        assert random.getstate() == state
    finally:
        random.setstate(state)
