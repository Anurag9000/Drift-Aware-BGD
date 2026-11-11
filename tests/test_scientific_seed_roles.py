"""The fixed source-first seed streams must never cross scientific roles."""
import pytest
from drift_aware_bgd.seed_splits import (
    SEED_ROLES, assert_reserved_seed_separation,
)


def test_source_first_role_sets_are_pairwise_disjoint():
    union=set()
    for role, seeds in SEED_ROLES.items():
        assert seeds, role
        assert union.isdisjoint(seeds), role
        union.update(seeds)
    assert SEED_ROLES["confirmatory"]=={41,42,43,44,45}


@pytest.mark.parametrize("role,seed", [
    ("detector_normalizer",9701),
    ("detector_threshold",9703),
    ("detector_threshold",9704),
    ("detector_threshold",9705),
    ("passive_audit",9706),
    ("passive_audit",9707),
    ("q_budget",9702),
    ("q_budget",9710),
    ("q_budget",9711),
    ("closed_loop",9720),
    ("closed_loop",9721),
    ("engineering",901),
    ("confirmatory",41),
])
def test_own_role_seed_is_allowed(role,seed):
    assert_reserved_seed_separation(seed,seed,role=role)


@pytest.mark.parametrize("role,seed",[
    ("detector_normalizer",41),
    ("detector_normalizer",901),
    ("detector_threshold",9701),
    ("detector_threshold",9702),
    ("passive_audit",9720),
    ("passive_audit",9710),
    ("closed_loop",9707),
    ("closed_loop",9711),
    ("q_budget",9720),
    ("q_budget",9705),
    ("q_budget",41),
    ("confirmatory",9701),
])
def test_cross_role_model_seed_is_forbidden(role,seed):
    with pytest.raises(ValueError,match="reserved"):
        assert_reserved_seed_separation(seed, 99999, role=role)


def test_training_stream_seed_checked_independently_of_model_seed():
    with pytest.raises(ValueError,match="reserved"):
        assert_reserved_seed_separation(88888,9706,role="closed_loop")


def test_extra_replication_seeds_and_invalid_roles():
    assert_reserved_seed_separation(85001,85002,role="closed_loop")
    with pytest.raises(ValueError,match="Unknown"):
        assert_reserved_seed_separation(1,1,role="unknown")
