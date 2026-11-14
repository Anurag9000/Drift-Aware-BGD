"""Predeclared random-seed roles for source-first scientific experimentation.

Random-seed independence is distinct from data-example disjointness. These
constraints protect the documented primary research protocol from accidentally
reusing an engineering, calibration, audit or confirmatory random stream.
Unregistered extra seeds are accepted for explicitly replicated stages, but
cannot be inferred to be distinct from unseen external experiments.
"""
from __future__ import annotations

SEED_ROLES = {
    "confirmatory": frozenset({41, 42, 43, 44, 45}),
    "engineering": frozenset({901}),
    "detector_normalizer": frozenset({9701}),
    "detector_threshold": frozenset({9703, 9704, 9705}),
    "passive_audit": frozenset({9706, 9707}),
    "q_budget": frozenset({9702, 9710, 9711}),
    "closed_loop": frozenset({9720, 9721}),
    "gate_budget_fit": frozenset({9740, 9741, 9742}),
    "gate_budget_audit": frozenset({9750, 9751}),
}


def assert_reserved_seed_separation(
    seed: int, training_seed: int, *, role: str,
) -> None:
    """Refuse seed identities reserved for ANY other experimental role."""
    if role not in SEED_ROLES:
        raise ValueError(f"Unknown scientific seed role: {role}")
    if (isinstance(seed, bool) or isinstance(training_seed, bool) or
            not isinstance(seed, int) or not isinstance(training_seed, int)):
        raise ValueError("Model and training-stream seeds must be integers")
    for other_role, reserved in SEED_ROLES.items():
        if other_role != role and (seed in reserved or training_seed in reserved):
            raise ValueError(
                f"Experiment for {role} reused a random seed reserved "
                f"for {other_role}: model={seed}, training_stream={training_seed}")
