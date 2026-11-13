"""Independent identities for scientific designs, stochastic runs and artifacts.

Legacy RunConfig.digest() intentionally remains unchanged: existing checkpoints
depend on its exact encoding.  These identities are additive and must not be
used to silently reinterpret previously published or frozen manifests.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import RunConfig


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def scientific_condition(cfg: RunConfig) -> dict[str, Any]:
    """Return all scientific choices, excluding seed and execution placement.

    Evaluation cadence changes the retention estimator and remains in scope.
    The detector calibration and constant-budget hashes are scientific inputs.
    Device, output path, checkpoint cadence and randomness are recorded by
    separate identities instead of making a new scientific treatment.
    """
    cfg.validate()
    data = cfg.as_dict()
    for key in (
        "seed", "device", "output_dir", "checkpoint_interval",
        "strict_determinism",
    ):
        data.pop(key)
    data["stream"].pop("training_seed")
    data["stream"].pop("transformation_seed")
    return data


def scientific_condition_id(cfg: RunConfig) -> str:
    return _digest({"schema": "drift-bgd-scientific-condition-v1",
                    "condition": scientific_condition(cfg)})


def stochastic_run_id(cfg: RunConfig) -> str:
    """Include all RNG identities without including the output directory."""
    return _digest({
        "schema": "drift-bgd-stochastic-run-v1",
        "condition_id": scientific_condition_id(cfg),
        "model_seed": cfg.seed,
        "training_seed": cfg.stream.training_seed,
        "transformation_seed": cfg.stream.transformation_seed,
    })


def execution_artifact_id(
    cfg: RunConfig, *, code_fingerprint: str, evaluation_split: str,
    dataset_fingerprints: dict[str, str], resolved_device: str,
) -> str:
    """Identify evidence, rather than only the experimental treatment.

    Dataset SHA256 values must originate from exact content-based hashing.
    Execution placement is intentionally excluded: relocation of the same
    evidence should not change the artifact identity.
    """
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("Unknown evaluator split")
    if not isinstance(resolved_device, str) or not resolved_device.strip():
        raise ValueError("Missing resolved execution device")
    hashes = {"code": code_fingerprint, **dataset_fingerprints}
    if (not dataset_fingerprints or
            any(not isinstance(k, str) or not k for k in hashes) or
            any(not isinstance(v, str) or len(v) != 64 or
                any(c not in "0123456789abcdef" for c in v)
                for v in hashes.values())):
        raise ValueError("Missing or malformed source/dataset SHA256")
    return _digest({
        "schema": "drift-bgd-execution-artifact-v1",
        "stochastic_run_id": stochastic_run_id(cfg),
        "code_fingerprint": code_fingerprint,
        "evaluation_split": evaluation_split,
        "dataset_fingerprints": dataset_fingerprints,
        "resolved_device": resolved_device,
        "strict_determinism": cfg.strict_determinism,
    })
