"""Validated, serializable scientific configuration; no implicit task information."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal
import hashlib
import json
import math


def _positive_int(name: str, value: object, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(*values: object) -> None:
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Configuration contains an invalid nonfinite/non-numeric value: {value!r}")


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 1024
    hidden_dim: int = 200
    num_classes: int = 10
    backbone: Literal["mlp", "small_cnn"] = "mlp"
    source_architecture: Literal["modern", "original"] = "modern"
    initialization: Literal["pytorch_default", "legacy_xavier"] = "pytorch_default"

    def validate(self) -> None:
        for name in ("input_dim", "hidden_dim", "num_classes"):
            _positive_int(name, getattr(self, name))
        if min(self.input_dim, self.hidden_dim, self.num_classes) < 1:
            raise ValueError("All architecture dimensions must be positive")
        if self.backbone not in {"mlp", "small_cnn"}:
            raise ValueError("Unknown neural backbone")
        if self.source_architecture not in {"modern", "original"}:
            raise ValueError("Unknown model source architecture")
        if self.initialization not in {"pytorch_default", "legacy_xavier"}:
            raise ValueError("Unknown neural-network initialization")


@dataclass(frozen=True)
class BGDConfig:
    std_init: float = 0.06
    mean_eta: float = 1.0
    # Source BGD sums the likelihood over the minibatch; mean is an
    # explicitly named non-source-parity ablation, never the default.
    gradient_reduction: Literal["sum", "mean"] = "sum"
    mc_samples: int = 10
    prediction_samples: int = 10
    min_std: float = 1e-8
    optimizer: Literal["bgd", "sgd", "adam", "foo_vb"] = "bgd"
    foo_alpha: float = 0.5
    foo_eta: float = 1.0
    backend: Literal["independent", "original"] = "independent"
    point_lr: float = 0.03
    # Track B diagnostics; defaults preserve legacy configuration identity.
    track_b_variant: Literal["standard", "frozen_std", "uniform_mean", "mean_only"] = "standard"
    track_b_sampling: Literal["independent", "antithetic"] = "independent"
    track_b_precision: Literal["float32", "float64"] = "float32"
    track_b_record_updates: bool = False

    def validate(self) -> None:
        _finite(self.std_init, self.mean_eta, self.min_std, self.point_lr,
                self.foo_alpha, self.foo_eta)
        if not isinstance(self.track_b_record_updates, bool):
            raise ValueError("Track B update recording must be boolean")
        if self.track_b_variant not in {"standard", "frozen_std", "uniform_mean", "mean_only"}:
            raise ValueError("Unknown Track B diagnostic variant")
        if self.track_b_sampling not in {"independent", "antithetic"}:
            raise ValueError("Unknown Track B MC sampling")
        if self.track_b_precision not in {"float32", "float64"}:
            raise ValueError("Unknown Track B precision")
        if (self.track_b_variant != "standard" or self.track_b_sampling != "independent") and (
                self.optimizer != "bgd" or self.backend != "original"):
            raise ValueError("Track B BGD diagnostics require original-source backend")
        if self.track_b_sampling == "antithetic" and self.mc_samples % 2:
            raise ValueError("Antithetic sampling requires an even K")
        if self.track_b_variant == "mean_only" and self.track_b_sampling != "independent":
            raise ValueError("Mean-only training cannot also be antithetic")
        if self.track_b_record_updates and self.optimizer == "foo_vb":
            raise ValueError("Track B update recording is undefined for FOO-VB")
        if self.backend == "original" and self.min_std != 1e-8:
            raise ValueError("The pinned original backend applies no min_std floor")
        if self.gradient_reduction not in {"sum", "mean"}:
            raise ValueError("BGD gradient reduction must be sum or mean")
        _positive_int("mc_samples", self.mc_samples)
        _positive_int("prediction_samples", self.prediction_samples)
        if not (0 < self.std_init < 10 and 0 < self.mean_eta <= 100):
            raise ValueError("Invalid BGD Gaussian/mean-eta initialization")
        if self.mc_samples < 1 or self.prediction_samples < 1 or self.min_std <= 0:
            raise ValueError("MC sample counts and min_std must be positive")
        if self.backend not in {"independent", "original"}:
            raise ValueError("Unknown BGD backend")
        if self.optimizer not in {"bgd", "sgd", "adam", "foo_vb"} or self.point_lr <= 0:
            raise ValueError("Unknown optimizer or nonpositive point learning rate")
        if not (0 < self.foo_alpha < 1 and self.foo_eta > 0):
            raise ValueError("Invalid matrix FOO-VB initialization or mean-step parameter")


@dataclass(frozen=True)
class DetectorConfig:
    enabled: bool = True
    mode: Literal["ema", "proposal_cusum", "off"] = "ema"
    calibration: dict[str, dict[str, float]] | None = None
    calibration_sha256: str | None = None  # Pinned validation reference document
    thresholds_calibrated: bool = False  # Disjoint stationary alarm-budget validation
    threshold_holdout_runs: int = 0       # Independent stationary validation replicates
    threshold_holdout_steps: int = 0      # Combined source minibatches
    audit_sha256: str | None = None
    audit_empirically_passed: bool = False
    closed_loop_audit_sha256: str | None = None
    closed_loop_empirically_passed: bool = False
    cusum_weights: tuple[float, float, float] = (0.5, 0.25, 0.25)
    cusum_kappa: float = 0.35
    cusum_instantaneous: bool = False
    cusum_low: float = 1.0
    cusum_high: float = 5.0
    cusum_max: float = 100.0
    # Opt-in follow-up interventions; defaults preserve original detector.
    cusum_leak: float = 1.0
    cusum_anti_windup: bool = False
    cusum_fast_decay: float = 0.7
    cusum_slow_decay: float = 0.98
    record_full_posterior_kl: bool = False
    kl_evidence_basis: Literal["total", "likelihood_only"] = "total"
    warmup_steps: int = 200
    reference_rate: float = 0.003
    fast_decay: float = 0.85
    persistent_decay: float = 0.98
    excess_threshold: float = 0.5
    fast_low: float = 0.15
    fast_high: float = 1.5
    persistent_low: float = 0.08
    persistent_high: float = 0.8
    # alarm_*, quiet_consecutive and cooldown_steps drive the EMA detector only;
    # proposal_cusum maps cusum_low..cusum_high to volatility and alarms at 0.5.
    alarm_high: float = 0.60
    alarm_low: float = 0.25
    alarm_consecutive: int = 3
    quiet_consecutive: int = 5
    cooldown_steps: int = 30
    z_clip: float = 10.0
    use_gradient_conflict: bool = False
    gradient_decay: float = 0.99
    gradient_weight: float = 0.25

    def validate(self) -> None:
        for name in ("warmup_steps", "cooldown_steps", "alarm_consecutive", "quiet_consecutive"):
            _positive_int(name, getattr(self, name), minimum=0)
        _finite(self.reference_rate, self.fast_decay, self.persistent_decay,
                self.excess_threshold, self.fast_low, self.fast_high,
                self.persistent_low, self.persistent_high, self.alarm_high,
                self.alarm_low, self.z_clip, self.gradient_decay, self.gradient_weight)
        if self.mode not in {"ema", "proposal_cusum", "off"}:
            raise ValueError("Unknown detector implementation")
        if not isinstance(self.thresholds_calibrated, bool):
            raise ValueError("thresholds_calibrated must be boolean")
        for field in ("threshold_holdout_runs", "threshold_holdout_steps"):
            _positive_int(field, getattr(self, field), minimum=0)
        if not isinstance(self.audit_empirically_passed, bool):
            raise ValueError("audit_empirically_passed must be boolean")
        if not isinstance(self.closed_loop_empirically_passed, bool):
            raise ValueError("closed_loop_empirically_passed must be boolean")
        if self.closed_loop_audit_sha256 is not None and (
                not isinstance(self.closed_loop_audit_sha256, str) or
                len(self.closed_loop_audit_sha256) != 64 or
                any(x not in "0123456789abcdef" for x in self.closed_loop_audit_sha256)):
            raise ValueError("Invalid closed-loop audit SHA256")
        if self.audit_sha256 is not None and (
                not isinstance(self.audit_sha256, str) or
                len(self.audit_sha256) != 64 or
                any(x not in "0123456789abcdef" for x in self.audit_sha256)):
            raise ValueError("Invalid frozen CUSUM audit SHA256")
        if self.kl_evidence_basis not in {"total", "likelihood_only"}:
            raise ValueError("Unknown posterior-KL evidence basis")
        if self.calibration_sha256 is not None:
            if (not isinstance(self.calibration_sha256, str) or
                    len(self.calibration_sha256) != 64 or
                    any(c not in "0123456789abcdef" for c in self.calibration_sha256)):
                raise ValueError("Invalid frozen detector calibration SHA256")
        if not isinstance(self.cusum_instantaneous, bool):
            raise ValueError("CUSUM instantaneous ablation must be boolean")
        if not isinstance(self.record_full_posterior_kl, bool):
            raise ValueError("record_full_posterior_kl must be bool")
        _finite(self.cusum_kappa, self.cusum_low, self.cusum_high,
                self.cusum_max, self.cusum_fast_decay, self.cusum_slow_decay,
                *self.cusum_weights)
        _finite(self.cusum_leak)
        if not 0 <= self.cusum_leak <= 1 or not isinstance(self.cusum_anti_windup, bool):
            raise ValueError("Invalid CUSUM leak/anti-windup configuration")
        if not (len(self.cusum_weights) == 3 and
                all(x >= 0 for x in self.cusum_weights) and
                abs(sum(self.cusum_weights)-1) <= 1e-8):
            raise ValueError("CUSUM weights must be nonnegative and sum to one")
        if not (0 <= self.cusum_low < self.cusum_high <= self.cusum_max and
                0 <= self.cusum_kappa < self.cusum_max and
                0 < self.cusum_fast_decay < self.cusum_slow_decay < 1):
            raise ValueError("Invalid proposal CUSUM settings")
        if self.mode == "off" and self.enabled:
            raise ValueError("Null detector must have enabled=False")
        if self.mode == "proposal_cusum" and self.enabled:
            if not isinstance(self.calibration, dict) or set(self.calibration) != {
                    "surprise", "kl", "conflict"}:
                raise ValueError("Proposal CUSUM requires frozen three-signal calibration")
            for signal in ("surprise", "kl", "conflict"):
                stat = self.calibration[signal]
                if not isinstance(stat, dict) or set(stat) != {
                        "median", "mad", "scale_floor"}:
                    raise ValueError(f"Incomplete calibration of {signal}")
                _finite(stat["median"], stat["mad"], stat["scale_floor"])
                if stat["mad"] < 0 or stat["scale_floor"] <= 0:
                    raise ValueError("Invalid robust stationary calibration")
        if not isinstance(self.enabled, bool) or not isinstance(self.use_gradient_conflict, bool):
            raise ValueError("Detector enable/conflict flags must be booleans")
        # EMA needs a minimum adaptation history; the causal CUSUM may
        # explicitly disable warmup in controlled unit/stress experiments.
        if ((self.mode == "ema" and self.warmup_steps < 2) or
                self.warmup_steps < 0 or self.cooldown_steps < 0):
            raise ValueError("Invalid detector temporal settings")
        if self.alarm_consecutive < 1 or self.quiet_consecutive < 1:
            raise ValueError("Alarm persistence must be >=1")
        for x in (self.reference_rate, self.fast_decay, self.persistent_decay,
                  self.gradient_decay):
            if not 0 < x < 1:
                raise ValueError("EMA rates must be between zero and one")
        if self.fast_decay >= self.persistent_decay:
            raise ValueError("Fast average must decay faster than persistent average")
        if not (self.fast_low < self.fast_high and
                self.persistent_low < self.persistent_high and
                self.alarm_low < self.alarm_high):
            raise ValueError("Detector threshold ordering is invalid")
        if self.gradient_weight < 0 or self.z_clip <= 0:
            raise ValueError("Invalid gradient weight or clipping")


@dataclass(frozen=True)
class DiffusionConfig:
    mode: Literal["none", "constant", "uniform", "selective", "rate_selective", "oracle",
                  "proposal_constant", "proposal_global", "proposal_selective",
                  "proposal_gate_power", "proposal_gate_inverse",
                  "proposal_gate_threshold", "proposal_gate_tensorwise"] = "none"
    strength: float = 1e-3
    constant_level: float = 0.5
    min_gate: float = 0.05
    exponent: float = 1.0
    gate_threshold: float = 0.5
    max_std_multiplier: float = 2.0
    rate_gain: float = 1.0
    max_added_variance_ratio: float = 0.5  # Proposal q_max: cap on Q / initial_variance
    # Optional safeguards, distinct from the original proposal and all legacy runs.
    max_precision_discount: float | None = None
    max_cumulative_variance_ratio: float | None = None
    max_prior_variance_ratio: float | None = None
    temporal_gate: Literal["identity","ema","delay","hysteresis","burst"] = "identity"
    temporal_ema_decay: float = 0.9
    temporal_delay_steps: int = 10
    temporal_on_threshold: float = 0.65
    temporal_off_threshold: float = 0.25
    temporal_burst_steps: int = 20
    constant_budget_sha256: str | None = None  # Frozen validation-derived budget document
    constant_budget_source_runs: int = 0
    constant_budget_source_steps: int = 0
    matched_q_calibration_sha256: str | None = None
    matched_q_audit_sha256: str | None = None
    matched_q_calibration_path: str | None = None
    matched_q_audit_path: str | None = None

    def validate(self) -> None:
        if self.mode not in {"none", "constant", "uniform", "selective", "rate_selective", "oracle",
                             "proposal_constant", "proposal_global", "proposal_selective",
                             "proposal_gate_power", "proposal_gate_inverse",
                             "proposal_gate_threshold", "proposal_gate_tensorwise"}:
            raise ValueError(f"Unknown diffusion mode: {self.mode!r}")
        _finite(self.strength, self.constant_level, self.min_gate,
                self.exponent, self.gate_threshold, self.max_std_multiplier, self.rate_gain,
                self.max_added_variance_ratio,
                self.temporal_ema_decay,self.temporal_on_threshold,
                self.temporal_off_threshold)
        if self.temporal_gate not in {
                "identity","ema","delay","hysteresis","burst"}:
            raise ValueError("Unknown causal temporal diffusion gate")
        if (not 0<=self.temporal_ema_decay<1 or
                not 0<=self.temporal_off_threshold<
                    self.temporal_on_threshold<=1):
            raise ValueError("Invalid temporal smoothing or hysteresis thresholds")
        _positive_int("temporal_delay_steps",self.temporal_delay_steps,minimum=1)
        _positive_int("temporal_burst_steps",self.temporal_burst_steps,minimum=1)
        if self.strength < 0 or not 0 <= self.constant_level <= 1:
            raise ValueError("Invalid process-noise parameters")
        if not 0 <= self.min_gate <= 1 or self.exponent <= 0 or not 0 <= self.gate_threshold <= 1:
            raise ValueError("Invalid parameter plasticity gate")
        if self.rate_gain < 0:
            raise ValueError("Rate gain cannot be negative")
        if self.max_std_multiplier < 1:
            raise ValueError("Max std multiplier must be >= 1")
        if self.max_added_variance_ratio <= 0:
            raise ValueError("Proposal injected-variance cap must be positive")
        safeguards = (self.max_precision_discount, self.max_cumulative_variance_ratio,
                      self.max_prior_variance_ratio)
        if any(v is not None for v in safeguards) and not self.mode.startswith("proposal_"):
            raise ValueError("Follow-up safeguards require proposal process noise")
        for v in safeguards:
            if v is not None:
                _finite(v)
        if self.max_precision_discount is not None and not 0 <= self.max_precision_discount < 1:
            raise ValueError("Precision discount cap must be in [0,1)")
        if self.max_cumulative_variance_ratio is not None and self.max_cumulative_variance_ratio < 0:
            raise ValueError("Cumulative variance budget must be nonnegative")
        if self.max_prior_variance_ratio is not None and self.max_prior_variance_ratio <= 0:
            raise ValueError("Prior variance ceiling must be positive")
        _positive_int("constant_budget_source_runs", self.constant_budget_source_runs,
                      minimum=0)
        _positive_int("constant_budget_source_steps", self.constant_budget_source_steps,
                      minimum=0)
        if self.constant_budget_sha256 is not None:
            if (not isinstance(self.constant_budget_sha256, str) or
                    len(self.constant_budget_sha256) != 64 or
                    any(x not in "0123456789abcdef" for x in self.constant_budget_sha256)):
                raise ValueError("constant_budget_sha256 must be a 64-digit lowercase SHA256")
        frozen_q=(self.matched_q_calibration_sha256,self.matched_q_audit_sha256,
                  self.matched_q_calibration_path,self.matched_q_audit_path)
        if any(x is not None for x in frozen_q):
            if not all(isinstance(x,str) and x for x in frozen_q):
                raise ValueError("Matched-Q proofs require both paths and both SHA256 hashes")
            for digest in frozen_q[:2]:
                if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("Matched-Q evidence has invalid SHA256")
            if self.mode not in {"none","proposal_selective",
                    "proposal_global","proposal_gate_power",
                    "proposal_gate_inverse","proposal_gate_threshold",
                    "proposal_gate_tensorwise"}:
                raise ValueError("Matched-Q proof bound to unsupported diffusion method")


@dataclass(frozen=True)
class StreamConfig:
    name: Literal["permuted", "rotated", "continuous_rotation", "synthetic", "synthetic_rotation", "gaussian", "cifar10"] = "permuted"
    scenario: Literal["balanced", "stationary", "stationary_chunks", "recurrence", "pulse", "rapid_switch", "trajectory", "paper_profile", "fixed_hold", "custom_visits", "stationary_noise"] = "balanced"
    pulse_steps: int = 200
    paper_beta: float = 3.0
    paper_sampler_backend: Literal["torch", "legacy_numpy"] = "torch"
    switch_count: int = 8
    stationary_domain: int = 0
    chunk_steps: int = 100
    stationary_noise_std: float = 0.0
    batch_pure_mixture: bool = False
    cifar_corruption: Literal["brightness", "contrast", "blur", "color_shift", "fixed_noise", "none"] = "brightness"
    cifar_severity_scale: float = 0.3
    gaussian_dim: int = 16
    gaussian_train_size: int = 10000
    gaussian_test_size: int = 10000
    gaussian_class_separation: float = 3.0
    gaussian_std: float = 1.0
    gaussian_shift_scale: float = 2.0
    track_b_gaussian_kind: Literal["translated", "nuisance_covariate", "conditional_cycle"] = "translated"
    track_b_label_rate: float = 0.0
    track_b_label_start: int = 0  # zero-based update, inclusive
    track_b_label_steps: int = 0
    fixed_hold_steps: int = 0
    visit_domains: tuple[int, ...] = ()
    visit_holds: tuple[int, ...] = ()
    num_domains: int = 5
    total_steps: int = 20_000
    batch_size: int = 128
    transition_steps: int = 200
    ramp: Literal["linear", "cosine", "power"] = "linear"
    ramp_power: float = 2.0
    rotation_angles: tuple[float, ...] = ()
    severity: Literal["mild", "medium", "strong"] = "strong"
    validation_size: int = 5_000
    training_seed: int = 42
    transformation_seed: int = 121
    max_eval_examples: int = 1000

    def validate(self) -> None:
        if self.name not in {"permuted", "rotated", "continuous_rotation",
                             "synthetic", "synthetic_rotation", "gaussian", "cifar10"}:
            raise ValueError(f"Unknown stream dataset: {self.name!r}")
        if self.scenario not in {"balanced", "stationary", "stationary_chunks",
                                 "recurrence", "pulse", "rapid_switch", "trajectory",
                                 "paper_profile", "fixed_hold", "custom_visits",
                                 "stationary_noise"}:
            raise ValueError(f"Unknown stream scenario: {self.scenario!r}")
        if self.ramp not in {"linear", "cosine", "power"} or self.severity not in {
                "mild", "medium", "strong"}:
            raise ValueError("Unknown stream ramp or shift severity")
        for name in ("num_domains", "total_steps", "batch_size", "transition_steps",
                     "pulse_steps", "switch_count", "stationary_domain",
                     "chunk_steps", "fixed_hold_steps", "gaussian_dim",
                     "gaussian_train_size", "gaussian_test_size",
                     "validation_size", "training_seed",
                     "transformation_seed", "max_eval_examples"):
            _positive_int(name, getattr(self, name), minimum=0)
        _finite(self.paper_beta, self.ramp_power, self.cifar_severity_scale,
                self.stationary_noise_std,
                self.gaussian_class_separation,
                self.gaussian_std, self.gaussian_shift_scale)
        _finite(self.track_b_label_rate)
        _positive_int("track_b_label_start", self.track_b_label_start, minimum=0)
        _positive_int("track_b_label_steps", self.track_b_label_steps, minimum=0)
        if not 0 <= self.track_b_label_rate <= 1:
            raise ValueError("Invalid Track B label corruption rate")
        if self.track_b_label_rate:
            if (self.scenario != "stationary" or self.name == "continuous_rotation" or
                    self.track_b_label_steps < 1 or
                    self.track_b_label_start + self.track_b_label_steps > self.total_steps):
                raise ValueError("Label-corruption window requires a valid stationary stream")
        elif self.track_b_label_start or self.track_b_label_steps:
            raise ValueError("Inactive label corruption must have zero window")
        if self.track_b_gaussian_kind not in {"translated", "nuisance_covariate", "conditional_cycle"}:
            raise ValueError("Unknown Track B Gaussian construction")
        if self.track_b_gaussian_kind != "translated" and self.name != "gaussian":
            raise ValueError("Track B Gaussian construction requires Gaussian data")
        if self.track_b_gaussian_kind == "nuisance_covariate" and self.gaussian_dim < 11:
            raise ValueError("Nuisance shift requires a coordinate outside ten class coordinates")
        if self.stationary_noise_std < 0:
            raise ValueError("Stationary noise standard deviation must be nonnegative")
        if self.scenario == "stationary_noise" and self.stationary_noise_std <= 0:
            raise ValueError("Stationary-noise control requires positive noise")
        if self.scenario != "stationary_noise" and self.stationary_noise_std != 0:
            raise ValueError("Nonstationary streams must not silently add stationary-noise control")
        if self.num_domains < 2 or self.batch_size < 2:
            raise ValueError("Use at least two domains and batch size >= 2")
        if not 0 <= self.stationary_domain < self.num_domains:
            raise ValueError("stationary_domain out of bounds")
        if self.total_steps < self.num_domains:
            raise ValueError("total_steps too short")
        if not isinstance(self.batch_pure_mixture,bool) or (self.batch_pure_mixture and self.scenario!="balanced"):
            raise ValueError("Batch-pure mixture requires balanced schedule")
        if self.scenario == "balanced" and self.total_steps % self.num_domains:
            raise ValueError("Balanced total_steps must be divisible by num_domains")
        budget = self.total_steps // self.num_domains
        if self.transition_steps < 0 or self.transition_steps % 2:
            raise ValueError("transition_steps must be nonnegative and even")
        if self.scenario == "balanced" and self.transition_steps > budget:
            raise ValueError("Transition longer than per-domain budget")
        if self.scenario == "fixed_hold":
            if self.fixed_hold_steps < 1:
                raise ValueError("fixed_hold requires positive fixed_hold_steps")
            expected = (self.num_domains * self.fixed_hold_steps +
                        (self.num_domains-1)*self.transition_steps)
            if self.total_steps != expected:
                raise ValueError("fixed_hold horizon does not match visit schedule")
        if self.scenario == "custom_visits":
            domains, holds = self.visit_domains, self.visit_holds
            if (not isinstance(domains,(list,tuple)) or
                    not isinstance(holds,(list,tuple)) or
                    len(domains)<2 or len(domains)!=len(holds)):
                raise ValueError("Invalid custom visit sequences")
            if (any(isinstance(d,bool) or not isinstance(d,int) or
                    not 0<=d<self.num_domains for d in domains) or
                    any(isinstance(h,bool) or not isinstance(h,int) or h<1
                        for h in holds) or
                    any(a==b for a,b in zip(domains,domains[1:]))):
                raise ValueError("Invalid custom visit domains or holds")
            if self.total_steps != sum(holds)+(len(domains)-1)*self.transition_steps:
                raise ValueError("custom_visits horizon does not match visits")
        if self.cifar_corruption not in {"brightness","contrast","blur","color_shift","fixed_noise","none"} or self.cifar_severity_scale < 0:
            raise ValueError("Invalid CIFAR appearance corruption")
        if self.scenario == "trajectory" and self.name not in {
                "continuous_rotation", "synthetic_rotation"}:
            raise ValueError("Continuous trajectory requires continuous-rotation data")
        if self.rotation_angles:
            if self.name not in {"rotated","continuous_rotation","synthetic_rotation"}:
                raise ValueError("Explicit rotation angles require a rotation benchmark")
            if (not isinstance(self.rotation_angles,(tuple,list)) or
                    len(self.rotation_angles)!=self.num_domains):
                raise ValueError("Rotation angles must match the domain count")
            _finite(*self.rotation_angles)
            if any(abs(float(a))>360 for a in self.rotation_angles):
                raise ValueError("Rotation angles outside +/-360 degrees")
        if self.name == "gaussian":
            if (self.gaussian_dim < 10 or self.gaussian_train_size < 10 or
                    self.gaussian_test_size < 10 or self.validation_size < 10 or
                    self.gaussian_class_separation <= 0 or self.gaussian_std <= 0 or
                    self.gaussian_shift_scale < 0):
                raise ValueError("Invalid Gaussian population configuration")
        if self.paper_beta <= 1:
            raise ValueError("Paper profile beta must be >1")
        if self.paper_sampler_backend not in {"torch", "legacy_numpy"}:
            raise ValueError("Unknown original-paper source sampler")
        if self.scenario != "paper_profile" and self.paper_sampler_backend != "torch":
            raise ValueError("Legacy numpy sampling is only valid for paper_profile")
        if self.chunk_steps < 1:
            raise ValueError("chunk_steps must be positive")
        if self.pulse_steps < 1 or self.switch_count < 1:
            raise ValueError("Invalid pulse/switch settings")
        rotation_names = {"continuous_rotation", "synthetic_rotation"}
        if self.scenario == "trajectory" and self.name not in rotation_names:
            raise ValueError("Continuous trajectory requires a rotation data source")
        if self.name in rotation_names and self.scenario not in {"trajectory", "stationary"}:
            raise ValueError("Rotation data sources support trajectory or stationary endpoint calibration")
        if self.ramp_power <= 0 or self.validation_size < 0 or self.max_eval_examples < 1:
            raise ValueError("Invalid stream transformation/evaluation settings")


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    bgd: BGDConfig = field(default_factory=BGDConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    seed: int = 42
    device: str = "auto"
    output_dir: str = "results/run"
    evaluation_interval: int = 500
    checkpoint_interval: int = 1000
    prediction_interval: int = 1
    strict_determinism: bool = False

    def validate(self) -> None:
        for name in ("seed", "evaluation_interval", "checkpoint_interval", "prediction_interval"):
            _positive_int(name, getattr(self, name), minimum=0)
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty path")
        if not isinstance(self.strict_determinism, bool):
            raise ValueError("strict_determinism must be boolean")
        for obj in (self.model, self.bgd, self.detector, self.diffusion, self.stream):
            obj.validate()
        if self.evaluation_interval < 1 or self.checkpoint_interval < 1:
            raise ValueError("Evaluation/checkpoint intervals must be positive")
        if self.prediction_interval != 1:
            raise ValueError("Prequential prediction must occur on every batch")
        if self.model.num_classes != 10:
            raise ValueError("Task-free classification requires ten shared classes")
        if self.stream.name == "gaussian":
            if self.model.input_dim != self.stream.gaussian_dim or self.model.backbone != "mlp":
                raise ValueError("Gaussian model requires MLP and matching generating dimension")
        elif self.stream.name == "cifar10":
            if self.model.input_dim != 3072:
                raise ValueError("CIFAR model needs 3072 raw input features")
            if self.model.backbone == "small_cnn" and (
                    self.model.source_architecture == "original" or
                    self.bgd.optimizer == "foo_vb"):
                raise ValueError("Original MLP and full-matrix FOO-VB do not support CIFAR CNN")
        elif self.model.input_dim != 1024 or self.model.backbone != "mlp":
            raise ValueError("MNIST/synthetic requires 1024-input MLP")
        if self.detector.mode == "proposal_cusum" and self.bgd.optimizer != "bgd":
            raise ValueError("Three-signal posterior CUSUM requires Bayesian BGD")
        if (self.bgd.track_b_variant != "standard" or
                self.bgd.track_b_sampling != "independent" or
                self.bgd.track_b_precision != "float32" or
                self.stream.track_b_label_rate or
                self.stream.track_b_gaussian_kind != "translated") and self.diffusion.mode != "none":
            raise ValueError("Track B diagnostics must never inject process variance")
        if self.diffusion.temporal_gate!="identity" and (
                self.diffusion.mode not in {"proposal_selective","proposal_global"} or
                self.bgd.optimizer!="bgd" or
                self.detector.mode!="proposal_cusum" or
                not self.detector.enabled):
            raise ValueError(
                "Temporal Q gates require proposal selective/global with causal CUSUM BGD")
        if self.diffusion.mode in {"uniform", "selective", "rate_selective",
                                 "proposal_global", "proposal_selective",
                                 "proposal_gate_power", "proposal_gate_inverse",
                                 "proposal_gate_threshold", "proposal_gate_tensorwise"} and not self.detector.enabled:
            raise ValueError("Gated adaptation requires the task-free detector")
        if self.bgd.optimizer in {"sgd","adam"} and (
                self.bgd.mc_samples != 1 or self.bgd.prediction_samples != 1 or
                self.diffusion.mode != "none"):
            raise ValueError("Point-estimate baselines require K=1 and no posterior diffusion")
        if self.bgd.optimizer == "foo_vb" and self.bgd.gradient_reduction != "sum":
            raise ValueError("FOO-VB must use its source-defined gradient reduction")
        if self.bgd.optimizer == "foo_vb" and (
                self.bgd.backend != "independent" or
                self.diffusion.mode != "none"):
            raise ValueError(
                "Matrix FOO-VB is a separate experimental Bayesian baseline: "
                "it cannot use original diagonal BGD backend or process-noise diffusion")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")

    def as_dict(self) -> dict:
        payload = asdict(self)
        omit_track_b_defaults(payload)
        return payload

    def digest(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> "RunConfig":
        known = {"model", "bgd", "detector", "diffusion", "stream", "seed", "device",
                 "output_dir", "evaluation_interval", "checkpoint_interval",
                 "prediction_interval", "strict_determinism"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        opts = dict(data)
        for key, datacls in (("model", ModelConfig), ("bgd", BGDConfig),
                             ("detector", DetectorConfig), ("diffusion", DiffusionConfig),
                             ("stream", StreamConfig)):
            if key in opts:
                opts[key] = datacls(**opts[key])
        out = cls(**opts)
        out.validate()
        return out

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n")

def omit_track_b_defaults(payload: dict) -> None:
    """Keep legacy JSON/digests byte-compatible for unchanged default fields."""
    for section, defaults in (
        ("detector", {"cusum_leak": 1.0, "cusum_anti_windup": False}),
        ("diffusion", {"max_precision_discount": None, "max_cumulative_variance_ratio": None,
                       "max_prior_variance_ratio": None}),
        ("bgd", {"track_b_variant": "standard", "track_b_sampling": "independent",
                 "track_b_precision": "float32", "track_b_record_updates": False}),
        ("stream", {"track_b_gaussian_kind": "translated", "track_b_label_rate": 0.0,
                    "track_b_label_start": 0, "track_b_label_steps": 0, "batch_pure_mixture": False}),
    ):
        values = payload.get(section)
        if values is None:
            continue
        for key, value in defaults.items():
            if key in values and values[key] == value:
                del values[key]
