"""Focused RQ1 study plans; planning NEVER executes training.

Unlike the frozen 300-job primary study, fixed-H, recurrence and transients
deliberately vary exposure/dwell. The plans must remain separate strata.
"""
from __future__ import annotations
from dataclasses import replace
from itertools import product
from pathlib import Path

from .config import RunConfig


STUDIES = {
    "ramp_shapes": "Linear/cosine/symmetric-power ramps at matched rate and severity",
    "fixed_hold": "Fixed per-visit stable hold H; changing transition R changes exposure",
    "recurrence": "Explicit A-B-A and A-B-C-A visits with controlled dwell and return",
    "transients": "Short-lived return-to-source pulses at fixed total stream length",
    "transient_recovery": "A-B-A source pulse length, ramp rate and severity with censored home recovery",
    "multi_pulse_recovery": "Multiple independent home-return excursions with controlled event censoring",
    "gaussian_magnitude": "Analytic Gaussian shift size by transition duration",
    "stationary_noise": "Constant distribution with seeded iid observation-noise controls",
    "switch_frequency": "Fixed-horizon switch count x transition duration, with explicit dwell confounding",
    "cifar_corruption": "CIFAR appearance type, severity and transition duration",
    "rotation_magnitude": "Explicit degrees of endpoint rotation by temporal rate",
}

EXPLORATORY_METHODS = ("none", "constant", "uniform", "selective")
PROPOSAL_METHODS = ("none", "proposal_constant", "proposal_global",
                    "proposal_selective")


def _study_conditions(base: RunConfig, study: str):
    s = base.stream
    if study == "ramp_shapes":
        for rate, (ramp, power) in product(
                (50, 200, 800), (("linear", 2.), ("cosine", 2.), ("power", 4.))):
            yield (f"R{rate}-{ramp}{int(power)}", replace(
                s, scenario="balanced", transition_steps=rate,
                severity="strong", ramp=ramp, ramp_power=power))
    elif study == "fixed_hold":
        H = s.fixed_hold_steps or s.total_steps // s.num_domains
        for rate in (0, 50, 200, 800, 3200):
            horizon = s.num_domains*H+(s.num_domains-1)*rate
            yield (f"H{H}-R{rate}", replace(
                s, scenario="fixed_hold", fixed_hold_steps=H,
                total_steps=horizon, transition_steps=rate,
                severity="strong"))
    elif study == "recurrence":
        if s.num_domains < 3:
            raise ValueError("Recurrence study requires at least three sources")
        for sequence, dwell, rate in product(
                ((0,1,0), (0,1,2,0)), (1000, 2000), (0, 200)):
            holds = (dwell,)*len(sequence)
            horizon = sum(holds)+(len(sequence)-1)*rate
            seq_label = "".join(map(str,sequence))
            yield (f"path{seq_label}-H{dwell}-R{rate}", replace(
                s, scenario="custom_visits", visit_domains=sequence,
                visit_holds=holds, transition_steps=rate,
                total_steps=horizon, severity="strong"))
    elif study == "rotation_magnitude":
        if s.name not in {"rotated","continuous_rotation","synthetic_rotation"}:
            raise ValueError("Rotation-magnitude study requires rotation dataset")
        for rate,maximum in product((0,50,200,800),(15.,30.,60.,90.)):
            angles=tuple(maximum*j/(s.num_domains-1)
                         for j in range(s.num_domains))
            yield (f"R{rate}-angle{int(maximum)}",replace(
                s,scenario="balanced",transition_steps=rate,
                rotation_angles=angles,severity="strong"))
    elif study == "switch_frequency":
        # Use exactly A/B source alternation. The total horizon, batch size,
        # transformation severity and endpoint sources remain fixed.
        # Dwell necessarily changes with switch count at fixed T and R;
        # we label this confounding rather than claiming perfect isolation.
        for switches,rate in product((2,4,8,16),(0,50,200)):
            if (switches*rate+(switches+1)>s.total_steps):
                raise ValueError("Frequency study infeasible at current horizon")
            yield (f"K{switches}-R{rate}",replace(
                s,scenario="rapid_switch",num_domains=2,
                switch_count=switches,transition_steps=rate,
                severity="strong"))
    elif study == "stationary_noise":
        for sigma in (0.05,0.10,0.20):
            yield (f"noise_std{sigma}",replace(
                s,scenario="stationary_noise",transition_steps=0,
                stationary_noise_std=sigma))
    elif study == "cifar_corruption":
        if s.name != "cifar10":
            raise ValueError("CIFAR corruption study requires CIFAR dataset/model")
        for corruption, severity, rate in product(
                ("brightness","contrast","blur","color_shift","fixed_noise"),
                ("mild","strong"), (0,200,800)):
            yield (f"{corruption}-{severity}-R{rate}", replace(
                s, scenario="balanced", cifar_corruption=corruption,
                severity=severity, transition_steps=rate))
    elif study == "gaussian_magnitude":
        if s.name != "gaussian":
            raise ValueError("Gaussian magnitude study requires Gaussian data/model protocol")
        for rate, magnitude in product((0, 50, 200, 800), (.5, 1., 2., 4.)):
            yield (f"R{rate}-shift{magnitude}", replace(
                s, scenario="balanced", transition_steps=rate,
                gaussian_shift_scale=magnitude, severity="strong"))
    elif study == "multi_pulse_recovery":
        if s.num_domains<3:
            raise ValueError("Repeated A-B-A-C-A study requires >=3 source domains")
        for sequence,pulse,rate,severity in product(
                ((0,1,0,1,0),(0,1,0,2,0)),
                (50,200),(0,50,200),("mild","strong")):
            stable_home=s.total_steps-2*pulse-4*rate
            if stable_home<3:
                raise ValueError("Insufficient fixed horizon for repeated home visits")
            home_a=stable_home//3
            holds=(home_a,pulse,home_a,pulse,stable_home-2*home_a)
            name="".join(str(domain) for domain in sequence)
            yield (f"path{name}-H{pulse}-R{rate}-{severity}",replace(
                s,scenario="custom_visits",num_domains=max(3,s.num_domains),
                visit_domains=sequence,visit_holds=holds,
                transition_steps=rate,severity=severity))
    elif study == "transients":
        for pulse in (1,10,50,200):
            yield (f"pulse{pulse}", replace(
                s, scenario="pulse", pulse_steps=pulse,
                transition_steps=0, severity="strong"))
    elif study == "transient_recovery":
        for pulse,rate,severity in product(
                (10,50,200),(0,50,200),("mild","strong")):
            if pulse+2*rate+2>s.total_steps:
                raise ValueError(
                    "Pulse recovery grid exceeds fixed horizon; "
                    "increase total_steps or reduce pulse/transition duration")
            yield (f"pulse{pulse}-R{rate}-{severity}",replace(
                s,scenario="pulse",num_domains=2,pulse_steps=pulse,
                transition_steps=rate,severity=severity))
    else:
        raise ValueError(f"Unknown study: {study}")


def _check_methods(base: RunConfig, methods: tuple[str,...]):
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Methods must be nonempty and unique")
    allowed = set(EXPLORATORY_METHODS) | set(PROPOSAL_METHODS)
    if any(m not in allowed for m in methods):
        raise ValueError("Unsupported study method")
    if any(m.startswith("proposal_") for m in methods):
        det = base.detector
        if not (det.mode == "proposal_cusum" and det.enabled and
                det.calibration_sha256 and det.audit_empirically_passed and
                det.audit_sha256 and det.closed_loop_empirically_passed and
                det.closed_loop_audit_sha256):
            raise ValueError("Proposal study requires frozen calibration and passed audits")
        if "proposal_constant" in methods and not base.diffusion.constant_budget_sha256:
            raise ValueError("Proposal constant needs frozen injected-variance budget")


def plan_study(base: RunConfig, *, study: str,
               seeds: tuple[int,...] = (901,),
               methods: tuple[str,...] = EXPLORATORY_METHODS) -> list[RunConfig]:
    """Construct full deterministic paired jobs for one focused RQ1 suite."""
    base.validate()
    if study not in STUDIES:
        raise ValueError("Unknown study")
    seeds, methods = tuple(seeds), tuple(methods)
    if not seeds or len(set(seeds)) != len(seeds) or any(
            isinstance(s,bool) or not isinstance(s,int) or s < 0 for s in seeds):
        raise ValueError("Invalid or duplicate study seeds")
    _check_methods(base, methods)
    if base.bgd.optimizer != "bgd":
        raise ValueError("Focused BGD study requires a BGD optimizer")
    output = Path(base.output_dir)
    planned = []
    for seed, (factor, stream), mode in product(
            seeds, _study_conditions(base,study), methods):
        domain_stream = replace(
            stream, training_seed=seed, transformation_seed=100000+seed)
        cfg = replace(
            base, stream=domain_stream, diffusion=replace(base.diffusion,mode=mode),
            seed=seed, output_dir=str(output / "studies" / study /
                                         factor / mode / f"seed_{seed}"))
        cfg.validate()
        planned.append(cfg)
    if len({job.digest() for job in planned}) != len(planned):
        raise AssertionError("Study planner produced duplicate configurations")
    return planned
