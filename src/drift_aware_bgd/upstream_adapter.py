"""Run the unchanged original authors' BGD update through modern research API."""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import hashlib
from pathlib import Path
import torch
from torch import nn
from .config import BGDConfig
from .optim import DiagonalBGD

UPSTREAM_COMMIT = "275cab5dfd653d45863ba86fd547dec8d3e4f272"


def _assert_original_sha(source: Path, expected_sha: str) -> None:
    """Fail closed if code called 'original' no longer matches original Git blob."""
    data = source.read_bytes()
    actual = hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\x00" + data
    ).hexdigest()
    if actual != expected_sha:
        raise RuntimeError(f"Original BGD source integrity mismatch: {source}")


@lru_cache(maxsize=1)
def original_bgd_class():
    source = (Path(__file__).resolve().parents[2] / "upstream" /
              "bgd_original" / "optimizers_lib" / "bgd_optimizer.py")
    if not source.is_file():
        raise FileNotFoundError(
            f"Pinned BGD source unavailable at {source}; use a complete source checkout"
        )
    _assert_original_sha(source, "35c83810d6a29abd9cf987e387ead5920981ef98")
    spec = importlib.util.spec_from_file_location("_pinned_original_bgd_optimizer", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original BGD optimizer: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BGD


class OriginalBGDAdapter(DiagonalBGD):
    """Uses original gradient aggregation and update equations.

    The posterior-scale fixed point is evaluated with an algebraically
    equivalent stable expression; the pinned upstream source remains intact.
    Monte Carlo sampling is separately seeded.

    Original optimizer state references the same checkpointable mean/std and
    accumulator tensors maintained by the research framework. The upstream
    source file is never modified. The legacy optimizer's force_std=0
    restoration consumes global RNG draws, but the learned posterior does not
    depend on those redundant draws; training/prediction have separate RNGs.
    """

    def __init__(self, model: nn.Module, cfg: BGDConfig):
        if cfg.optimizer != "bgd":
            raise ValueError("OriginalBGDAdapter requires optimizer='bgd'")
        super().__init__(model, cfg)
        groups = [{"params": [p]} for _, p in self.parameters]
        self._upstream = original_bgd_class()(
            groups, std_init=cfg.std_init,
            mean_eta=cfg.mean_eta, mc_iters=cfg.mc_samples,
        )
        self._bind_storage()

    def _bind_storage(self) -> None:
        for (name, _), group in zip(self.parameters, self._upstream.param_groups):
            group["mean_param"] = self.mean[name]
            group["std_param"] = self.std[name]
            group["grad_sum"] = self.acc_g[name]
            group["grad_mul_eps_sum"] = self.acc_h[name]
            group["eps"] = None

    @torch.no_grad()
    def accumulate(self, eps: dict[str, torch.Tensor], batch_size: int,
                   *, gradients_are_means: bool = True) -> None:
        if batch_size < 1:
            raise ValueError("Cannot aggregate zero-sized batch")
        if set(eps) != set(self.mean):
            raise ValueError("Missing/unexpected Monte Carlo perturbation keys")
        for (name, _), group in zip(self.parameters, self._upstream.param_groups):
            if eps[name].shape != self.mean[name].shape:
                raise ValueError(f"Perturbation shape mismatch for {name}")
            group["eps"] = eps[name]
        self._upstream.aggregate_grads(
            batch_size=batch_size if gradients_are_means else 1
        )
        self.mc_taken += 1

    @torch.no_grad()
    def step(self) -> None:
        if self.mc_taken != self.cfg.mc_samples:
            raise RuntimeError(
                f"Expected {self.cfg.mc_samples} MC gradients, got {self.mc_taken}"
            )
        for name, _ in self.parameters:
            self.last_g[name].copy_(self.acc_g[name] / self.mc_taken)
        # Preserve the pinned optimizer's equations while evaluating its
        # posterior-scale fixed point without catastrophic cancellation:
        # sqrt(1 + z**2) - z == exp(-asinh(z)). In summed-loss runs z can
        # become large enough that direct subtraction rounds to zero in
        # float32, even though the mathematical posterior scale is positive.
        for (name, _), group in zip(self.parameters, self._upstream.param_groups):
            mean = group["mean_param"]
            std = group["std_param"]
            e_grad = group["grad_sum"] / self.mc_taken
            e_grad_eps = group["grad_mul_eps_sum"] / self.mc_taken
            mean.add_(-std.square() * e_grad * self.cfg.mean_eta)
            z = e_grad_eps * std / 2
            std.copy_(std * torch.exp(-torch.asinh(z)))
        # Match the original optimizer's parameter restoration semantics.
        self._upstream.randomize_weights(force_std=0)
        # The original code replaces accumulator objects after each update.
        for name, _ in self.parameters:
            self.acc_g[name].zero_()
            self.acc_h[name].zero_()
        self.mc_taken = 0
        self._bind_storage()
        self.assert_finite()
        self.set_to_mean()

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self._bind_storage()
        self._upstream.mc_iters_taken = self.mc_taken



@lru_cache(maxsize=1)
def original_mlp_class():
    """Load the authors' original FC2Layers network from its unmodified source."""
    source = (Path(__file__).resolve().parents[2] / "upstream" /
              "bgd_original" / "models" / "mnist_simple.py")
    if not source.is_file():
        raise FileNotFoundError(f"Pinned original MNIST MLP missing: {source}")
    _assert_original_sha(source, "4c2ab2b53825b4dfa803fcbd45f0b572c26bc47b")
    spec = importlib.util.spec_from_file_location("_pinned_original_bgd_mlp", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original MLP: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FC2Layers


@lru_cache(maxsize=1)
def original_initializer():
    """Load the original init_model dispatcher; return its original callable."""
    source = (Path(__file__).resolve().parents[2] / "upstream" /
              "bgd_original" / "nn_utils" / "init_utils.py")
    if not source.is_file():
        raise FileNotFoundError(f"Pinned original initializer missing: {source}")
    _assert_original_sha(source, "e00d6e1f8720ea66cc34f6092f3820b5bfe9ca1b")
    spec = importlib.util.spec_from_file_location("_pinned_original_bgd_init", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original initializer: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.init_model


class _InitializerLogger:
    def info(self, message: str) -> None:
        # The source initialization expects a logger with an info() method.
        return None


def construct_reference_mlp(cfg: "ModelConfig") -> nn.Module:
    """Build the unmodified original one-head MLP and optional original init."""
    model = original_mlp_class()(
        input_size=cfg.input_dim, layer1_width=cfg.hidden_dim,
        layer2_width=cfg.hidden_dim, num_of_datasets=1,
        num_of_classes=cfg.num_classes)
    if cfg.initialization == "legacy_xavier":
        original_initializer()(model, logger=_InitializerLogger(),
                               conv_type="xavier", bias_type="xavier",
                               bn_init="01")
    return model
