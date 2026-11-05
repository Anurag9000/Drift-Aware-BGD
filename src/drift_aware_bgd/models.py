"""Fixed shared-output architectures. No task-conditioned routing."""
import torch
from torch import nn
from .config import ModelConfig


class MNISTMLP(nn.Module):
    """Padded 32x32 -> 200 -> 200 -> 10, matching the BGD domain-learning family."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        cfg.validate()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(cfg.input_dim, cfg.hidden_dim), nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
