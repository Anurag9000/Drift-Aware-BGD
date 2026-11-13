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


class CIFARSmallCNN(nn.Module):
    """Shared-label small CNN for 3x32x32 CIFAR appearance drift."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        if cfg.input_dim != 3072 or cfg.backbone != "small_cnn":
            raise ValueError("CIFAR small CNN requires 3072 inputs and small_cnn backbone")
        self.layers=nn.Sequential(
            nn.Conv2d(3,32,kernel_size=3,padding=1),nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,kernel_size=3,padding=1),nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(64*8*8,cfg.hidden_dim),nn.ReLU(),
            nn.Linear(cfg.hidden_dim,cfg.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
