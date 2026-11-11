"""Equivalence of original and current 200x200 MLP and historical init."""
import torch
from drift_aware_bgd.config import ModelConfig
from drift_aware_bgd.models import MNISTMLP, count_parameters
from drift_aware_bgd.upstream_adapter import construct_reference_mlp, original_mlp_class


def test_original_shared_classifier_shape_and_output():
    cfg = ModelConfig(source_architecture="original")
    src = construct_reference_mlp(cfg)
    modern = MNISTMLP(cfg)
    assert count_parameters(src) == count_parameters(modern) == 247210
    pairs = [
        (src.layer1[0], modern.layers[1]),
        (src.layer2[0], modern.layers[3]),
        (src.last_layer[0], modern.layers[5]),
    ]
    with torch.no_grad():
        for a,b in pairs:
            b.weight.copy_(a.weight)
            b.bias.copy_(a.bias)
    x = torch.randn(9, 1, 32, 32, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(src(x), modern(x), atol=0, rtol=0)


def test_original_initialization_deterministic_by_seed():
    cfg = ModelConfig(source_architecture="original", initialization="legacy_xavier")
    torch.manual_seed(4411)
    a = construct_reference_mlp(cfg)
    torch.manual_seed(4411)
    b = construct_reference_mlp(cfg)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    assert original_mlp_class().__name__ == "FC2Layers"
