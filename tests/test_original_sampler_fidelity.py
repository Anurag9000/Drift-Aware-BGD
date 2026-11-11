"""Compare original published transition probability code to the modern reference.

Load precisely the two original source functions using AST to avoid importing
the historical torchvision dependency merely to inspect mathematical profiles.
"""
import ast
from pathlib import Path
import pytest
import torch
from drift_aware_bgd.paper_profile import paper_probability_profiles


def _load_original_profiles():
    source = (Path(__file__).resolve().parents[1] / "upstream" /
              "bgd_original" / "utils" / "datasets.py")
    tree = ast.parse(source.read_text(), filename=str(source))
    definitions = [node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name in {
                       "_get_linear_line", "_create_task_probs"}]
    assert len(definitions) == 2
    isolated = ast.Module(body=definitions, type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(isolated, str(source), "exec"), namespace)
    return namespace["_create_task_probs"]


@pytest.mark.parametrize("steps,domains,beta", [
    (1000, 5, 3), (1000, 5, 4), (9380, 10, 4), (4000, 5, 7)
])
def test_historical_paper_profile_equivalence(steps, domains, beta):
    original = _load_original_profiles()
    raw = torch.stack([original(steps, domains, j, beta)
                       for j in range(domains)])
    expected = (raw / raw.sum(dim=0)).transpose(0, 1).double()
    modern = paper_probability_profiles(steps, domains, beta)
    torch.testing.assert_close(modern, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(modern.sum(dim=1),
                               torch.ones(steps, dtype=torch.double),
                               atol=1e-12, rtol=0)


def test_historical_sampler_and_controlled_balanced_are_separate_protocols():
    original = _load_original_profiles()
    raw = torch.stack([original(1000, 5, j, 4)
                       for j in range(5)])
    probs = (raw/raw.sum(0)).T
    assert (probs.max(dim=1).values < 1).any()
    assert probs.shape == (1000, 5)
