"""Neural VBS hypothesis-evidence scoring and diversified-source pruning."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from drift_aware_bgd.vbs_beam import (
    branch_log_scores, diverse_beam_indices, normalized_beam_weights,
)


def _authors_pruner():
    file=Path(__file__).resolve().parents[1]/"upstream"/"vbs_original"/"real_data"/"vbs.py"
    spec=importlib.util.spec_from_file_location("_original_vbs_pruner",file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_optimal_beam


@pytest.mark.parametrize("scores,beam_size",[
    ([1.,2.],1),([0.,-1.,1.,2.],2),
    ([1.2,2.3,-4.,9.0,1.3,7.4],3),
    ([0.1,2.,1.9,-1.,0.4,0.5,3.,2.3],4),
    ([0.6,1.7,0.8,0.2,1.1,-4.2,-8.3,2.1,1.,-9.,1.1,0.9],6),
])
def test_diverse_beam_exact_author_source_parity(scores,beam_size):
    expected=_authors_pruner()(np.asarray(scores),beam_size).tolist()
    assert diverse_beam_indices(scores,beam_size=beam_size)==expected


def test_scores_match_author_bernoulli_elbo_formula():
    parents=[-0.8,-2.0,0.5]
    elbos=[-2.,-1.4,-0.3,-2.0,0.1,-0.2]
    bias=0.4
    actual=branch_log_scores(parents,elbos,jump_bias=bias)
    for i in range(len(parents)):
        z=elbos[i*2+1]-elbos[i*2]+bias
        assert actual[2*i] == pytest.approx(parents[i]-np.logaddexp(0,z))
        assert actual[2*i+1]==pytest.approx(parents[i]-np.logaddexp(0,-z))


def test_extreme_elbo_odds_are_numerically_stable():
    scores=branch_log_scores([0.],[-1.e10,1.e10],jump_bias=0)
    assert np.isfinite(scores).all()
    assert scores[1] > scores[0]
    weights=normalized_beam_weights(scores)
    assert sum(weights)==pytest.approx(1)
    assert weights[1]==pytest.approx(1)


def test_neural_vbs_invalid_score_shapes_refused():
    with pytest.raises(ValueError):
        branch_log_scores([0.,1.],[1.,2.])
    with pytest.raises(ValueError):
        diverse_beam_indices([1.,2.,3.],beam_size=2)
    with pytest.raises(ValueError):
        diverse_beam_indices([1.,2.,3.,4.],beam_size=1)
    with pytest.raises(ValueError):
        normalized_beam_weights([float("inf")])
