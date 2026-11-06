from drift_aware_bgd.analysis import paired_effects
import pytest

def test_source_seed_disagreement_is_not_misreported_as_a_pair():
    base={"method":"none","severity":"strong","R":"200","seed":"42",
          "scenario":"balanced","dataset":"permuted",
          "prequential_nll":"2.0","training_seed":"42",
          "transformation_seed":"121"}
    altered=dict(base,method="selective",prequential_nll="1.0",
                 transformation_seed="999")
    with pytest.raises(ValueError,match="source stream seeds"):
        paired_effects([base,altered],bootstrap_samples=100)
