from drift_aware_bgd.analysis import paired_effects
import pytest

def test_different_source_fingerprints_are_never_paired():
    data=[]
    for method,sha in (("none","a"*64),("selective","b"*64)):
        data.append({"method":method,"evaluation_split":"test",
                     "code_fingerprint":sha,"dataset":"permuted",
                     "scenario":"balanced","ramp":"linear","severity":"strong",
                     "batch_size":"128","total_steps":"20000",
                     "mc_samples":"10","prediction_samples":"10",
                     "model_hidden":"200","num_domains":"5","R":"200",
                     "seed":"42","prequential_nll":"1.0"})
    assert paired_effects(data,bootstrap_samples=100)==[]

def test_different_exposure_budgets_are_not_paired():
    data=[]
    for method,steps in (("none","10000"),("selective","20000")):
        data.append({"method":method,"evaluation_split":"test",
                     "code_fingerprint":"a"*64,"dataset":"permuted",
                     "scenario":"balanced","ramp":"linear","severity":"strong",
                     "batch_size":"128","total_steps":steps,
                     "mc_samples":"10","prediction_samples":"10",
                     "model_hidden":"200","num_domains":"5","R":"200",
                     "seed":"42","prequential_nll":"1.0"})
    assert paired_effects(data,bootstrap_samples=100)==[]
