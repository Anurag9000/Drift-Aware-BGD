from drift_aware_bgd.analysis import rate_interactions

def test_paired_rate_interaction_is_difference_in_differences():
    rows=[]
    for seed in (1,2,3):
        for R in (0,200):
            for method in ("none","selective"):
                baseline=2.0 if R==0 else 3.0
                gain=0.0 if R==0 else (-0.5)
                value=baseline+(gain if method=="selective" else 0)
                rows.append({"severity":"strong","R":str(R),"seed":str(seed),
                             "method":method,"prequential_nll":str(value)})
    effects=rate_interactions(rows,treatment="selective",
                              metric="prequential_nll",bootstrap_samples=300)
    assert len(effects)==1
    assert effects[0]["n_matched_seeds"]==3
    assert effects[0]["mean_interaction"] == -0.5
    assert effects[0]["bootstrap_95_low"] == -0.5
    assert effects[0]["bootstrap_95_high"] == -0.5

def test_incomplete_pair_is_not_imputed():
    rows=[{"severity":"strong","R":"200","seed":"3","method":"selective",
           "prequential_nll":"1"}]
    assert not rate_interactions(rows,bootstrap_samples=100)
