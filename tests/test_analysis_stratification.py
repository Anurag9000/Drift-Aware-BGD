from drift_aware_bgd.analysis import paired_effects, rate_interactions, pareto_front

def make_rows():
    rows=[]
    for scenario in ("balanced","recurrence"):
        for batch in ("16","128"):
            for R in ("0","200"):
                for seed in (1,2):
                    for method in ("none","selective"):
                        val=2.0
                        if R=="200" and method=="selective":
                            val=1.5
                        rows.append({"evaluation_split":"test","dataset":"permuted",
                                     "scenario":scenario,"ramp":"linear",
                                     "severity":"strong","batch_size":batch,
                                     "mc_samples":"10","prediction_samples":"10",
                                     "model_hidden":"200","num_domains":"5",
                                     "R":R,"seed":str(seed),"method":method,
                                     "prequential_nll":str(val),
                                     "final_forgetting":str(val/10),
                                     "retention_auc":str(1-val/10)})
    return rows

def test_pairing_preserves_scenario_and_batch_sizes():
    effects=paired_effects(make_rows(),bootstrap_samples=100)
    assert len(effects)==8   # 2 scenarios * 2 batch sizes * 2 rates
    assert all(x["n_pairs"]==2 for x in effects)
    assert set(x["scenario"] for x in effects)=={"balanced","recurrence"}
    assert set(x["batch_size"] for x in effects)=={"16","128"}

def test_rate_interactions_cannot_mix_scenarios_or_mc_budgets():
    effects=rate_interactions(make_rows(),bootstrap_samples=100)
    assert len(effects)==4
    assert all(x["mean_interaction"] == -0.5 for x in effects)

def test_pareto_front_has_separate_protocols():
    result=pareto_front(make_rows())
    # At R=0 both tied methods remain Pareto-optimal (8 entries);
    # at R=200 only selective survives in each of the 4 strata.
    assert len(result)==12
    assert all(x["method"]=="selective" if x["R"]=="200"
               else x["method"] in ("none","selective") for x in result)

def test_duplicate_condition_fails_loudly():
    rows=make_rows()
    rows.append(dict(rows[0]))
    from pytest import raises
    with raises(ValueError,match="Duplicate"):
        paired_effects(rows,bootstrap_samples=100)
