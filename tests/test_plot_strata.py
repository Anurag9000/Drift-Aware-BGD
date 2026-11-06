import csv
import json
import pytest

def test_plots_dont_pool_distinct_scenarios(tmp_path):
    pytest.importorskip("matplotlib")
    from drift_aware_bgd.plots import create_plots
    path=tmp_path/"runs.csv"
    rows=[]
    for scenario in ("balanced","recurrence"):
        for method,nll in (("none",2.0),("selective",1.0)):
            rows.append({"method":method,"scenario":scenario,"dataset":"synthetic",
                         "evaluation_split":"test","ramp":"linear",
                         "severity":"strong","batch_size":"8",
                         "mc_samples":"1","prediction_samples":"1",
                         "model_hidden":"200","num_domains":"2",
                         "R":"2","seed":"41","prequential_nll":nll,
                         "final_forgetting":.1,"retention_auc":.5})
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    saved=create_plots(path,tmp_path/"plots")
    assert len(saved)==6  # 2 scenarios * 3 figure types
    registry=json.loads((tmp_path/"plots"/"figure_index.json").read_text())
    assert len({r["design"]["scenario"] for r in registry})==2
    assert all(r["number_of_runs"]==2 for r in registry)
