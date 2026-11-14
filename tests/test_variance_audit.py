"""Independent Q accounting must reproduce optimizer-internal variance totals."""
import pytest

from drift_aware_bgd.variance_audit import variance_accounting


def _rows(q=(.001,.002,.0),v=(.2,.8,.0)):
    traces=[{"step":i,"added_variance_mean":x,
             "applied_volatility":vol,"cap_fraction":0.}
            for i,(x,vol) in enumerate(zip(q,v),start=1)]
    environment=[
        {"step":1,"true_drift_rate_proxy":0.,"phase":"hold",
         "truth_measure":"latent_source_id_total_variation_per_batch"},
        {"step":2,"true_drift_rate_proxy":.7,"phase":"transition",
         "truth_measure":"latent_source_id_total_variation_per_batch"},
        {"step":3,"true_drift_rate_proxy":0.,"phase":"hold",
         "truth_measure":"latent_source_id_total_variation_per_batch"},
    ]
    return traces,environment


def test_recorded_cumulative_q_matches_mean_per_parameter():
    trace,truth=_rows()
    result=variance_accounting(
        trace,truth,parameters=100,
        optimizer_cumulative_q=.3,mode="proposal_selective")
    assert result["cumulative_accounting_passed"]
    assert result["cumulative_injected_q_per_parameter"]==pytest.approx(.003)
    assert result["cumulative_injected_q_all_parameters"]==pytest.approx(.3)
    assert result["phase_q"]["hold"]["batches"]==2
    assert result["phase_q"]["transition"]["batches"]==1
    assert result["mean_injected_q_per_batch"]==pytest.approx(.001)
    assert result["positive_injection_batch_fraction"]==pytest.approx(2/3)


def test_accounting_discrepancy_detects_corrupted_cumulative_counter():
    trace,truth=_rows()
    result=variance_accounting(
        trace,truth,parameters=100,
        optimizer_cumulative_q=.5,mode="proposal_global")
    assert not result["cumulative_accounting_passed"]
    assert result["relative_accounting_discrepancy"]>0


def test_baseline_never_adds_process_variance():
    trace,truth=_rows(q=(0.,0.,0.))
    passed=variance_accounting(trace,truth,parameters=100,
        optimizer_cumulative_q=0.,mode="none")
    assert passed["cumulative_accounting_passed"]
    trace,truth=_rows()
    with pytest.raises(ValueError,match="No-diffusion"):
        variance_accounting(trace,truth,parameters=100,
                            optimizer_cumulative_q=.3,mode="none")


def test_missing_nonfinite_and_out_of_order_traces_fail_closed():
    trace,truth=_rows()
    trace[1]["step"]=999
    with pytest.raises(ValueError,match="Noncausal"):
        variance_accounting(trace,truth,parameters=100,
                            optimizer_cumulative_q=.3,mode="proposal_selective")
    trace,truth=_rows()
    trace[0]["added_variance_mean"]=float("nan")
    with pytest.raises(ValueError,match="nonfinite"):
        variance_accounting(trace,truth,parameters=100,
                            optimizer_cumulative_q=.3,mode="proposal_selective")
    trace,truth=_rows()
    truth[0]["true_drift_rate_proxy"]=-.1
    with pytest.raises(ValueError,match="cannot be negative"):
        variance_accounting(trace,truth,parameters=100,
                            optimizer_cumulative_q=.3,mode="proposal_selective")


def test_tiny_injected_q_must_not_pass_using_nominal_relative_tolerance_as_absolute():
    trace,truth=_rows(q=(1e-11,1e-11,1e-11))
    expected=100*3e-11
    valid=variance_accounting(trace,truth,parameters=100,
        optimizer_cumulative_q=expected,mode="proposal_selective")
    assert valid["cumulative_accounting_passed"]
    bad=variance_accounting(trace,truth,parameters=100,
        optimizer_cumulative_q=expected*1.5,mode="proposal_selective")
    assert not bad["cumulative_accounting_passed"]
    assert bad["relative_accounting_discrepancy"]==pytest.approx(1/3)
