"""Stagewise diagnostics use saved evidence, never training callbacks."""
import json
from dataclasses import replace

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import stagewise_diagnostics as diag


def _fake_completed(tmp_path, monkeypatch, *, mode="none", alarms=0, q=.0):
    root=tmp_path/"completed"
    root.mkdir()
    base=RunConfig()
    stream=replace(base.stream,scenario="stationary_noise",
        stationary_noise_std=.1,num_domains=2,total_steps=4,
        transition_steps=0,batch_size=4)
    cfg=replace(base,stream=stream,diffusion=replace(base.diffusion,mode=mode))
    (root/"manifest.json").write_text(json.dumps({"config":cfg.as_dict(),
         "evaluation_split":"validation"}))
    (root/"summary.json").write_text(json.dumps({
        "detection":{"false_alarms_per_1000_batches":250 if alarms else 0},
        "retention":{"final_mean_accuracy_seen":.6,
                     "mean_final_forgetting":.2},
        "final_mean_ece":.12,"final_mean_brier":.4,
        "posterior":{"std_min":.02,"std_max":.08,
                     "cumulative_diffusion":q*4*10},
        "parameters":10,
        "wall_seconds":1.0,"training_forwards":4,
        "prediction_forwards":4,"peak_cuda_allocated_bytes":None,
    }))
    def save(path,rows):
        path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    save(root/"prequential.jsonl",[
        {"step":i,"batch_size":4,"prequential_nll":1.+i/10,
         "prequential_accuracy":.5,"alarm":i<=alarms,
         "added_variance_mean":q,"applied_volatility":.5,
         "cap_fraction":0.}
        for i in range(1,5)])
    save(root/"environment_truth.jsonl",[
        {"step":i,"truth_measure":"latent_source_id_total_variation_per_batch",
         "true_drift_rate_proxy":0.,"phase":"hold"}
        for i in range(1,5)])
    save(root/"evaluations.jsonl",[{"step":0},{"step":4}])
    monkeypatch.setattr(diag,"validate_run",lambda _:{"valid":True})
    return root


def test_invalid_scientific_evidence_blocks_all_other_analysis(monkeypatch,tmp_path):
    monkeypatch.setattr(diag,"validate_run",lambda _:{
        "valid":False,"problems":["Incomplete trace"]})
    result=diag.diagnose_run(tmp_path/"not_a_run")
    assert not result["artifact_valid"]
    assert not result["ready_for_scientific_aggregation"]
    assert result["flags"][0]["category"]=="artifact_invalid"


def test_stationary_noise_false_alarms_are_labeled_warning(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch,alarms=1)
    report=diag.diagnose_run(root)
    assert report["artifact_valid"]
    assert report["ready_for_scientific_aggregation"]
    assert any(f["category"]=="stationary_false_alarms" for f in report["flags"])
    assert [s["name"] for s in report["stages"]]==list(diag.STAGES)


def test_diffusion_none_nonzero_variance_is_an_integrity_error(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch,q=.003)
    report=diag.diagnose_run(root)
    assert not report["ready_for_scientific_aggregation"]
    assert any(f["category"]=="unauthorized_diffusion" for f in report["flags"])


def test_acceptance_targets_flag_without_implicit_method_selection(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch)
    report=diag.diagnose_run(root,targets={"min_final_seen_accuracy":.75})
    assert report["artifact_valid"]
    assert not report["all_predeclared_targets_met"]
    assert any(f["category"]=="acceptance_threshold_unmet" for f in report["flags"])
    assert report["ready_for_scientific_aggregation"]


def test_reject_undeclared_or_invalid_acceptance_rules():
    with pytest.raises(ValueError):
        diag._targets({"unknown_metric":10})
    with pytest.raises(ValueError):
        diag._targets({"min_final_seen_accuracy":2.})
    with pytest.raises(ValueError):
        diag._targets({"max_prequential_nll":float("nan")})



def test_rate_ranking_and_negative_lag_report_research_warnings(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch)
    path=root/"summary.json"
    summary=json.loads(path.read_text())
    summary["latent_rate_diagnostics"]={
        "status":"ok","average_precision":.3,
        "positive_truth_fraction":.5,
        "random_ranking_ap_baseline":.5,
        "positive_only_correlation":-.1,
        "truth_measure":"latent_source_id_total_variation_per_batch",
        "highest_exploratory_correlation_lag":-2,
    }
    summary["gaussian_population_rate_diagnostics"]={
        "status":"not_applicable","reason":"non_gaussian_data"}
    path.write_text(json.dumps(summary))
    report=diag.diagnose_run(
        root,targets={"min_latent_rate_ap":.6})
    assert report["artifact_valid"]
    assert report["ready_for_scientific_aggregation"]
    rate=next(stage for stage in report["stages"]
              if stage["name"]=="rate_tracking")
    assert rate["status"]=="passed"
    assert rate["latent_rate_average_precision"]==.3
    assert rate["exploratory_peak_signed_lag"]==-2
    assert not report["all_predeclared_targets_met"]
    kinds={f["category"] for f in report["flags"]}
    assert "rate_ranking_not_above_prevalence" in kinds
    assert "rate_signal_leads_truth" in kinds
    assert "acceptance_threshold_unmet" in kinds


def test_stationary_rate_undefined_not_misreported_as_detector_failure(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch)
    summary_path=root/"summary.json"
    summary=json.loads(summary_path.read_text())
    summary["latent_rate_diagnostics"]={
        "status":"stationary","positive_truth_fraction":0.,
        "average_precision":None,"random_ranking_ap_baseline":None,
        "highest_exploratory_correlation_lag":None,
        "truth_measure":"latent_source_id_total_variation_per_batch"}
    summary_path.write_text(json.dumps(summary))
    report=diag.diagnose_run(root)
    stage=next(s for s in report["stages"] if s["name"]=="rate_tracking")
    assert stage["status"]=="passed"
    assert stage["latent_rate_average_precision"] is None
    assert not any(f["category"]=="rate_ranking_not_above_prevalence"
                   for f in report["flags"])


def test_population_rate_ap_target_requires_actual_population_truth(tmp_path,monkeypatch):
    root=_fake_completed(tmp_path,monkeypatch)
    report=diag.diagnose_run(root,targets={"min_population_rate_ap":.7})
    assert report["artifact_valid"]
    compare=next(x for x in report["acceptance_comparisons"]
                 if x["metric"]=="min_population_rate_ap")
    assert not compare["passed"]
    assert compare["reason"]=="metric unavailable"
    assert report["ready_for_scientific_aggregation"]


def test_invalid_rate_acceptance_threshold_fails_closed():
    with pytest.raises(ValueError,match="Out-of-range"):
        diag._targets({"min_latent_rate_ap":1.1})
