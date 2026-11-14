"""Research conclusions never drop incomplete, mispaired or inconsistent events."""
import csv
import json
import pytest

from drift_aware_bgd.adaptation_event_analysis import analyze_adaptation_events


FIELDS=("job_id","method","seed","R","scenario","severity","dataset",
        "evaluation_split","comparison_protocol_sha256",
        "adaptation_targets_sha256","code_fingerprint",
        "dataset_fingerprint_sha256","event_index","source_domain",
        "destination_domain","status","onset","window_end",
        "confirmation_delay","measured_followup_updates")


def row(method,seed,hash_value="a",status="attained"):
    return {
        "job_id":f"{method}-{seed}","method":method,"seed":str(seed),
        "R":"200","scenario":"balanced","severity":"strong",
        "dataset":"synthetic","evaluation_split":"validation",
        "comparison_protocol_sha256":"b"*64,
        "adaptation_targets_sha256":"c"*64,"code_fingerprint":"d"*64,
        "dataset_fingerprint_sha256":hash_value,
        "event_index":"0","source_domain":"0","destination_domain":"1",
        "onset":"11","window_end":"200","status":status,
        "confirmation_delay":"4" if status=="attained" else "",
        "measured_followup_updates":"10",
    }


def setup(tmp_path,events,bad=None):
    root=tmp_path/"aggregate"
    root.mkdir()
    (root/"audit.json").write_text(json.dumps({
        "invalid_or_incomplete_jobs":bad or []}))
    with (root/"adaptation_events.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(events)
    with (root/"all_validated_runs.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=[
            "job_id","adaptation_status","adaptation_total_event_count"])
        writer.writeheader()
        writer.writerows([
            {"job_id":key,"adaptation_status":"ok",
             "adaptation_total_event_count":sum(e["job_id"]==key for e in events)}
            for key in sorted({e["job_id"] for e in events})])
    return root


def test_matched_seeds_keep_censored_events(tmp_path):
    events=[row("none",41,status="right_censored"),
            row("selective",41),row("none",42),row("selective",42)]
    root=setup(tmp_path,events)
    report=analyze_adaptation_events(
        root/"adaptation_events.csv",output=tmp_path/"survival.json")
    assert report["num_strata"]==1
    g=report["strata"][0]
    assert g["matched_seed_count"]==2
    assert g["methods"]["none"]["censored"]==1
    assert g["methods"]["selective"]["recovered"]==2


def test_missing_seed_rejected(tmp_path):
    root=setup(tmp_path,[row("none",41),row("none",42),row("selective",41)])
    with pytest.raises(ValueError,match="Unmatched"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")


def test_source_content_must_match_within_seed(tmp_path):
    root=setup(tmp_path,[row("none",41,"a"),row("selective",41,"z")])
    with pytest.raises(ValueError,match="Different dataset"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")


def test_event_definitions_must_match(tmp_path):
    events=[row("none",41),row("selective",41)]
    events[1]["onset"]="12"
    root=setup(tmp_path,events)
    with pytest.raises(ValueError,match="Unequal transition"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")


def test_failed_jobs_cannot_be_dropped_silently(tmp_path):
    root=setup(tmp_path,[row("none",41)],bad=["seed 42 missing"])
    with pytest.raises(ValueError,match="Incomplete scientific"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")


def test_no_change_stationary_control_does_not_fabricate_events(tmp_path):
    root=setup(tmp_path,[row("none",41)])
    path=root/"all_validated_runs.csv"
    with path.open("a",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=[
            "job_id","adaptation_status","adaptation_total_event_count"])
        writer.writerow({"job_id":"stationary-none-41","adaptation_status":"ok",
                         "adaptation_total_event_count":"0"})
    report=analyze_adaptation_events(
        root/"adaptation_events.csv",output=tmp_path/"survival.json")
    assert report["num_strata"]==1


def test_missing_destination_reference_target_fails_confirmatory_analysis(tmp_path):
    rows=[row("none",41,status="missing_target"),
          row("selective",41,status="missing_target")]
    root=setup(tmp_path,rows)
    with pytest.raises(ValueError,match="Incomplete independent adaptation targets"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")



def test_truncated_event_rows_cannot_fake_success(tmp_path):
    events=[row("none",41),row("selective",41)]
    root=setup(tmp_path,events)
    csv_path=root/"all_validated_runs.csv"
    validated=list(csv.DictReader(csv_path.open(newline="")))
    validated[0]["adaptation_total_event_count"]="2"
    with csv_path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=validated[0])
        writer.writeheader()
        writer.writerows(validated)
    with pytest.raises(ValueError,match="Missing or unexpected adaptation-event rows"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")


def test_duplicate_run_identity_fails_even_with_matching_event_rows(tmp_path):
    events=[row("none",41),row("selective",41)]
    root=setup(tmp_path,events)
    csv_path=root/"all_validated_runs.csv"
    validated=list(csv.DictReader(csv_path.open(newline="")))
    validated.append(dict(validated[0]))
    with csv_path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=validated[0])
        writer.writeheader()
        writer.writerows(validated)
    with pytest.raises(ValueError,match="Duplicate validated-run"):
        analyze_adaptation_events(root/"adaptation_events.csv",
                                  output=tmp_path/"survival.json")



def test_seed_cluster_bootstrap_uses_complete_paired_transitions(tmp_path):
    events=[]
    for seed in (41,42):
        for method,confirm in (("none",8),("selective",3)):
            first=row(method,seed,status="attained")
            first["confirmation_delay"]=str(confirm)
            second=row(method,seed,status="right_censored")
            second["event_index"]="1"
            second["onset"]="111"
            second["window_end"]="200"
            second["confirmation_delay"]=""
            second["measured_followup_updates"]="10"
            events.extend((first,second))
    root=setup(tmp_path,events)
    report=analyze_adaptation_events(
        root/"adaptation_events.csv",
        output=tmp_path/"clustered.json",
        tau=6,paired_control="none",paired_treatment="selective",
        bootstrap_samples=250,bootstrap_seed=11)
    paired=report["strata"][0]["paired_seed_cluster_contrast"]
    assert paired["matched_seed_count"]==2
    rmst=paired["contrasts"]["restricted_mean_unconfirmed_updates"]
    assert rmst["treatment_minus_control"]<0
    assert rmst["cluster_percentile_95_high"]<0


def test_cluster_bootstrap_needs_explicit_horizon_and_complete_study(tmp_path):
    events=[row("none",41),row("selective",41)]
    root=setup(tmp_path,events)
    with pytest.raises(ValueError,match="prespecified --tau"):
        analyze_adaptation_events(
            root/"adaptation_events.csv",output=tmp_path/"no-tau.json",
            paired_control="none",paired_treatment="selective")
    with pytest.raises(ValueError,match="cannot use --allow-incomplete"):
        analyze_adaptation_events(
            root/"adaptation_events.csv",output=tmp_path/"incomplete.json",
            tau=4,allow_incomplete=True,
            paired_control="none",paired_treatment="selective")
