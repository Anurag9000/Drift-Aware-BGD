"""Definition-first continual-learning, prediction, detection, and calibration metrics."""
from __future__ import annotations
import math
from typing import Iterable
import torch


def prequential_metrics(probs: torch.Tensor, labels: torch.Tensor) -> dict:
    if probs.ndim != 2 or labels.ndim != 1 or len(probs) != len(labels):
        raise ValueError("Predictive probabilities and labels must align")
    true_p = probs.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-12)
    pred = probs.argmax(dim=1)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=probs.size(1)).to(probs)
    return {"nll": float((-true_p.log()).mean().item()),
            "accuracy": float((pred == labels).float().mean().item()),
            "brier": float((probs-one_hot).square().sum(dim=1).mean().item()),
            "count": len(labels)}


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor,
                               bins: int = 15) -> float:
    if bins < 2:
        raise ValueError("At least two calibration bins required")
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    ece = torch.zeros((), device=probs.device)
    for k in range(bins):
        low, high = k / bins, (k + 1) / bins
        mask = (conf >= low) & ((conf < high) if k < bins-1 else (conf <= high))
        if mask.any():
            ece += mask.float().mean() * (conf[mask].mean()-correct[mask].mean()).abs()
    return float(ece.item())


def evaluate_retention(rows: list[dict], hold_reference_steps: list[int],
                       num_domains: int) -> dict:
    """Evaluate Eq.20 (peak-minus-final) and reference-to-final forgetting.

    rows: sorted snapshots, each containing step (number of completed updates)
    and accuracy vector indexed by hidden evaluator domain.
    """
    if not rows:
        return {"status": "no_evaluation"}
    final = rows[-1]["accuracies"]
    out = []
    for j in range(num_domains):
        ref_step = hold_reference_steps[j]
        if ref_step is None:
            out.append({"domain": j, "status": "not_seen"})
            continue
        ref = next((row for row in rows if row["step"] == ref_step), None)
        if ref is None:
            out.append({"domain": j, "status": "reference_missing"})
            continue
        ref_acc = ref["accuracies"][j]
        future = [row for row in rows if row["step"] >= ref_step]
        worst = min(row["accuracies"][j] for row in future)
        # Proposal Eq. (20): maximum *post-acquisition* accuracy, not
        # acquisition-reference accuracy, less the final domain accuracy.
        peak = max(row["accuracies"][j] for row in future)
        end = final[j]
        duration = future[-1]["step"] - ref_step
        area = 0.0
        for a, b in zip(future, future[1:]):
            area += (b["step"]-a["step"]) * (
                a["accuracies"][j]+b["accuracies"][j]) / 2
        out.append({"domain": j, "status": "ok", "reference_accuracy": ref_acc,
                    "reference_step": ref_step, "final_accuracy": end,
                    "final_forgetting": max(0.0, peak-end),
                    "peak_accuracy": peak,
                    "reference_to_final_forgetting": max(0.0, ref_acc-end),
                    "max_forgetting": max(0.0, ref_acc-worst),
                    "backward_transfer": end-ref_acc,
                    "retention_auc": area/duration if duration else ref_acc})
    acquired = [x for x in out if x["status"] == "ok"]
    last_acquired = max(acquired, key=lambda x: x["reference_step"]) if acquired else None
    historical = ([x for x in acquired if x["domain"] != last_acquired["domain"]]
                  if acquired else [])
    seen_indices = [x["domain"] for x in acquired]
    unseen_indices = [x["domain"] for x in out if x["status"] == "not_seen"]
    def avg(field: str):
        return sum(x[field] for x in historical)/len(historical) if historical else None
    seen_accuracy = (sum(final[j] for j in seen_indices)/len(seen_indices)
                     if seen_indices else None)
    return {"status": "ok", "per_domain": out,
            "acquired_domains": seen_indices,
            "unseen_domains": unseen_indices,
            "historical_domain_ids": [x["domain"] for x in historical],
            "latest_acquired_domain": last_acquired["domain"] if last_acquired else None,
            "mean_final_forgetting": avg("final_forgetting"),
            "final_forgetting_definition": "eq20_peak_after_acquisition_minus_final",
            "mean_reference_to_final_forgetting": avg("reference_to_final_forgetting"),
            "mean_max_forgetting": avg("max_forgetting"),
            "mean_bwt": avg("backward_transfer"),
            "mean_retention_auc": avg("retention_auc"),
            "final_mean_accuracy": seen_accuracy,
            "final_mean_accuracy_seen": seen_accuracy,
            "final_mean_accuracy_all_domains": sum(final)/len(final)}


def detection_metrics(alarm_steps: list[int], transitions: list[dict],
                      total_steps: int, tolerance: int = 100) -> dict:
    """One-to-one causal detection matching, with disjoint event windows.

    A late alarm may not be retroactively assigned to an earlier shift once
    a newer shift has begun. Windows extend through a finite tolerance but
    stop immediately before the following transition's onset.
    """
    if total_steps < 1 or tolerance < 0:
        raise ValueError("total_steps positive and tolerance nonnegative required")
    if any(not isinstance(t, int) or not 1 <= t <= total_steps
           for t in alarm_steps):
        raise ValueError("Alarm timestamps outside observed stream")
    if len(set(alarm_steps)) != len(alarm_steps):
        raise ValueError("Duplicate alarm timestamps are invalid")
    events = sorted(transitions, key=lambda e: (int(e["start"]), int(e["index"])))
    if any(not 0 <= int(e["start"]) <= total_steps or
           not 0 <= int(e["end"]) <= total_steps for e in events):
        raise ValueError("Shift annotation falls outside observed stream")
    unmatched = set(alarm_steps)
    matched = []
    for event_index, event in enumerate(events):
        begin, end = int(event["start"]), int(event["end"])
        # Event 'start' is a zero-based STREAM POSITION. Logged alarm 'step'
        # counts completed observations starting at one. The first shifted
        # observation therefore has timestamp start+1 (delay zero).
        onset_step = begin + 1
        first_eligible = onset_step
        last_eligible = min(total_steps, max(onset_step+tolerance, end+tolerance))
        if event_index+1 < len(events):
            next_onset_step = int(events[event_index+1]["start"]) + 1
            last_eligible = min(last_eligible, next_onset_step-1)
        candidates = sorted(t for t in unmatched
                            if first_eligible <= t <= last_eligible)
        if candidates:
            t = candidates[0]
            unmatched.remove(t)
            matched.append({"transition": event["index"],
                            "alarm_step": t, "delay": t-onset_step})
        else:
            matched.append({"transition": event["index"],
                            "alarm_step": None, "delay": None})
    tp = len(alarm_steps)-len(unmatched)
    fp = len(unmatched)
    recall = tp/len(events) if events else None
    precision = tp/len(alarm_steps) if alarm_steps else (1.0 if not events else 0.0)
    f1 = (2*precision*recall/(precision+recall) if recall is not None
          and precision+recall else 0.0 if recall is not None else None)
    delays = [e["delay"] for e in matched if e["delay"] is not None]
    return {"transition_count": len(events), "alarm_count": len(alarm_steps),
            "matched": tp, "false_alarms": fp, "recall": recall,
            "precision": precision, "f1": f1,
            "false_alarms_per_1000_batches": 1000*fp/total_steps,
            "mean_detection_delay": sum(delays)/len(delays) if delays else None,
            "matches": matched}


def adaptation_delay_metrics(rows: list[dict], transitions: list[dict],
                             targets: dict[int, float] | None,
                             *, tolerance: float = 0.02,
                             consecutive: int = 2) -> dict:
    """Event-censored adaptation toward a separately fixed reference target.

    Transition start is a zero-based position; evaluations are one-based
    completed-update steps. No next-event observations certify previous
    event recovery. Pre-existing target competence is not new adaptation.
    """
    if targets is None:
        return {"status": "unavailable", "reason": "independent_targets_not_supplied"}
    if consecutive < 1 or tolerance < 0:
        raise ValueError("Invalid attainment settings")
    if not rows:
        return {"status": "unavailable", "reason": "missing_evaluations"}
    steps = [int(r["step"]) for r in rows]
    if steps != sorted(set(steps)):
        raise ValueError("Evaluations must have unique increasing steps")
    ordered = sorted(transitions, key=lambda e: (e["start"], e["index"]))
    last_step = steps[-1]
    result = []
    for index,event in enumerate(ordered):
        dest, begin = int(event["to_domain"]), int(event["start"])
        onset_step = begin + 1
        next_begin = (int(ordered[index+1]["start"])
                      if index+1<len(ordered) else last_step)
        window_end = min(last_step, next_begin)
        target = targets.get(dest)
        if target is None:
            result.append({"transition": event["index"], "status": "missing_target",
                           "destination_domain": dest, "source_domain": event["from_domain"]})
            continue
        if (not isinstance(target,(int,float)) or not math.isfinite(target)
                or not 0 <= target <= 1):
            raise ValueError("Reference adaptation target outside [0,1]")
        threshold = max(0.0, target-tolerance)
        preceding = [r for r in rows if r["step"] <= begin]
        before_score = preceding[-1]["accuracies"][dest] if preceding else None
        already = before_score is not None and before_score >= threshold
        following = [r for r in rows if onset_step <= r["step"] <= window_end]
        attained = None
        confirmed = None
        if not already:
            for j in range(len(following)-consecutive+1):
                window = following[j:j+consecutive]
                if all(r["accuracies"][dest] >= threshold for r in window):
                    attained = int(window[0]["step"])
                    confirmed = int(window[-1]["step"])
                    break
        if already:
            status = "already_at_target"
        elif not following:
            # No eligible held-out evaluator observation: neither an
            # observed failure nor a scientifically valid right censor.
            status = "not_observed"
        elif attained is not None:
            status = "attained"
        else:
            status = "right_censored"
        last_measured = int(following[-1]["step"]) if following else None
        result.append({
            "transition": event["index"], "status": status,
            "source_domain": event["from_domain"], "destination_domain": dest,
            "onset": onset_step, "window_end": window_end,
            "target_accuracy": target, "tolerance": tolerance,
            "accuracy_before_onset": before_score, "already_at_target": already,
            "attainment_step": attained, "right_censored": status=="right_censored",
            "adaptation_delay": attained-onset_step if attained is not None else None,
            "attainment_confirmed_step": confirmed,
            "confirmation_delay": (confirmed-onset_step if confirmed is not None else None),
            "last_measured_step": last_measured,
            "measured_followup_updates": (
                last_measured-onset_step if last_measured is not None else None),
            "observed_followup_steps": max(0, window_end-onset_step+1),
            "observation_count": len(following),
            "consecutive_evaluations_required": consecutive,
        })
    return {"status": "ok", "events": result,
            "attained_count":sum(r.get("status")=="attained" for r in result),
            "right_censored_count":sum(r.get("status")=="right_censored" for r in result),
            "not_observed_count":sum(r.get("status")=="not_observed" for r in result),
            "already_at_target_count":sum(r.get("status")=="already_at_target" for r in result)}



def recurrence_metrics(rows: list[dict], transitions: list[dict]) -> list[dict]:
    """Measure retention immediately before a return, distinct from subsequent relearning.

    A return window ends at the following transition (not at global training end).
    This prevents later unrelated domains from contaminating recurrence recovery.
    """
    if not rows:
        return []
    ordered = sorted(transitions, key=lambda event: event["start"])
    seen = {ordered[0]["from_domain"]} if ordered else set()
    result = []
    for idx, event in enumerate(ordered):
        dest, start = int(event["to_domain"]), int(event["start"])
        returning = dest in seen
        end = (int(ordered[idx+1]["start"]) if idx+1 < len(ordered)
               else rows[-1]["step"])
        before_rows = [r for r in rows if r["step"] <= start]
        during_rows = [r for r in rows if start < r["step"] <= end]
        before = before_rows[-1]["accuracies"][dest] if before_rows else None
        at_end = during_rows[-1]["accuracies"][dest] if during_rows else None
        peak = max((r["accuracies"][dest] for r in during_rows), default=None)
        result.append({
            "transition": event["index"], "returning_domain": returning,
            "destination": dest, "return_start": start, "window_end": end,
            "accuracy_before_return": before, "accuracy_at_window_end": at_end,
            "peak_accuracy_during_return": peak,
            "change_after_return": (
                at_end-before if before is not None and at_end is not None else None)})
        seen.add(dest)
    return result


def rate_tracking_metrics(prediction_trace: list[dict],
                          environment_trace: list[dict],
                          *, scenario: str) -> dict:
    """Evaluator-only comparison with a known, designed drift-rate proxy.

    This rate is TV over latent source-domain IDs for mixture streams, or
    normalized angular speed for rotation trajectories. It is NOT population
    total variation between observed image distributions, and model volatility
    need not have the same scale as the truth proxy.
    """
    if len(prediction_trace) != len(environment_trace) or not prediction_trace:
        return {"status": "unavailable", "reason": "missing_or_misaligned_trace"}
    if any("true_drift_rate_proxy" not in row for row in environment_trace):
        return {"status": "unavailable", "reason": "true_rate_proxy_not_recorded"}
    rates = [float(row["true_drift_rate_proxy"]) for row in environment_trace]
    predicted = [float(row.get("rate_proxy", 0.0)) for row in prediction_trace]
    if any(not math.isfinite(x) or x < 0 for x in rates):
        return {"status": "unavailable", "reason": "nonfinite_true_rate"}
    if any(not math.isfinite(x) for x in predicted):
        return {"status": "unavailable", "reason": "nonfinite_estimated_rate"}

    def correlation(a: list[float], b: list[float]):
        ma, mb = sum(a)/len(a), sum(b)/len(b)
        va = sum((x-ma)**2 for x in a)
        vb = sum((x-mb)**2 for x in b)
        if va <= 1e-25 or vb <= 1e-25:
            return None
        return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(va*vb)

    def average_tie_ranks(values: list[float]) -> list[float]:
        ordering = sorted(range(len(values)), key=values.__getitem__)
        ranks = [0.0]*len(values)
        lo = 0
        while lo < len(ordering):
            hi = lo+1
            while hi < len(ordering) and values[ordering[hi]]==values[ordering[lo]]:
                hi += 1
            mean_rank = (lo+hi+1)/2
            for j in range(lo,hi):
                ranks[ordering[j]] = mean_rank
            lo = hi
        return ranks

    measure = environment_trace[0].get("truth_measure", "unspecified")
    if any(row.get("truth_measure", "unspecified") != measure
           for row in environment_trace):
        return {"status": "unavailable", "reason": "mixed_rate_measure_types"}
    if max(rates) <= 0:
        return {"status": "stationary", "truth_measure": measure,
                "true_rate_proxy_mean": 0.0, "rate_correlation": None,
                "rate_spearman": None}
    return {"status": "ok", "scenario": scenario, "truth_measure": measure,
            "rate_correlation": correlation(rates,predicted),
            "rate_spearman": correlation(average_tie_ranks(rates),
                                         average_tie_ranks(predicted)),
            "true_rate_proxy_mean": sum(rates)/len(rates),
            "estimated_rate_proxy_mean": sum(predicted)/len(predicted),
            "definition": "Evaluator-only designed drift proxy; not population image TV"}


def gaussian_population_rate_tracking(
    prediction_trace: list[dict], environment_trace: list[dict],
    *, scenario: str,
) -> dict:
    """Evaluate estimated drift vs exact population Gaussian joint (X,Y) TV.

    Unlike latent-source TV, this scales with the actual population shift
    magnitude. Three-plus source mixtures are explicitly unavailable.
    """
    if (len(prediction_trace)!=len(environment_trace) or
            not environment_trace):
        return {"status":"unavailable","reason":"missing_or_misaligned_trace"}
    rows=[]
    for record in environment_trace:
        value=record.get("gaussian_population_joint_tv_rate")
        measure=record.get("gaussian_population_truth_measure")
        if value is None or measure!="population_gaussian_joint_xy_tv_per_batch":
            return {"status":"unavailable",
                    "reason":"population_joint_tv_not_exact_for_this_mixture"}
        rows.append({**record, "true_drift_rate_proxy":value,
                     "truth_measure":measure})
    report=rate_tracking_metrics(prediction_trace,rows,scenario=scenario)
    if report.get("status")=="ok":
        report["definition"]="Exact population Gaussian JOINT (X,Y) total variation per minibatch, not finite-pool or image-marginal TV"
    return report


def stable_false_alarm_rate(alarm_steps: list[int], transitions: list[dict],
                            total_steps: int, *, tolerance: int = 100) -> dict:
    """Exclude transition/detection-grace windows from true-stationarity denominator."""
    excluded = set()
    for event in transitions:
        # Event onset is the NEXT batch after the zero-based start position.
        begin = max(1,int(event["start"])+1)
        # Same window detection_metrics may match an alarm in, so no alarm is
        # both a correct detection and a stationary false alarm.
        end = min(total_steps, max(int(event["end"])+tolerance, begin+tolerance))
        excluded.update(range(begin,end+1))
    stable = total_steps-len(excluded)
    false = sum(int(t not in excluded) for t in alarm_steps)
    return {"stable_steps": stable, "alarms_during_stable_steps": false,
            "stable_false_alarms_per_1000": 1000*false/stable if stable else None}
