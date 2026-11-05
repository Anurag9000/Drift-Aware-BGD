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
    """Evaluate reference-to-final forgetting without future-best-score leakage.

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
        end = final[j]
        duration = future[-1]["step"] - ref_step
        area = 0.0
        for a, b in zip(future, future[1:]):
            area += (b["step"]-a["step"]) * (
                a["accuracies"][j]+b["accuracies"][j]) / 2
        out.append({"domain": j, "status": "ok", "reference_accuracy": ref_acc,
                    "reference_step": ref_step, "final_accuracy": end,
                    "final_forgetting": max(0.0, ref_acc-end),
                    "max_forgetting": max(0.0, ref_acc-worst),
                    "backward_transfer": end-ref_acc,
                    "retention_auc": area/duration if duration else ref_acc})
    historical = [x for x in out[:-1] if x["status"] == "ok"]
    def avg(field: str):
        return sum(x[field] for x in historical)/len(historical) if historical else None
    return {"status": "ok", "per_domain": out,
            "mean_final_forgetting": avg("final_forgetting"),
            "mean_max_forgetting": avg("max_forgetting"),
            "mean_bwt": avg("backward_transfer"),
            "mean_retention_auc": avg("retention_auc"),
            "final_mean_accuracy": sum(final)/len(final)}


def detection_metrics(alarm_steps: list[int], transitions: list[dict],
                      total_steps: int, tolerance: int = 100) -> dict:
    """First-alarm matching; no multiple alarms may claim the same event."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    unmatched = set(alarm_steps)
    matched = []
    for event in transitions:
        begin, end = int(event["start"]), int(event["end"])
        candidates = sorted(t for t in unmatched if begin <= t <= max(
            begin+tolerance, end+tolerance))
        if candidates:
            t = candidates[0]
            unmatched.remove(t)
            matched.append({"transition": event["index"],
                            "alarm_step": t, "delay": t-begin})
        else:
            matched.append({"transition": event["index"],
                            "alarm_step": None, "delay": None})
    tp = len(alarm_steps)-len(unmatched)
    fp = len(unmatched)
    recall = tp/len(transitions) if transitions else None
    precision = tp/len(alarm_steps) if alarm_steps else (1.0 if not transitions else 0.0)
    f1 = (2*precision*recall/(precision+recall) if recall is not None
          and precision+recall else 0.0 if recall is not None else None)
    delays = [e["delay"] for e in matched if e["delay"] is not None]
    return {"transition_count": len(transitions), "alarm_count": len(alarm_steps),
            "matched": tp, "false_alarms": fp, "recall": recall,
            "precision": precision, "f1": f1,
            "false_alarms_per_1000_batches": 1000*fp/total_steps,
            "mean_detection_delay": sum(delays)/len(delays) if delays else None,
            "matches": matched}
