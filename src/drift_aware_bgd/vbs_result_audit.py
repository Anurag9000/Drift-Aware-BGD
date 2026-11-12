"""Independent final-state consistency checks for experimental neural VBS.

These checks compare independently recorded artifacts. They do not replace
re-evaluation on the actual dataset or imply original-paper reproduction.
"""
from __future__ import annotations

import math


def _finite_number(x) -> bool:
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _same(x, y, *, rtol=1e-9, atol=1e-10) -> bool:
    return _finite_number(x) and _finite_number(y) and math.isclose(x, y, rel_tol=rtol, abs_tol=atol)


def audit_final_vbs_artifacts(summary: dict, rows: list[dict], checkpoint: dict,
                              cfg, manifest: dict) -> list[str]:
    """Compare summary, final trace, checkpoint beam, and evaluation budget.

    Full dataset replay is still required to independently verify the reported
    predictive accuracies/NLL values themselves; this catches mismatches and
    impossible record shapes without loading MNIST or any private labels.
    """
    problems = []
    steps = cfg.stream.total_steps
    if len(rows) != steps or not rows:
        return ["VBS final audit requires all ordered prequential steps"]
    tail = rows[-1]
    state = checkpoint.get("neural_vbs")
    if not isinstance(state, dict):
        return ["VBS final audit checkpoint has no posterior beam"]
    members = state.get("hypotheses")
    if not isinstance(members, list) or not 1 <= len(members) <= cfg.vbs.beam_size:
        return ["VBS final checkpoint has invalid beam cardinality"]
    n = len(members)
    if (summary.get("num_hypotheses") != n or tail.get("beam_size") != n or
            state.get("steps") != steps or
            checkpoint.get("stream", {}).get("cursor") != steps):
        problems.append("VBS final beam/cursor count differs between summary, trace and checkpoint")
    saved_scores = []
    saved_paths = []
    for member in members:
        if not isinstance(member, dict):
            problems.append("VBS final checkpoint contains malformed hypothesis")
            return problems
        score = member.get("log_score")
        decisions = member.get("decisions")
        if not _finite_number(score) or not isinstance(decisions, (list, tuple)):
            problems.append("VBS final checkpoint contains invalid evidence/history")
            return problems
        if (len(decisions) != min(steps, cfg.vbs.decision_history_limit) or
                any(type(x) is not int or x not in (0, 1) for x in decisions)):
            problems.append("VBS final checkpoint decision history is malformed")
            return problems
        saved_scores.append(score)
        saved_paths.append(list(decisions))
    if (not isinstance(tail.get("beam_log_scores"), list) or
            len(tail["beam_log_scores"]) != n or
            any(not _same(a, b) for a, b in zip(tail["beam_log_scores"], saved_scores)) or
            tail.get("beam_last_jump") != [x[-1] for x in saved_paths] or
            tail.get("top_decisions") != saved_paths[0]):
        problems.append("VBS final saved posterior beam differs from final learner trace")
    center = max(saved_scores)
    w = [math.exp(x-center) for x in saved_scores]
    denom = sum(w)
    change_prob = sum(v for v, path in zip(w, saved_paths) if path[-1] == 1)/denom
    if not _same(tail.get("change_probability"), change_prob):
        problems.append("VBS final checkpoint beam change probability mismatch")
    nlls = [r.get("prequential_nll") for r in rows]
    if not all(_finite_number(x) and x >= 0 for x in nlls):
        problems.append("VBS recorded nonfinite/negative prequential losses")
    elif not _same(summary.get("mean_prequential_nll"), sum(nlls)/steps):
        problems.append("VBS summary mean prequential NLL disagrees with trace")
    if summary.get("known_task_oracle") is not False:
        problems.append("VBS summary cannot claim a hidden-task oracle")
    if (manifest.get("eval_split") not in ("validation", "test") or
            checkpoint.get("eval_split") != manifest.get("eval_split")):
        problems.append("VBS evaluation split differs between manifest and checkpoint")
    heldout = summary.get("heldout")
    if not isinstance(heldout, list) or len(heldout) != cfg.stream.num_domains:
        problems.append("VBS heldout domain count is invalid")
        return problems
    example_counts = []
    for index, record in enumerate(heldout):
        if not isinstance(record, dict) or record.get("domain") != index:
            problems.append("VBS heldout domain identity/order is invalid")
            continue
        acc, nll, examples = (record.get(x) for x in ("accuracy", "nll", "examples"))
        if (not _finite_number(acc) or not 0 <= acc <= 1 or
                not _finite_number(nll) or nll < 0 or
                type(examples) is not int or not 1 <= examples <= cfg.stream.max_eval_examples):
            problems.append(f"VBS heldout domain {index} has invalid metric or example count")
            continue
        example_counts.append(examples)
    if len(example_counts) == cfg.stream.num_domains:
        if len(set(example_counts)) != 1:
            problems.append("VBS heldout domain sample counts differ unexpectedly")
        expected_eval_forwards = (sum((n+127)//128 for n in example_counts)
                                  *len(members)*cfg.vbs.predict_mc)
        counters = state.get("compute", {})
        if (summary.get("evaluation_forwards") != expected_eval_forwards or
                counters.get("evaluation_forwards") != expected_eval_forwards):
            problems.append("VBS heldout evaluation MC-forward count cannot produce reported domain metrics")
    return problems



def compare_replayed_heldout_metrics(saved: list[dict], replayed: list[dict]) -> list[str]:
    """Reject even plausible but unreproducible recorded predictive metrics."""
    if not isinstance(saved, list) or not isinstance(replayed, list) or len(saved) != len(replayed):
        return ["VBS heldout replay domain count mismatch"]
    problems = []
    for index, (original, rerun) in enumerate(zip(saved, replayed)):
        if not isinstance(original, dict) or not isinstance(rerun, dict):
            problems.append(f"VBS heldout replay malformed domain {index}")
            continue
        if original.get("domain") != rerun.get("domain") or original.get("examples") != rerun.get("examples"):
            problems.append(f"VBS heldout replay sample/domain identity mismatch at {index}")
        if not _same(original.get("accuracy"), rerun.get("accuracy"), rtol=0, atol=1e-12):
            problems.append(f"VBS heldout replay accuracy mismatch at {index}")
        if not _same(original.get("nll"), rerun.get("nll"), rtol=2e-6, atol=1e-7):
            problems.append(f"VBS heldout replay negative-log-likelihood mismatch at {index}")
    return problems
