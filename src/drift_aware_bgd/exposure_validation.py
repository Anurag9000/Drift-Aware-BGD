"""Independent post-run exposure evidence verification.

Checks arithmetic, monotonicity, dataset capacity, source counts and
aggregate summaries without using environment truth during model learning.
No assumption of unique samples inside a minibatch is made.
"""
from __future__ import annotations
from collections import Counter
import math


def expected_training_pool_size(stream_cfg) -> int:
    """Source-independent dataset cardinality from the declared loader contract.

    These are dataset protocol sizes, not values read from the saved run
    summary. Actual byte identity is separately required by the split
    content hashes in validate_run.
    """
    sizes={
        "synthetic":1000,
        "synthetic_rotation":1000,
        "gaussian":stream_cfg.gaussian_train_size,
        "mnist":60000-stream_cfg.validation_size,
        "rotated":60000-stream_cfg.validation_size,
        "permuted":60000-stream_cfg.validation_size,
        "continuous_rotation":60000-stream_cfg.validation_size,
        "cifar10":50000-stream_cfg.validation_size,
    }
    try:
        count=sizes[stream_cfg.name]
    except KeyError as exc:
        raise ValueError("Unknown dataset training-pool cardinality protocol") from exc
    if isinstance(count,bool) or not isinstance(count,int) or count<1:
        raise ValueError("Invalid configured training-pool cardinality")
    return count


def audit_exposure_trace(
    rows: list[dict], summary: dict, *,
    batch_size: int, dataset_size: int, num_domains: int,
) -> dict:
    """Return a fail-closed diagnostic without changing the stored trace."""
    issues=[]
    if (not rows or isinstance(batch_size,bool) or not isinstance(batch_size,int)
            or batch_size<1 or isinstance(dataset_size,bool)
            or not isinstance(dataset_size,int) or dataset_size<1
            or isinstance(num_domains,bool) or not isinstance(num_domains,int)
            or num_domains<2):
        raise ValueError("Invalid source-exposure protocol")
    def integer(value,name,step,minimum=0):
        if isinstance(value,bool) or not isinstance(value,int) or value<minimum:
            issues.append(f"Step {step}: invalid {name}")
            return 0
        return value
    seen_base=0
    seen_pair=0
    per_domain=Counter()
    for i,row in enumerate(rows,start=1):
        if row.get("step")!=i:
            issues.append(f"Environment step {i} is noncontiguous")
        n=integer(row.get("cumulative_draws"),"cumulative_draws",i)
        if n!=i*batch_size:
            issues.append(f"Step {i}: inconsistent cumulative source draws")
        new_base=integer(row.get("new_unique_base_examples"),
                         "new_unique_base_examples",i)
        rep_base=integer(row.get("repeated_base_example_draws"),
                         "repeated_base_example_draws",i)
        new_pair=integer(row.get("new_unique_domain_example_pairs"),
                         "new_unique_domain_example_pairs",i)
        rep_pair=integer(row.get("repeated_domain_example_draws"),
                         "repeated_domain_example_draws",i)
        if (new_base+rep_base!=batch_size or
                new_pair+rep_pair!=batch_size):
            issues.append(f"Step {i}: unique/repeated draws do not partition batch")
        if new_pair<new_base:
            issues.append(f"Step {i}: domain-pair novelty below base-sample novelty")
        seen_base+=new_base
        seen_pair+=new_pair
        if seen_base>dataset_size or seen_pair>(num_domains+1)*dataset_size:
            issues.append(f"Step {i}: unique sample count exceeds population capacity")
        if seen_pair<seen_base:
            issues.append(f"Step {i}: source pair count below base unique count")
        if row.get("cumulative_unique_base_examples")!=seen_base:
            issues.append(f"Step {i}: base uniqueness is nonconservative")
        if row.get("cumulative_unique_domain_example_pairs")!=seen_pair:
            issues.append(f"Step {i}: domain-pair uniqueness is nonconservative")
        counts=row.get("source_domain_counts")
        continuous=integer(row.get("continuous_transform_count"),
                           "continuous_transform_count",i)
        if (not isinstance(counts,list) or len(counts)!=num_domains or
                any(isinstance(x,bool) or not isinstance(x,int) or x<0
                    for x in counts)):
            issues.append(f"Step {i}: invalid per-domain source counts")
        else:
            if sum(counts)+continuous!=batch_size:
                issues.append(f"Step {i}: source-domain draws do not conserve batch")
            for domain,count in enumerate(counts):
                if count:
                    per_domain[domain]+=count
            if continuous:
                per_domain[-1]+=continuous
    if not isinstance(summary,dict):
        issues.append("Missing completed-run exposure summary")
        summary={}
    total=batch_size*len(rows)
    expected={
        "total_draws":total,
        "dataset_pool_size":dataset_size,
        "unique_base_examples":seen_base,
        "repeated_base_example_draws":total-seen_base,
        "unique_domain_example_pairs":seen_pair,
        "repeated_domain_example_draws":total-seen_pair,
    }
    for name,value in expected.items():
        if summary.get(name)!=value:
            issues.append(f"Final exposure summary disagrees with trace: {name}")
    if summary.get("schema")!="drift-bgd-exposure-accounting-v1":
        issues.append("Unknown or absent exposure summary schema")
    for name,observed in (
        ("base_example_reuse_fraction",(total-seen_base)/total),
        ("domain_example_reuse_fraction",(total-seen_pair)/total),
    ):
        value=summary.get(name)
        if (isinstance(value,bool) or not isinstance(value,(float,int)) or
                not math.isfinite(value) or
                not math.isclose(float(value),observed,rel_tol=1e-9,abs_tol=1e-10)):
            issues.append(f"Reuse fraction inconsistent with exposure counts: {name}")
    domain_summary=summary.get("per_domain")
    if not isinstance(domain_summary,dict):
        issues.append("Missing per-domain reuse summaries")
    else:
        observed_domain_keys={str(domain) for domain in per_domain}
        if set(domain_summary)!=observed_domain_keys:
            issues.append("Per-domain exposure summary has missing or extra domain IDs")
        unique_total=0
        repeat_total=0
        for domain,draws in per_domain.items():
            value=domain_summary.get(str(domain),{})
            if not isinstance(value,dict):
                issues.append(f"Missing per-domain exposure summary for {domain}")
                continue
            unique=value.get("unique_examples")
            repeated=value.get("repeated_draws")
            if (isinstance(unique,bool) or not isinstance(unique,int)
                    or unique<0 or unique>min(draws,dataset_size)
                    or isinstance(repeated,bool) or not isinstance(repeated,int)
                    or repeated<0 or repeated!=draws-unique
                    or value.get("draws")!=draws):
                issues.append(f"Inconsistent per-domain sample reuse at source {domain}")
            else:
                unique_total+=unique
                repeat_total+=repeated
        if unique_total!=seen_pair or repeat_total!=total-seen_pair:
            issues.append("Per-domain unique/repeated examples do not sum to global counts")
    return {
        "schema":"drift-bgd-exposure-audit-v1",
        "valid":not issues,
        "problems":issues,
        "steps":len(rows),
        "examples":total,
        "reconstructed_unique_base":seen_base,
        "reconstructed_unique_domain_pairs":seen_pair,
    }
