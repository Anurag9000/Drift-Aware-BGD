"""Independent post-run causal replay of temporal Q-gating interventions."""
from __future__ import annotations

import math

from .config import DiffusionConfig
from .temporal_gate import TemporalVolatilityGate


def audit_temporal_volatility(
    rows:list[dict],cfg:DiffusionConfig,summary:dict,
    *,atol:float=1e-10
)->dict:
    if not rows or not isinstance(summary,dict):
        raise ValueError("Temporal gate audit requires a trace and completed summary")
    if not math.isfinite(atol) or atol<0:
        raise ValueError("Invalid temporal trace tolerance")
    gate=TemporalVolatilityGate(cfg)
    problems=[]
    for index,row in enumerate(rows,start=1):
        if row.get("step")!=index:
            problems.append(f"Temporal gate trace step {index} is out of order")
            continue
        original=row.get("volatility")
        if (isinstance(original,bool) or
                not isinstance(original,(int,float)) or
                not math.isfinite(original) or not 0<=original<=1):
            problems.append(f"Invalid causal volatility in step {index}")
            continue
        filtered=gate.observe(float(original))
        if row.get("temporal_gate_mode")!=cfg.temporal_gate:
            problems.append(f"Temporal mode mismatch at step {index}")
        saved=row.get("temporal_output_volatility")
        if (isinstance(saved,bool) or not isinstance(saved,(int,float))
                or not math.isfinite(saved) or
                not math.isclose(saved,filtered,rel_tol=0,abs_tol=atol)):
            problems.append(f"Temporal gate replay mismatch at step {index}")
        estimated_rate=row.get("rate_proxy")
        if cfg.mode=="rate_selective":
            if (isinstance(estimated_rate,bool) or
                    not isinstance(estimated_rate,(int,float)) or
                    not math.isfinite(estimated_rate)):
                problems.append(f"Invalid causal rate proxy at step {index}")
                continue
            applied=min(1.,float(original)*(
                1.+cfg.rate_gain*float(estimated_rate)))
        else:
            applied=filtered
        observed=row.get("applied_volatility")
        if (isinstance(observed,bool) or not isinstance(observed,(int,float))
                or not math.isfinite(observed) or
                not math.isclose(float(observed),applied,
                                 rel_tol=0,abs_tol=atol)):
            problems.append(f"Applied process-Q signal mismatch at step {index}")
    if summary.get("temporal_gate_state")!=gate.state_dict():
        problems.append("Temporal-gate checkpoint summary disagrees with replay")
    return {
        "schema":"drift-bgd-temporal-q-replay-v1",
        "valid":not problems,
        "problems":problems,
        "steps":len(rows),
        "mode":cfg.temporal_gate,
        "final_state":gate.state_dict(),
        "uses_environment_truth":False,
    }
