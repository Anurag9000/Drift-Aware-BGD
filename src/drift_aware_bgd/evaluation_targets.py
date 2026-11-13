"""Evaluator-only adaptation targets and stable per-run provenance.

Never pass reference-domain targets to task-free model, detector or optimizer.
A different target set changes reported adaptation delays even when the trained
posterior is identical, so targets are pinned in the run artifact identity.
"""
from __future__ import annotations
import hashlib
import json
import math


def canonical_targets(targets: dict[int,float] | None, num_domains: int):
    if targets is None:
        return None, None
    if not isinstance(targets,dict):
        raise ValueError("Adaptation targets must be a domain-to-accuracy mapping")
    canonical={}
    for domain,value in targets.items():
        if isinstance(domain,bool) or not isinstance(domain,int) or not 0<=domain<num_domains:
            raise ValueError("Invalid evaluator target domain")
        if (isinstance(value,bool) or not isinstance(value,(int,float)) or
                not math.isfinite(value) or not 0<=value<=1):
            raise ValueError("Adaptation targets must be finite accuracies in [0,1]")
        canonical[str(domain)] = float(value)
    canonical=dict(sorted(canonical.items(),key=lambda x:int(x[0])))
    encoded=json.dumps(canonical,sort_keys=True,separators=(",",":"),allow_nan=False)
    return canonical,hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_canonical_targets(payload: dict[str,float] | None,
                           num_domains: int) -> dict[int,float] | None:
    if payload is None:
        return None
    if not isinstance(payload,dict):
        raise ValueError("Invalid evaluator-only adaptation reference payload")
    original={}
    for domain,value in payload.items():
        if not isinstance(domain,str) or not domain.isdecimal() or str(int(domain))!=domain:
            raise ValueError("Invalid canonical evaluator domain key")
        original[int(domain)]=value
    values,_=canonical_targets(original,num_domains)
    if values!=payload:
        raise ValueError("Noncanonical adaptation reference payload")
    return {int(k):v for k,v in values.items()}
