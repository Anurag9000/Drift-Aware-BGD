"""Exact evaluator-only source/base sample exposure and reuse accounting.

No domain or dataset-index information is passed to the learner. Indices
are read only from StreamEnvelope.truth *after* the model's online update
to support independent exposure analyses and resumable scientific runs.
"""
from __future__ import annotations

from collections import Counter

import torch


class ExposureCounter:
    def __init__(self, *, dataset_size: int, num_domains: int):
        if (isinstance(dataset_size,bool) or not isinstance(dataset_size,int) or
                dataset_size<1 or isinstance(num_domains,bool) or
                not isinstance(num_domains,int) or num_domains<2):
            raise ValueError("Invalid exposure-counter dataset/domain dimensions")
        self.dataset_size=dataset_size
        self.num_domains=num_domains
        self.total_draws=0
        self.seen_base: set[int]=set()
        self.seen_source: set[tuple[int,int]]=set()
        self.domain_draws: Counter[int]=Counter()

    def observe(self, domains: torch.Tensor,
                source_indices: torch.Tensor) -> dict:
        """Advance the evaluator counter exactly one committed learner batch.

        Domain -1 represents a continuously interpolated transform. The
        same original sample at different angles counts as ONE unique
        base example but is grouped under the continuous-transform source.
        """
        if (domains.ndim!=1 or source_indices.ndim!=1 or
                len(domains)!=len(source_indices) or len(domains)<1 or
                domains.dtype!=torch.long or source_indices.dtype!=torch.long):
            raise ValueError("Invalid source/index evaluator arrays")
        dvalues=domains.detach().cpu().tolist()
        ivalues=source_indices.detach().cpu().tolist()
        if any(not -1<=domain<self.num_domains or
               not 0<=index<self.dataset_size
               for domain,index in zip(dvalues,ivalues)):
            raise ValueError("Invalid source domain or original sample index")
        # All input values are validated first. Update the running sets
        # IN PLACE: copying a 300K-example set on each online minibatch
        # would otherwise introduce quadratic time/memory overhead.
        new_base,new_source=0,0
        per_domain=Counter()
        for domain,index in zip(dvalues,ivalues):
            if index not in self.seen_base:
                self.seen_base.add(index)
                new_base+=1
            key=(domain,index)
            if key not in self.seen_source:
                self.seen_source.add(key)
                new_source+=1
            per_domain[domain]+=1
        count=len(ivalues)
        self.total_draws+=count
        self.domain_draws.update(per_domain)
        return {
            "new_unique_base_examples":new_base,
            "repeated_base_example_draws":count-new_base,
            "new_unique_domain_example_pairs":new_source,
            "repeated_domain_example_draws":count-new_source,
            "cumulative_unique_base_examples":len(self.seen_base),
            "cumulative_unique_domain_example_pairs":len(self.seen_source),
            "cumulative_draws":self.total_draws,
        }

    def summary(self) -> dict:
        if self.total_draws!=sum(self.domain_draws.values()):
            raise AssertionError("Evaluator-only source accounting does not conserve draws")
        unique_by_domain=Counter(domain for domain,_ in self.seen_source)
        return {
            "schema":"drift-bgd-exposure-accounting-v1",
            "total_draws":self.total_draws,
            "dataset_pool_size":self.dataset_size,
            "unique_base_examples":len(self.seen_base),
            "repeated_base_example_draws":self.total_draws-len(self.seen_base),
            "unique_domain_example_pairs":len(self.seen_source),
            "repeated_domain_example_draws":self.total_draws-len(self.seen_source),
            "base_example_reuse_fraction":(
                (self.total_draws-len(self.seen_base))/self.total_draws
                if self.total_draws else 0.),
            "domain_example_reuse_fraction":(
                (self.total_draws-len(self.seen_source))/self.total_draws
                if self.total_draws else 0.),
            "per_domain":{
                str(domain):{
                    "draws":int(self.domain_draws[domain]),
                    "unique_examples":int(unique_by_domain[domain]),
                    "repeated_draws":int(self.domain_draws[domain]-
                                         unique_by_domain[domain]),
                }
                for domain in sorted(self.domain_draws)},
            "continuous_transform_domain_id":-1,
        }

    def state_dict(self) -> dict:
        return {
            "schema":"drift-bgd-exposure-state-v1",
            "dataset_size":self.dataset_size,
            "num_domains":self.num_domains,
            "total_draws":self.total_draws,
            "seen_base":sorted(self.seen_base),
            "seen_source":[list(x) for x in sorted(self.seen_source)],
            "domain_draws":{str(k):int(v)
                            for k,v in sorted(self.domain_draws.items())},
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("schema")!="drift-bgd-exposure-state-v1":
            raise ValueError("Unknown exposure checkpoint schema")
        if (state.get("dataset_size")!=self.dataset_size or
                state.get("num_domains")!=self.num_domains):
            raise ValueError("Exposure checkpoint dataset/domain identity mismatch")
        bases=state.get("seen_base")
        pairs=state.get("seen_source")
        try:
            unique_base=set(int(v) for v in bases)
            unique_source=set((int(domain),int(index))
                              for domain,index in pairs)
            domain_draws=Counter({int(k):int(v)
                                  for k,v in state["domain_draws"].items()})
            draws=int(state["total_draws"])
        except (TypeError,KeyError,ValueError) as exc:
            raise ValueError("Invalid serialized exposure counters") from exc
        if (len(unique_base)!=len(bases) or
                len(unique_source)!=len(pairs) or
                unique_base!={index for _,index in unique_source} or
                any(not 0<=index<self.dataset_size for index in unique_base) or
                any(not -1<=domain<self.num_domains
                    for domain,_ in unique_source) or
                any(domain not in range(-1,self.num_domains) or count<0
                    for domain,count in domain_draws.items()) or
                draws<0 or draws!=sum(domain_draws.values()) or
                draws<len(unique_source)):
            raise ValueError("Inconsistent exposure checkpoint evidence")
        for domain in domain_draws:
            unique=sum(source==domain for source,_ in unique_source)
            if domain_draws[domain]<unique:
                raise ValueError("Exposure checkpoint has fewer draws than unique samples")
        # Commit only after whole-state invariants have passed.
        self.seen_base=unique_base
        self.seen_source=unique_source
        self.domain_draws=domain_draws
        self.total_draws=draws
