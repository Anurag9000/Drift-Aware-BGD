"""Original BGD continuous multinomial task-probability profile.

The profile follows the official implementation's triangular/plateau profile
and categorical per-example source sampling, rather than the new finite
exposure-balanced intervention. This is a SEPARATE research protocol.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .config import StreamConfig
from .schedule import StepPlan
from .data import (LearnerBatch, EnvironmentTruth, StreamEnvelope,
                   DomainQueue, DomainTransformer)


def paper_probability_profiles(steps: int, domains: int, beta: float) -> torch.Tensor:
    if steps < 1 or domains < 2 or beta <= 1:
        raise ValueError("Invalid original-paper probability profile settings")
    profiles = torch.zeros(domains, steps, dtype=torch.float64)
    for j in range(domains):
        start = max(int((beta*j-1)*steps/(beta*domains)), 0)
        peak_start = int((beta*j+1)*steps/(beta*domains))
        peak_end = int((beta*j+(beta-1))*steps/(beta*domains))
        end = min(int((beta*j+(beta+1))*steps/(beta*domains)), steps)
        if j == 0:
            profiles[j, start:peak_start] = 1.0
        elif peak_start > start:
            profiles[j, start:peak_start] = torch.arange(
                peak_start-start, dtype=torch.float64)/(peak_start-start)
        profiles[j, peak_start:peak_end] = 1.0
        if j == domains-1:
            profiles[j, peak_end:end] = 1.0
        elif end > peak_end:
            profiles[j, peak_end:end] = 1.0 - (
                torch.arange(end-peak_end, dtype=torch.float64)/(end-peak_end))
    totals = profiles.sum(0)
    if torch.any(totals <= 0):
        raise ValueError("Original probability profile leaves zero-probability steps")
    return (profiles/totals).T.contiguous()


class OriginalPaperSchedule:
    def __init__(self, cfg: StreamConfig):
        cfg.validate()
        if cfg.scenario != "paper_profile":
            raise ValueError("Paper schedule requires paper_profile scenario")
        self.cfg = cfg
        self.probs = paper_probability_profiles(
            cfg.total_steps, cfg.num_domains, cfg.paper_beta)
        dominant = self.probs.argmax(dim=1).tolist()
        self.steps = [StepPlan("hold" if self.probs[t].max().item() >= 0.999999
                               else "transition", j, j, cfg.batch_size,
                               0, 0.0, None)
                      for t,j in enumerate(dominant)]
        self._transition_events = []
        for j in range(1, cfg.num_domains):
            active = torch.where(self.probs[:, j] > 1e-12)[0]
            if active.numel():
                begin = int(active[0])
                previous_active = torch.where(self.probs[:, j-1] > 1e-12)[0]
                end = int(previous_active[-1])+1 if previous_active.numel() else begin
                self._transition_events.append({
                    "index": j-1, "start": begin, "end": max(end, begin),
                    "from_domain": j-1, "to_domain": j})

    def __len__(self):
        return self.cfg.total_steps

    def __getitem__(self, t: int):
        return self.steps[t]

    def transitions(self):
        return self._transition_events

    def exposure_counts(self):
        return (self.probs.sum(0)*self.cfg.batch_size).tolist()


class OriginalPaperStream:
    def __init__(self, cfg: StreamConfig, images: torch.Tensor, labels: torch.Tensor):
        cfg.validate()
        if len(images) != len(labels) or len(labels) == 0:
            raise ValueError("Empty/inconsistent training dataset")
        self.cfg, self.images, self.labels = cfg, images, labels
        self.schedule = OriginalPaperSchedule(cfg)
        self.transforms = DomainTransformer(cfg)
        self.queues = [DomainQueue(len(labels), cfg.training_seed+7919*j)
                       for j in range(cfg.num_domains)]
        self.generator = torch.Generator().manual_seed(cfg.training_seed+34871)
        # Original 2019 sampler invokes np.random.permutation for every
        # positive-probability source each minibatch (including zero realized
        # count). Keep a private RandomState so checkpoint/resume is exact.
        self.numpy_rng = (np.random.RandomState(cfg.training_seed)
                          if cfg.paper_sampler_backend == "legacy_numpy" else None)
        self.cursor = 0

    def next_batch(self):
        if self.cursor >= len(self.schedule):
            raise StopIteration
        p = self.schedule.probs[self.cursor].float()
        assigned = torch.multinomial(p, self.cfg.batch_size, replacement=True,
                                    generator=self.generator)
        # The original sampler concatenates each source-domain's selected
        # samples in task order, using a NEW random permutation of its
        # complete source pool for every streamed batch. Unlike cycling
        # queues, this allows repetition across consecutive minibatches.
        x_parts, y_parts, id_parts, index_parts = [], [], [], []
        for j in range(self.cfg.num_domains):
            count = int((assigned == j).sum().item())
            if self.numpy_rng is not None:
                # Match ContinuousMultinomialSampler.generate_iters_indices:
                # draw a fresh full NumPy permutation for every source whose
                # *nominal* probability is positive, even when count == 0.
                if not bool(p[j] > 0):
                    continue
                perm = self.numpy_rng.permutation(len(self.labels))
                idx = torch.as_tensor(perm[:count].copy(), dtype=torch.long)
                if not count:
                    continue
            else:
                if not count:
                    continue
                idx = torch.randperm(len(self.labels),
                                     generator=self.queues[j].generator)[:count]
            if count > len(self.labels):
                raise ValueError("Original minibatch sampler requires count <= source pool size")
            x_parts.append(self.transforms(self.images[idx], j))
            y_parts.append(self.labels[idx])
            id_parts.append(torch.full((count,), j, dtype=torch.long))
            index_parts.append(idx)
        first = torch.cat(x_parts)
        targets = torch.cat(y_parts)
        source_ids = torch.cat(id_parts)
        sample_ids = torch.cat(index_parts)
        if len(targets) != self.cfg.batch_size:
            raise AssertionError("Paper sampler failed to fill complete minibatch")
        self.cursor += 1
        truth = EnvironmentTruth(source_ids, sample_ids, "continuous_multinomial",
                                 None, float(p.max().item()))
        return StreamEnvelope(LearnerBatch(first, targets), truth)

    def state_dict(self):
        return {"cursor": self.cursor,
                "queues": [q.state_dict() for q in self.queues],
                "sampler_backend": self.cfg.paper_sampler_backend,
                "numpy_rng_state": (self.numpy_rng.get_state()
                                    if self.numpy_rng is not None else None),
                "generator_state": self.generator.get_state()}

    def load_state_dict(self, state):
        if not 0 <= state["cursor"] <= len(self.schedule):
            raise ValueError("Invalid paper stream cursor")
        if len(state["queues"]) != len(self.queues):
            raise ValueError("Paper stream domain count mismatch")
        if state.get("sampler_backend") != self.cfg.paper_sampler_backend:
            raise ValueError("Paper sampler backend checkpoint mismatch")
        self.cursor = int(state["cursor"])
        for q, saved in zip(self.queues, state["queues"]):
            q.load_state_dict(saved)
        self.generator.set_state(state["generator_state"].cpu())
        if self.numpy_rng is not None:
            if state.get("numpy_rng_state") is None:
                raise ValueError("Missing original NumPy sampler RNG state")
            self.numpy_rng.set_state(state["numpy_rng_state"])
