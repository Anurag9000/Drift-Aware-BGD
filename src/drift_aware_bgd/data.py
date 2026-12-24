"""Task-free learner-facing minibatches and isolated environment provenance.

No task/domain metadata is attached to LearnerBatch. Metadata can only be
accessed through StreamEnvelope.truth by the experiment/evaluation harness.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import random
import torch
import torch.nn.functional as F
from .config import StreamConfig
from .schedule import make_schedule


@dataclass(frozen=True)
class LearnerBatch:
    inputs: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class EnvironmentTruth:
    source_domains: torch.Tensor
    source_indices: torch.Tensor
    phase: str
    transition_index: int | None
    mixture_weight: float
    chunk_index: int | None = None
    corrupted_labels: int = 0


@dataclass(frozen=True)
class StreamEnvelope:
    learner: LearnerBatch
    truth: EnvironmentTruth


def prepare_mnist(images: torch.Tensor) -> torch.Tensor:
    """Official padded 32x32 normalization used by continuous BGD PMNIST."""
    x = images.float().unsqueeze(1).div_(255.0)
    x = F.pad(x, (2, 2, 2, 2))
    return (x - 0.1000) / 0.2752


def _stratified_indices(labels: torch.Tensor, val_size: int, seed: int):
    if not 0 <= val_size < len(labels):
        raise ValueError("Invalid validation split size")
    # Zero holdout is the historical BGD reproduction protocol. Keep the
    # entire original MNIST training pool in original dataset index order.
    if val_size == 0:
        return (torch.arange(len(labels), dtype=torch.long),
                torch.empty(0, dtype=torch.long))
    gen = torch.Generator().manual_seed(seed)
    unique = labels.unique(sorted=True)
    counts = [int((labels == value).sum().item()) for value in unique]
    fractions = [val_size * c / len(labels) for c in counts]
    allocation = [int(math.floor(v)) for v in fractions]
    for idx in sorted(range(len(fractions)), key=lambda j: fractions[j]-allocation[j], reverse=True)[
            :val_size-sum(allocation)]:
        allocation[idx] += 1
    train, val = [], []
    for value, n in zip(unique, allocation):
        idx = torch.where(labels == value)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        val.extend(idx[:n].tolist())
        train.extend(idx[n:].tolist())
    # The accumulated class lists are ordered class-by-class. build_eval_sets
    # slices the first max_eval_examples items, so leaving validation grouped
    # would produce a class-biased evaluation set (often only digits 0 and 1).
    # Shuffle both lists independently with the fixed split RNG, maintaining
    # exact stratification, disjointness and reproducibility.
    train_idx = torch.tensor(train, dtype=torch.long)
    val_idx = torch.tensor(val, dtype=torch.long)
    train_idx = train_idx[torch.randperm(len(train_idx), generator=gen)]
    val_idx = val_idx[torch.randperm(len(val_idx), generator=gen)]
    return train_idx, val_idx


def load_mnist(cfg: StreamConfig, root: str | Path = "data",
               *, download: bool = True) -> tuple:
    """Use torchvision only at dataset-load time; tests need not download."""
    from torchvision.datasets import MNIST
    train = MNIST(root=str(root), train=True, download=download)
    test = MNIST(root=str(root), train=False, download=download)
    train_indices, val_indices = _stratified_indices(
        train.targets, cfg.validation_size, cfg.training_seed + 100000)
    return ((train.data[train_indices], train.targets[train_indices]),
            (train.data[val_indices], train.targets[val_indices]),
            (test.data, test.targets))


def load_cifar10(cfg: StreamConfig, root: str | Path = "data",
                 *, download: bool = True) -> tuple:
    """Official CIFAR10 with deterministic stratified validation split."""
    from torchvision.datasets import CIFAR10
    import numpy as np
    train=CIFAR10(root=str(root),train=True,download=download)
    test=CIFAR10(root=str(root),train=False,download=download)
    images=torch.from_numpy(np.asarray(train.data).copy())
    labels=torch.tensor(train.targets,dtype=torch.long)
    test_images=torch.from_numpy(np.asarray(test.data).copy())
    test_labels=torch.tensor(test.targets,dtype=torch.long)
    train_idx,val_idx=_stratified_indices(
        labels,cfg.validation_size,cfg.training_seed+100000)
    return ((images[train_idx],labels[train_idx]),
            (images[val_idx],labels[val_idx]),
            (test_images,test_labels))


def make_synthetic(cfg: StreamConfig) -> tuple:
    """Deterministic, learnable 10-class 28x28 proxy for end-to-end smoke tests."""
    gen = torch.Generator().manual_seed(123456)
    prototypes = torch.zeros((10, 28, 28), dtype=torch.float32)
    for cls in range(10):
        row = 2 + (cls // 5) * 12
        col = 2 + (cls % 5) * 5
        prototypes[cls, row:row+7, col:col+3] = 180.0
        prototypes[cls, row+3:row+5, col:col+4] = 240.0

    def sample(n):
        labels = torch.arange(n, dtype=torch.long) % 10
        order = torch.randperm(n, generator=gen)
        labels = labels[order]
        images = prototypes[labels] + 10 * torch.randn((n, 28, 28), generator=gen)
        return images.clamp(0, 255).to(torch.uint8), labels
    return sample(1000), sample(200), sample(200)


class DomainTransformer:
    def __init__(self, cfg: StreamConfig):
        self.cfg = cfg
        gen = torch.Generator().manual_seed(cfg.transformation_seed)
        severity = {"mild": 0.1, "medium": 0.4, "strong": 1.0}[cfg.severity]
        self.permutations = []
        if cfg.scenario == "paper_profile":
            # Official main.py: random.seed(permute_seed) then repeat
            # permutation=list(range(1024)); random.shuffle(permutation).
            # Use a private Python RNG to leave all training RNG streams alone.
            source_rng = random.Random(cfg.transformation_seed)
            self.permutations.append(torch.arange(1024))
            for _ in range(1, cfg.num_domains):
                permutation = list(range(1024))
                source_rng.shuffle(permutation)
                self.permutations.append(torch.tensor(permutation, dtype=torch.long))
        else:
            for domain in range(cfg.num_domains):
                perm = torch.arange(1024)
                if domain > 0:
                    subset_count = max(2, int(1024*severity))
                    subset = torch.randperm(1024, generator=gen)[:subset_count]
                    reordered = subset[torch.randperm(subset_count, generator=gen)]
                    perm[subset] = reordered
                self.permutations.append(perm)
        self.cifar_noise = None
        if cfg.name == "cifar10":
            noise_gen=torch.Generator().manual_seed(cfg.transformation_seed+777)
            self.cifar_noise=torch.randn((1,3,32,32),generator=noise_gen)
        self.gaussian_offsets = None
        if cfg.name == "gaussian":
            from .gaussian_benchmark import domain_offset
            self.gaussian_offsets = [
                domain_offset(cfg,k) for k in range(cfg.num_domains)]
        max_angle = {"mild": 15.0, "medium": 45.0, "strong": 90.0}[cfg.severity]
        self.angles = (list(cfg.rotation_angles) if cfg.rotation_angles else
                       [max_angle*d/(cfg.num_domains-1)
                        for d in range(cfg.num_domains)])

    def __call__(self, images: torch.Tensor, domain: int) -> torch.Tensor:
        if self.cfg.name == "cifar10":
            from .cifar_corruptions import apply_cifar_domain
            return apply_cifar_domain(images,domain=domain,cfg=self.cfg,
                                      noise_template=self.cifar_noise)
        if self.cfg.name == "gaussian":
            return images + self.gaussian_offsets[domain].to(images.device)
        if self.cfg.name in ("permuted", "synthetic"):
            x = prepare_mnist(images)
            return x.reshape(len(x), -1)[:, self.permutations[domain]].reshape(-1, 1, 32, 32)
        return self.rotate_at_angle(images, self.angles[domain])

    def rotate_at_angle(self, images: torch.Tensor, degrees: float) -> torch.Tensor:
        x = prepare_mnist(images)
        angle = math.radians(degrees)
        mat = torch.tensor([[math.cos(angle), -math.sin(angle), 0],
                            [math.sin(angle), math.cos(angle), 0]],
                           dtype=x.dtype).unsqueeze(0).repeat(len(x), 1, 1)
        grid = F.affine_grid(mat, x.shape, align_corners=False)
        pad_value = -0.1 / 0.2752
        return F.grid_sample(x-pad_value, grid, mode="bilinear",
                             padding_mode="zeros", align_corners=False) + pad_value


class DomainQueue:
    """Independent repeatable per-domain shuffled traversal of the base train set."""
    def __init__(self, size: int, seed: int):
        if size < 1:
            raise ValueError("Empty train pool")
        self.size = size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(size, generator=self.generator)
        self.offset = 0

    def take(self, count: int) -> torch.Tensor:
        if count == 0:
            return torch.empty(0, dtype=torch.long)
        collected = []
        while count:
            if self.offset == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.offset = 0
            n = min(count, self.size-self.offset)
            collected.append(self.order[self.offset:self.offset+n])
            self.offset += n
            count -= n
        return torch.cat(collected)

    def state_dict(self) -> dict:
        return {"order": self.order.clone(), "offset": self.offset,
                "rng_state": self.generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if state["order"].shape != (self.size,):
            raise ValueError("Queue order shape mismatch")
        if not 0 <= state["offset"] <= self.size:
            raise ValueError("Queue offset out of range")
        self.order = state["order"].clone()
        self.offset = state["offset"]
        self.generator.set_state(state["rng_state"].cpu())


class TaskFreeStream:
    def __init__(self, cfg: StreamConfig, train_images: torch.Tensor,
                 train_labels: torch.Tensor):
        cfg.validate()
        if len(train_images) != len(train_labels) or len(train_images) < 1:
            raise ValueError("Invalid train images/labels")
        self.cfg = cfg
        self.images = train_images
        self.labels = train_labels
        self.schedule = make_schedule(cfg)
        self.transforms = DomainTransformer(cfg)
        self.queues = [DomainQueue(len(train_labels),
                      cfg.training_seed + 7919*d) for d in range(cfg.num_domains)]
        self.mix_generator = torch.Generator().manual_seed(cfg.training_seed + 34871)
        self.noise_generator = torch.Generator().manual_seed(cfg.training_seed + 54601)
        self.cursor = 0

    def next_batch(self) -> StreamEnvelope:
        if self.cursor >= len(self.schedule):
            raise StopIteration
        plan = self.schedule[self.cursor]
        chunk_id = None
        if self.cfg.scenario == "stationary_chunks":
            chunk_id = self.cursor // self.cfg.chunk_steps
            if self.cursor > 0 and self.cursor % self.cfg.chunk_steps == 0:
                # Restart the source sampler without changing P(x,y).
                # This is an environmental chunking control, NOT a task switch.
                j = self.cfg.stationary_domain
                self.queues[j] = DomainQueue(
                    len(self.labels), self.cfg.training_seed + 7919*j +
                    chunk_id*1000003)
        if self.cfg.name in {"continuous_rotation", "synthetic_rotation"} and plan.phase == "transition":
            idx = self.queues[plan.from_domain].take(self.cfg.batch_size)
            alpha = (1-plan.weight)*self.transforms.angles[plan.from_domain] + (\
                     plan.weight)*self.transforms.angles[plan.to_domain]
            x = self.transforms.rotate_at_angle(self.images[idx], alpha)
            order = torch.randperm(self.cfg.batch_size, generator=self.mix_generator)
            batch = LearnerBatch(x[order], self.labels[idx][order])
            truth = EnvironmentTruth(torch.full((len(idx),), -1, dtype=torch.long),
                                     idx[order], plan.phase, plan.transition_index,
                                     plan.weight)
            self.cursor += 1
            return StreamEnvelope(batch, truth)
        idx_a = self.queues[plan.from_domain].take(plan.from_count)
        idx_b = self.queues[plan.to_domain].take(plan.to_count)
        from .track_b_mechanisms import domain_labels, corrupt_labels
        xs, ys, ids, indices = [], [], [], []
        if plan.from_count:
            xs.append(self.transforms(self.images[idx_a], plan.from_domain))
            ys.append(domain_labels(self.cfg, self.labels[idx_a], plan.from_domain))
            ids.append(torch.full((len(idx_a),), plan.from_domain, dtype=torch.long))
            indices.append(idx_a)
        if plan.to_count:
            xs.append(self.transforms(self.images[idx_b], plan.to_domain))
            ys.append(domain_labels(self.cfg, self.labels[idx_b], plan.to_domain))
            ids.append(torch.full((len(idx_b),), plan.to_domain, dtype=torch.long))
            indices.append(idx_b)
        order = torch.randperm(self.cfg.batch_size, generator=self.mix_generator)
        batch = LearnerBatch(torch.cat(xs)[order], torch.cat(ys)[order])
        if self.cfg.scenario == "stationary_noise":
            # Fresh iid observation noise from a private, checkpointable RNG.
            # Its distribution is stationary in time and independent of the
            # generating domain; labels and task-free metadata are unchanged.
            perturbation = torch.randn(
                batch.inputs.shape, generator=self.noise_generator,
                dtype=batch.inputs.dtype, device=batch.inputs.device)
            batch = LearnerBatch(
                batch.inputs + self.cfg.stationary_noise_std * perturbation,
                batch.labels)
        labels, corrupted = corrupt_labels(self.cfg, batch.labels, self.cursor)
        batch = LearnerBatch(batch.inputs, labels)
        truth = EnvironmentTruth(torch.cat(ids)[order], torch.cat(indices)[order],
                                 plan.phase, plan.transition_index, plan.weight,
                                 chunk_index=chunk_id, corrupted_labels=corrupted)
        self.cursor += 1
        return StreamEnvelope(batch, truth)

    def state_dict(self) -> dict:
        return {"cursor": self.cursor,
                "queues": [queue.state_dict() for queue in self.queues],
                "mix_rng_state": self.mix_generator.get_state(),
                "noise_rng_state": self.noise_generator.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if not 0 <= state["cursor"] <= len(self.schedule):
            raise ValueError("Stream cursor out of range")
        if len(state["queues"]) != len(self.queues):
            raise ValueError("Stream domain count mismatch")
        for queue, saved in zip(self.queues, state["queues"]):
            queue.load_state_dict(saved)
        self.mix_generator.set_state(state["mix_rng_state"].cpu())
        self.noise_generator.set_state(state["noise_rng_state"].cpu())
        self.cursor = int(state["cursor"])


def build_eval_sets(cfg: StreamConfig, data: tuple,
                    *, max_items: int | None = None) -> list[tuple]:
    images, labels = data
    n = min(len(images), cfg.max_eval_examples if max_items is None else max_items)
    if n < 1:
        raise ValueError("No evaluation examples")
    # An evaluator-only stratified subset removes the underlying dataset
    # order as a source of metric bias. Its fixed seed is independent of
    # training, environment and MC RNGs. Historical full-set evaluation
    # keeps the original ordering unchanged.
    if n < len(labels):
        _, chosen = _stratified_indices(labels, n, seed=131071)
        images, labels = images[chosen], labels[chosen]
    else:
        images, labels = images[:n], labels[:n]
    transform = DomainTransformer(cfg)
    from .track_b_mechanisms import domain_labels
    return [(transform(images, j), domain_labels(cfg, labels.clone(), j))
            for j in range(cfg.num_domains)]
