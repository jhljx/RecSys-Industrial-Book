"""Shared tensors, [MOCK] request logs, strict NPZ input and numerical utilities.

The ten paper modules own their models and training loops. This file only shares
the request schema, preprocessing, metrics and optimizer mechanics.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, fields
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

STATE, TASKS, ITEMS, FEATURE, HISTORY = 8, 4, 12, 8, 5


@dataclass
class Requests:
    state: Tensor
    next_state: Tensor
    scores: Tensor
    labels: Tensor
    observed: Tensor
    items: Tensor
    history: Tensor
    action: Tensor
    feedback: Tensor
    done: Tensor
    session_end: Tensor
    mature: Tensor
    gap: Tensor
    activity: Tensor
    chosen: Tensor

    def take(self, index) -> "Requests":
        return Requests(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def __len__(self):
        return len(self.state)


def seed_all(seed: int):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


def synthetic(count=256, seed=42) -> Requests:
    """Full-feedback simulator; its unexposed labels are never real observations.

    Independent train/test seeds create disjoint synthetic users. Each eight-request
    user trajectory has two sessions, and the fourth request is a nonterminal
    cross-session transition. The last request is the end of the finite trajectory.
    """
    g = torch.Generator().manual_seed(seed)
    count = max(16, (count // 8) * 8)
    state = torch.randn(count, STATE, generator=g)
    for t in range(1, count):
        if t % 8:
            state[t] = .8 * state[t-1] + .2 * state[t]
    items = torch.randn(count, ITEMS, FEATURE, generator=g)
    truth = torch.stack([(items[..., k] + state[:, None, k] * items[..., (k+4) % FEATURE]).sigmoid() for k in range(TASKS)], -1)
    scores = (truth + .08 * torch.randn(truth.shape, generator=g)).clamp(.01, .99)
    labels = torch.bernoulli(truth, generator=g)
    labels[..., 1] *= labels[..., 0]  # sparse conversion / interaction
    history = torch.randn(count, HISTORY, FEATURE, generator=g)
    action = (.5 + .15 * torch.randn(count, TASKS, generator=g)).clamp(.05, .95)
    chosen = (scores * action[:, None]).sum(-1).argmax(-1)
    feedback = labels[torch.arange(count), chosen]
    feedback[:, 0] = truth[torch.arange(count), chosen, 0]  # continuous watch proxy
    done = ((torch.arange(count) + 1) % 8 == 0).float()
    session_end = ((torch.arange(count) + 1) % 4 == 0).float()
    next_state = torch.roll(state, -1, 0); next_state[done.bool()] = 0
    gap = torch.exp(2 - state[:, 0] + .3 * torch.randn(count, generator=g))
    return Requests(state, next_state, scores, labels, torch.ones_like(labels), items,
                    history, action, feedback, done, session_end, torch.ones(count), gap,
                    (state[:, 1] > 0).long(), chosen)


def load_npz(path: Path) -> Requests:
    """Strict preprocessed request schema, no pickle, no guessed missing feedback."""
    with np.load(path, allow_pickle=False) as archive:
        missing = {f.name for f in fields(Requests)} - set(archive.files)
        if missing:
            raise ValueError(f"missing NPZ fields: {sorted(missing)}")
        payload = {f.name: torch.from_numpy(np.array(archive[f.name], copy=True)) for f in fields(Requests)}
    data = Requests(**payload)
    n = len(data)
    shapes = {"state": (n, STATE), "next_state": (n, STATE), "scores": (n, ITEMS, TASKS),
              "labels": (n, ITEMS, TASKS), "observed": (n, ITEMS, TASKS), "items": (n, ITEMS, FEATURE),
              "history": (n, HISTORY, FEATURE), "action": (n, TASKS), "feedback": (n, TASKS)}
    for f in fields(data):
        value = getattr(data, f.name)
        target = shapes.get(f.name, (n,))
        if tuple(value.shape) != target or not torch.isfinite(value).all():
            raise ValueError(f"invalid shape/nonfinite field: {f.name}; expected {target}")
        if f.name in {"activity", "chosen"} and not (value == value.round()).all():
            raise ValueError(f"integer field required: {f.name}")
        setattr(data, f.name, value.long() if f.name in {"activity", "chosen"} else value.float())
    for name in ["observed", "done", "session_end", "mature", "activity"]:
        if not torch.isin(getattr(data, name), torch.tensor([0, 1])).all():
            raise ValueError(f"binary field required: {name}")
    if n < 16 or not ((data.scores > 0) & (data.scores < 1)).all() or not ((data.labels >= 0) & (data.labels <= 1)).all():
        raise ValueError("need >=16 requests, scores in (0,1), labels in [0,1]")
    if not ((data.action > 0) & (data.action < 1)).all() or not ((data.chosen >= 0) & (data.chosen < ITEMS)).all() or (data.gap < 0).any():
        raise ValueError("invalid action/chosen/gap")
    if not data.observed[torch.arange(n), data.chosen].bool().all():
        raise ValueError("logged chosen item needs observed labels for every task")
    return data


def datasets(args):
    seed_all(args.seed)
    if args.data:
        all_data = load_npz(args.data)
        if args.test_data:
            return all_data, load_npz(args.test_data), "provided independent train/test NPZ"
        # Explicit trajectory-terminal cut avoids splitting a transition across sets.
        candidates = torch.where(all_data.done.bool())[0]
        candidates = candidates[(candidates >= 7) & (candidates < len(all_data)-8)]
        if not len(candidates):
            raise ValueError("real data requires terminal trajectory boundary for train/test split")
        cut = int(candidates[(candidates.float() - .8 * len(all_data)).abs().argmin()]) + 1
        return all_data.take(slice(0, cut)), all_data.take(slice(cut, None)), "provided NPZ"
    return synthetic(args.samples, args.seed), synthetic(64, args.seed+10000), "[MOCK] synthetic full-feedback requests"


def load_extra(path, name, count, shape, start=0):
    """Paper-specific successor context must be logged, never guessed by rolling."""
    with np.load(path, allow_pickle=False) as archive:
        if name not in archive.files:
            raise ValueError(f"required paper-specific NPZ field: {name}")
        value = torch.as_tensor(np.array(archive[name][start:start+count], copy=True)).float()
    if tuple(value.shape) != (count, *shape) or not torch.isfinite(value).all():
        raise ValueError(f"invalid paper-specific NPZ field: {name}")
    return value


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", type=Path)
    p.add_argument("--test-data", type=Path)
    p.add_argument("--checkpoint", type=Path)
    return p


def launch(p, train):
    args = p.parse_args()
    if not 1 <= args.steps <= 100000 or not 1 <= args.batch_size <= 4096 or args.samples < 16:
        p.error("steps must be positive (<=100000); batch size 1..4096; samples >=16")
    if args.test_data and not args.data:
        p.error("--test-data requires --data")
    try:
        result = train(args)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as error:
        p.error(str(error))


def mlp(input_dim, output_dim, hidden=32):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, output_dim))


class Critic(nn.Module):
    def __init__(self, actions=TASKS, objectives=1, state=STATE):
        super().__init__(); self.net = mlp(state+actions, objectives)

    def forward(self, s, a):
        return self.net(torch.cat((s, a), -1))


def frozen(model):
    result = copy.deepcopy(model)
    for p in result.parameters(): p.requires_grad_(False)
    return result


@torch.no_grad()
def soft_update(target, model, tau=.05):
    for dest, source in zip(target.parameters(), model.parameters()): dest.lerp_(source, tau)


def update(optimizer, loss, parameters):
    if not torch.isfinite(loss): raise ValueError("nonfinite training loss")
    optimizer.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(list(parameters), 10)
    optimizer.step()


def sample(data, batch_size):
    return data.take(torch.randint(len(data), (min(batch_size, len(data)),)))


def vector(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()]).clone()


def finish(paper, models, before, metrics, args, source, **extra):
    delta = sum(float((vector(m)-v).norm()) for m, v in zip(models, before))
    if delta <= 0: raise ValueError("no model parameters changed")
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"paper": paper, "seed": args.seed,
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "models": [m.state_dict() for m in models]}, args.checkpoint)
    return {"status": "ok", "paper": paper, "data": source,
            "training": {"steps": args.steps, "parameter_delta": delta},
            "metrics": {k: float(v) for k, v in metrics.items()}, **extra}


def ndcg(scores, labels, observed=None):
    """NDCG on observed candidates only; zero-IDCG queries contribute zero."""
    if observed is None: observed = torch.ones_like(labels)
    gains = (torch.pow(2, labels)-1) * observed
    rank = scores.masked_fill(~observed.bool(), -torch.inf).argsort(-1, descending=True)
    discount = torch.log2(torch.arange(scores.shape[-1], device=scores.device)+2.)
    dcg = (gains.gather(-1, rank)/discount).sum(-1)
    ideal = (gains.sort(-1, descending=True).values/discount).sum(-1)
    return torch.where(ideal > 0, dcg/ideal.clamp_min(1e-8), torch.zeros_like(dcg))


def rank_metrics(scores, data):
    return {f"ndcg_task_{k}": float(ndcg(scores, data.labels[..., k], data.observed[..., k]).mean()) for k in range(TASKS)}


def lambda_loss(scores, relevance, observed):
    """Pairwise logistic weighted by exact |delta NDCG|, ranks stop-gradient."""
    gains = (2**relevance - 1) * observed
    order = scores.detach().masked_fill(~observed.bool(), -torch.inf).argsort(-1, descending=True)
    ranks = order.argsort(-1).float()
    discount = 1 / torch.log2(ranks+2)
    ideal = (gains.sort(-1, descending=True).values / torch.log2(torch.arange(scores.shape[-1])+2.)).sum(-1).clamp_min(1e-8)
    weight = ((gains[..., :, None]-gains[..., None, :])*(discount[..., :, None]-discount[..., None, :])).abs()/ideal[..., None, None]
    valid = (relevance[..., :, None] > relevance[..., None, :]) & observed[..., :, None].bool() & observed[..., None, :].bool()
    loss = F.softplus(-(scores[..., :, None]-scores[..., None, :]))*weight*valid
    return loss.sum()/valid.sum().clamp_min(1)


class MultiTaskExperts(nn.Module):
    """One-level PLE or MMoE with task-specific towers; CPU teaching widths."""
    def __init__(self, input_dim=STATE+FEATURE, tasks=TASKS, ple=False):
        super().__init__(); self.tasks, self.ple = tasks, ple
        self.shared = nn.ModuleList([mlp(input_dim, 16) for _ in range(2)])
        self.private = nn.ModuleList([mlp(input_dim, 16) for _ in range(tasks)]) if ple else None
        self.gates = nn.ModuleList([nn.Linear(input_dim, 3 if ple else 2) for _ in range(tasks)])
        self.towers = nn.ModuleList([mlp(16, 16) for _ in range(tasks)])
        self.heads = nn.ModuleList([nn.Linear(16, 1) for _ in range(tasks)])

    def forward(self, x, representations=False):
        shared = torch.stack([e(x) for e in self.shared], -2)
        towers = []
        for k in range(self.tasks):
            experts = torch.cat((shared, self.private[k](x).unsqueeze(-2)), -2) if self.ple else shared
            towers.append(self.towers[k]((self.gates[k](x).softmax(-1).unsqueeze(-1)*experts).sum(-2)))
        if representations: return torch.stack(towers, -2)
        return torch.cat([self.heads[k](towers[k]).sigmoid() for k in range(self.tasks)], -1)


def candidate_features(data):
    return torch.cat((data.state[:, None].expand(-1, ITEMS, -1), data.items), -1)
