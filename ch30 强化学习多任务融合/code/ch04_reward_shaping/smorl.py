"""§30.5.1 SMORL: sequential recommendation with a scalarized vector-Q regularizer."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import (
    HISTORY, ITEMS, Tensor, fields, finish, frozen, launch, parser, seed_all,
    soft_update, update, vector
)

PAPER = "stamenkovic2022choosing"


@dataclass
class Sequences:
    sequence: Tensor
    next_sequence: Tensor
    action: Tensor
    target: Tensor
    done: Tensor

    def take(self, i): return Sequences(*(getattr(self, f.name)[i] for f in fields(self)))
    def __len__(self): return len(self.target)


def synthetic_sequences(count, seed):
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(ITEMS, (count,), generator=g)
    # Persistent item-topic preferences, fixed catalog IDs across train and test.
    sequence = (start[:, None] + torch.arange(HISTORY)[None]) % ITEMS
    target = (sequence[:, -1]+1+torch.bernoulli(torch.full((count,), .2), generator=g).long()) % ITEMS
    next_sequence = torch.cat((sequence[:, 1:], target[:, None]), -1)
    action = torch.where(torch.rand(count, generator=g) < .8, target, torch.randint(ITEMS, (count,), generator=g))
    done = ((torch.arange(count)+1)%8 == 0).float()
    return Sequences(sequence, next_sequence, action, target, done)


def load_sequences(path):
    with np.load(path, allow_pickle=False) as z:
        keys = {f.name for f in fields(Sequences)} | {"diversity_embedding"}
        if not keys <= set(z.files): raise ValueError(f"missing sequence NPZ fields: {sorted(keys-set(z.files))}")
        data = Sequences(*(torch.as_tensor(np.array(z[f.name], copy=True)) for f in fields(Sequences)))
        embedding = torch.as_tensor(z["diversity_embedding"]).float()
    if len(data) < 16 or data.sequence.shape != (len(data), HISTORY) or data.next_sequence.shape != data.sequence.shape:
        raise ValueError("invalid sequence shapes")
    for f in fields(data):
        value = getattr(data, f.name)
        shape = (len(data), HISTORY) if f.name in {"sequence", "next_sequence"} else (len(data),)
        if value.shape != shape or not torch.isfinite(value).all() or (f.name != "done" and ((value<0)|(value>=ITEMS)|(value!=value.round())).any()):
            raise ValueError(f"invalid sequence field: {f.name}")
        if f.name == "done" and not torch.isin(value, torch.tensor([0, 1])).all():
            raise ValueError("binary done required")
        setattr(data, f.name, value.float() if f.name == "done" else value.long())
    if embedding.shape != (ITEMS, 16) or not torch.isfinite(embedding).all() or (embedding.norm(dim=-1)==0).any():
        raise ValueError("diversity embedding must be finite nonzero [12,16]")
    return data, F.normalize(embedding, dim=-1)


def sequence_data(args):
    seed_all(args.seed)
    if not args.data:
        train, test = synthetic_sequences(args.samples, args.seed), synthetic_sequences(64, args.seed+10000)
        generator = torch.Generator().manual_seed(2026)
        embedding = F.normalize(torch.randn(ITEMS, 16, generator=generator), dim=-1)
        return train, test, embedding, "[MOCK] synthetic item-ID sequences"
    data, embedding = load_sequences(args.data)
    if args.test_data:
        test, test_embedding = load_sequences(args.test_data)
        if not torch.allclose(embedding, test_embedding):
            raise ValueError("train/test diversity embeddings must describe the same catalog")
        return data, test, embedding, "provided independent sequence train/test NPZ"
    boundaries = torch.where(data.done.bool())[0]
    boundaries = boundaries[(boundaries>=7)&(boundaries<len(data)-8)]
    if not len(boundaries): raise ValueError("sequence train/test split needs terminal boundary")
    cut = int(boundaries[(boundaries-.8*len(data)).abs().argmin()])+1
    return data.take(slice(0, cut)), data.take(slice(cut, None)), embedding, "provided sequence NPZ"


class SMORL(nn.Module):
    def __init__(self):
        super().__init__(); self.embedding = nn.Embedding(ITEMS, 16); self.gru = nn.GRU(16, 32, batch_first=True)
        self.supervised = nn.Linear(32, ITEMS)
        self.qheads = nn.ModuleList([nn.Linear(32, ITEMS) for _ in range(3)])

    def forward(self, sequence):
        _, state = self.gru(self.embedding(sequence)); state = state[-1]
        return self.supervised(state), torch.stack([head(state) for head in self.qheads], -1)


def reward_vector(sequence, action, target, embedding, popular):
    accuracy = (action == target).float()
    diversity = 1-(embedding[sequence[:, -1]]*embedding[action]).sum(-1)
    novelty = (~popular[action]).float()
    return torch.stack((accuracy, diversity, novelty), -1)


def scalarized_target(next_q, rewards, done, weights, gamma=.95):
    # One shared greedy action for all objectives, never a separate argmax/head.
    next_action = (next_q*weights).sum(-1).argmax(-1)
    return rewards+gamma*(1-done[:, None])*next_q[torch.arange(len(done)), next_action]


def train(args):
    data, test, embedding, source = sequence_data(args)
    if args.rl_weight < 0 or not 0 < args.popular_fraction < 1: raise ValueError("RL weight nonnegative; popular fraction in (0,1)")
    model = SMORL(); target_model = frozen(model)
    before = [vector(model)]; optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    counts = torch.bincount(data.sequence.flatten(), minlength=ITEMS)
    popular = torch.zeros(ITEMS, dtype=torch.bool)
    popular[counts.argsort(descending=True)[:max(1, int(args.popular_fraction*ITEMS))]] = True
    weights = torch.tensor([1., .3, .3])
    for _ in range(args.steps):
        b = data.take(torch.randint(len(data), (min(args.batch_size, len(data)),)))
        logits, q = model(b.sequence)
        action = logits.detach().argmax(-1) if args.reward_action == "predicted" else b.action
        with torch.no_grad():
            reward = reward_vector(b.sequence, action, b.target, embedding, popular)
            _, next_q = target_model(b.next_sequence)
            y = scalarized_target(next_q, reward, b.done, weights)
        current = q[torch.arange(len(b)), action]
        td_loss = ((y-current)*weights).sum(-1).square().mean()
        supervised_loss = F.cross_entropy(logits, b.target)
        loss = supervised_loss+args.rl_weight*td_loss
        update(optimizer, loss, model.parameters()); soft_update(target_model, model)
    with torch.no_grad():
        logits, _ = model(test.sequence); action = logits.argmax(-1)
        reward = reward_vector(test.sequence, action, test.target, embedding, popular)
        rank = logits.argsort(-1, descending=True).argsort(-1)[torch.arange(len(test)), test.target]
        metrics = {"hit_at_5": (rank<5).float().mean(), "ndcg_at_5": torch.where(rank<5, 1/torch.log2(rank.float()+2), 0.).mean(),
                   "diversity": reward[:, 1].mean(), "novelty": reward[:, 2].mean(),
                   "supervised_ce": supervised_loss, "scalarized_td": td_loss, "total_loss": loss}
    return finish(PAPER, [model], before, metrics, args, source, serving_head="supervised")


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--rl-weight", type=float, default=.1)
    p.add_argument("--popular-fraction", type=float, default=.2)
    p.add_argument("--reward-action", choices=["predicted", "logged"], default="predicted"); launch(p, train)
