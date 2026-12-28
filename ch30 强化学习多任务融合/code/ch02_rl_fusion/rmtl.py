"""§30.3.2 RMTL: session transitions, per-task negative-BCE Q and dynamic loss weights."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from common import (
    FEATURE, STATE, datasets, finish, frozen, launch, load_extra, mlp, parser,
    soft_update, update, vector
)

PAPER = "liu2023multi"


class PredictionActor(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = mlp(STATE+FEATURE, 16)
        self.towers = nn.ModuleList([mlp(16, 1) for _ in range(2)])

    def forward(self, x):
        state = self.encoder(x).sigmoid()
        return torch.cat([tower(state).sigmoid() for tower in self.towers], -1)


class TaskCritics(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = mlp(STATE+FEATURE, 16)
        self.heads = nn.ModuleList([mlp(17, 1) for _ in range(2)])

    def forward(self, x, a):
        encoded = self.encoder(x).sigmoid()
        # Negative BCE rewards imply nonpositive values. This avoids negative
        # supervised weights without an arbitrary clamp of 1-lambda*Q.
        return torch.cat([-F.softplus(head(torch.cat((encoded, a[:, k:k+1]), -1))) for k, head in enumerate(self.heads)], -1)


def features(data, next_item=None):
    selected = data.items[torch.arange(len(data)), data.chosen]
    current = torch.cat((data.state, selected), -1)
    if next_item is None: next_item = torch.roll(selected, -1, 0)
    next_item[data.session_end.bool()] = 0
    return current, torch.cat((data.next_state, next_item), -1)


def negative_bce(action, labels):
    return -F.binary_cross_entropy(action.clamp(1e-6, 1-1e-6), labels, reduction="none")


def train(args):
    data, test, source = datasets(args)
    if args.weight_scale < 0: raise ValueError("weight scale must be nonnegative")
    actor, critic = PredictionActor(), TaskCritics()
    models = [actor, critic]; before = [vector(m) for m in models]
    oa, oq = [torch.optim.Adam(m.parameters(), lr=.001) for m in models]
    next_item = load_extra(args.data, "next_selected_item", len(data), (FEATURE,)) if args.data else None
    x, nx = features(data, next_item)
    labels = data.labels[torch.arange(len(data)), data.chosen, :2]
    # Initialize the multi-task actor, then build a fixed session replay from
    # its predictions; fusion coefficients are not CTR/CTCVR prediction actions.
    for _ in range(args.steps):
        i = torch.randint(len(data), (min(args.batch_size, len(data)),))
        pretrain_loss = F.binary_cross_entropy(actor(x[i]), labels[i])
        update(oa, pretrain_loss, actor.parameters())
    ta, tq = frozen(actor), frozen(critic)
    with torch.no_grad(): logged = actor(x)
    rewards = negative_bce(logged, labels)
    # Freeze actor during the initial critic fitting phase (bounded teaching
    # budget rather than pretending a fixed number of steps proves convergence).
    for _ in range(args.steps):
        i = torch.randint(len(data), (min(args.batch_size, len(data)),))
        with torch.no_grad(): target = rewards[i]+.95*(1-data.session_end[i, None])*tq(nx[i], ta(nx[i]))
        q_loss = F.mse_loss(critic(x[i], logged[i]), target)
        update(oq, q_loss, critic.parameters()); soft_update(tq, critic, tau=.8)
    for _ in range(args.steps):
        i = torch.randint(len(data), (min(args.batch_size, len(data)),))
        with torch.no_grad(): target = rewards[i]+.95*(1-data.session_end[i, None])*tq(nx[i], ta(nx[i]))
        q_loss = F.mse_loss(critic(x[i], logged[i]), target)
        update(oq, q_loss, critic.parameters())
        policy_loss = -tq(x[i], actor(x[i])).mean()
        update(oa, policy_loss, actor.parameters())
        prediction = actor(x[i])
        with torch.no_grad(): weights = 1-args.weight_scale*critic(x[i], prediction)
        supervised = (weights*F.binary_cross_entropy(prediction, labels[i], reduction="none")).mean()
        update(oa, supervised, actor.parameters())
        soft_update(ta, actor, tau=.8); soft_update(tq, critic, tau=.8)
    with torch.no_grad():
        tx, _ = features(test); target_labels = test.labels[torch.arange(len(test)), test.chosen, :2]
        prediction = actor(tx)
        metrics = {"heldout_bce": F.binary_cross_entropy(prediction, target_labels), "pretrain_bce": pretrain_loss, "critic_loss": q_loss,
                   "dynamic_bce": supervised, "policy_loss": policy_loss,
                   "weight_min": weights.min(), "weight_max": weights.max(), "reward_max": rewards.max()}
    return finish(PAPER, models, before, metrics, args, source)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--weight-scale", type=float, default=.7); launch(p, train)
