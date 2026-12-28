"""§30.3.5 xMTF: learned MFCs, low-dimensional outer actor and TSH transfer."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from common import (
    Critic, STATE, TASKS, datasets, finish, frozen, lambda_loss, launch, mlp, parser,
    rank_metrics, sample, soft_update, update, vector
)

PAPER = "cao2025xmtf"


class MonotonicFusionCells(nn.Module):
    """Monotonicity is encouraged by pairwise loss, not assumed from the MLP."""
    def __init__(self):
        super().__init__(); self.cells = nn.ModuleList([mlp(STATE+1, 1) for _ in range(TASKS)])

    def forward(self, state, scores):
        context = state[:, None].expand(-1, scores.shape[1], -1)
        return torch.cat([cell(torch.cat((context, scores[..., k:k+1]), -1)).sigmoid() for k, cell in enumerate(self.cells)], -1)


def monotonic_loss(original, transformed):
    ordered = original[:, :, None, :] < original[:, None, :, :]
    violation = F.relu(transformed[:, :, None, :]-transformed[:, None, :, :])
    return (violation*ordered).sum()/ordered.sum().clamp_min(1)


def outer_transform(q, action):
    return q*(1+action[:, None]*q)


def transfer_loss(student_scores, teacher_scores):
    order = teacher_scores[:, :, None] < teacher_scores[:, None, :]
    difference = student_scores[:, None, :]-student_scores[:, :, None]
    return (F.softplus(-difference)*order).sum()/order.sum().clamp_min(1)


def train(args):
    data, test, source = datasets(args)
    if not 0 <= args.mono_weight <= 1: raise ValueError("monotonic weight must be in [0,1]")
    cells, actor, critic = MonotonicFusionCells(), mlp(STATE, TASKS), Critic()
    ta, tq = frozen(actor), frozen(critic)
    models = [cells, actor, critic]; before = [vector(m) for m in models]
    oi, oa, oq = [torch.optim.Adam(m.parameters(), lr=.001) for m in models]
    # Supervised initialization of the full high-dimensional fusion representation.
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        inner = cells(b.state, b.scores)
        initial_loss = sum(lambda_loss(inner.sum(-1), b.labels[..., k], b.observed[..., k]) for k in range(TASKS)) + monotonic_loss(b.scores, inner)
        update(oi, initial_loss, cells.parameters())
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        # TSH phase one: inner representation fixed while RL updates K outer coefficients.
        with torch.no_grad():
            y = b.feedback.sum(-1)+.95*(1-b.done)*tq(b.next_state, ta(b.next_state).sigmoid()).squeeze(-1)
        critic_loss = F.mse_loss(critic(b.state, b.action).squeeze(-1), y)
        update(oq, critic_loss, critic.parameters())
        actor_loss = -critic(b.state, actor(b.state).sigmoid()).mean()
        update(oa, actor_loss, actor.parameters())
        # TSH phase two: freeze outer policy, transfer its ranking into inner MFCs.
        with torch.no_grad():
            teacher = outer_transform(cells(b.state, b.scores), actor(b.state).sigmoid()).sum(-1)
        inner = cells(b.state, b.scores)
        mono = monotonic_loss(b.scores, inner)
        transfer = transfer_loss(inner.sum(-1), teacher)
        inner_loss = args.mono_weight*mono+(1-args.mono_weight)*transfer
        update(oi, inner_loss, cells.parameters())
        soft_update(ta, actor); soft_update(tq, critic)
    with torch.no_grad():
        q = cells(test.state, test.scores); action = actor(test.state).sigmoid()
        metrics = rank_metrics(outer_transform(q, action).sum(-1), test)
        metrics.update(critic_loss=critic_loss, actor_loss=actor_loss, transfer_loss=transfer,
                       monotonic_penalty=monotonic_loss(test.scores, q), outer_min_derivative=(1+2*action[:, None]*q).min())
    return finish(PAPER, models, before, metrics, args, source)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--mono-weight", type=float, default=.5); launch(p, train)
