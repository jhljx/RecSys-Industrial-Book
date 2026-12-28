"""§30.3.3 RLUR: session-level retention cost, RND, two critics and activity policies."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from common import (
    Critic, FEATURE, STATE, TASKS, datasets, finish, frozen, launch, mlp, parser,
    rank_metrics, sample, soft_update, update, vector
)

PAPER = "cai2023reinforcing"


class ActivityActors(nn.Module):
    def __init__(self):
        super().__init__(); self.groups = nn.ModuleList([mlp(STATE, TASKS) for _ in range(2)])

    def forward(self, state, activity):
        outputs = torch.stack([model(state).sigmoid() for model in self.groups], 1)
        return outputs[torch.arange(len(state)), activity]


class RND(nn.Module):
    def __init__(self):
        super().__init__(); self.predictor = mlp(FEATURE, 16); self.target = frozen(mlp(FEATURE, 16))

    def error(self, history):
        x = history.mean(1)
        return (self.predictor(x)-self.target(x)).square().mean(-1)


def retention_cost(gap, probability, threshold, cap=5.):
    return (gap / ((1-probability)*threshold).clamp_min(.01)).clamp(0, cap)


def session_discount(session_end, done, gamma=.95):
    return (1-done)*torch.where(session_end.bool(), gamma, 1.)


def train(args):
    data, test, source = datasets(args)
    if not 0 <= args.regularization <= 1: raise ValueError("regularization must be in [0,1]")
    usable = (~data.session_end.bool() | data.mature.bool())
    data = data.take(usable)
    final = data.session_end.bool() & data.mature.bool()
    if not final.any(): raise ValueError("mature session return labels required")
    threshold = torch.quantile(data.gap[final], .5)
    normalizer = mlp(STATE, 1)
    actors, rnd, critics = ActivityActors(), RND(), nn.ModuleList([Critic(), Critic()])
    ta, tq = frozen(actors), frozen(critics)
    models = [actors, rnd, critics, normalizer]; before = [vector(m) for m in models]
    oa, oe, oq, on = [torch.optim.Adam(m.parameters(), lr=.001) for m in models]
    # Fit only training-set, matured session labels; no validation-set quantile.
    for _ in range(args.steps):
        probability = normalizer(data.state[final]).squeeze(-1)
        normalization_loss = F.binary_cross_entropy_with_logits(probability, (data.gap[final]<threshold).float())
        update(on, normalization_loss, normalizer.parameters())
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        with torch.no_grad():
            novelty = rnd.error(b.history)
            cost = retention_cost(b.gap, normalizer(b.state).sigmoid().squeeze(-1), threshold)*b.session_end
            immediate = b.feedback.sum(-1)+novelty
            rewards = torch.stack((cost, immediate), -1)
            na = ta(b.next_state, b.activity)
            target = rewards + session_discount(b.session_end, b.done)[:, None]*torch.cat([q(b.next_state, na) for q in tq], -1)
        q_loss = F.mse_loss(torch.cat([q(b.state, b.action) for q in critics], -1), target)
        update(oq, q_loss, critics.parameters())
        means = actors(b.state, b.activity)
        loss_per_sample = critics[0](b.state, means).squeeze(-1)-.3*critics[1](b.state, means).squeeze(-1)
        # Density extension of deterministic actors: fixed Normal std is explicit.
        logp = Normal(means, .1).log_prob(b.action).sum(-1)
        logb = Normal(torch.full_like(means, .5), .15).log_prob(b.action).sum(-1)
        weight = (args.regularization*(logp-logb)).clamp(0, 5).exp().detach()
        actor_loss = (weight*loss_per_sample).mean()
        update(oa, actor_loss, actors.parameters())
        rnd_loss = rnd.error(b.history).mean(); update(oe, rnd_loss, rnd.predictor.parameters())
        soft_update(ta, actors); soft_update(tq, critics)
    with torch.no_grad():
        action = actors(test.state, test.activity)
        metrics = rank_metrics((test.scores*action[:, None]).sum(-1), test)
        metrics.update(retention_q=critics[0](test.state, action).mean(), immediate_q=critics[1](test.state, action).mean(),
                       critic_loss=q_loss, actor_loss=actor_loss, rnd_error=rnd.error(test.history).mean(),
                       normalization_bce=normalization_loss, training_return_quantile=threshold, regularization_weight=weight.mean())
    return finish(PAPER, models, before, metrics, args, source)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--regularization", type=float, default=.1); launch(p, train)
