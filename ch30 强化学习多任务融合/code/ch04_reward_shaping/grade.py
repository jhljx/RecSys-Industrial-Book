"""§30.5.2 GRADE: LambdaLoss pretraining, continuous Dirichlet GRPO and composite reward."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import torch
from torch import nn
from torch.distributions import Dirichlet, kl_divergence
from common import (
    STATE, TASKS, datasets, finish, frozen, lambda_loss, launch, mlp, ndcg, parser,
    rank_metrics, sample, update, vector
)

PAPER = "hong2026grade"


class DirichletPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([mlp(STATE, 16) for _ in range(3)])
        self.gates = nn.ModuleList([nn.Linear(STATE, 3) for _ in range(TASKS)])
        self.heads = nn.ModuleList([nn.Linear(16, 1) for _ in range(TASKS)])

    def forward(self, state):
        experts = torch.stack([expert(state) for expert in self.experts], -2)
        logits = torch.cat([head((gate(state).softmax(-1).unsqueeze(-1)*experts).sum(-2))
                            for head, gate in zip(self.heads, self.gates)], -1)
        mean = logits.softmax(-1)+1e-4
        return mean/mean.sum(-1, keepdim=True)

    def distribution(self, state, concentration): return Dirichlet(concentration*self(state))


def concentration_schedule(step, period=50000, low=5., high=15.):
    return low+(high-low)*.5*(1+math.cos(2*math.pi*(step%period)/period))


def format_gate(x, tau=.4):
    return torch.where(x < 0, torch.exp(x)-1,
                       torch.where(x <= tau, tau/math.pi*torch.sin(math.pi*x/tau), torch.exp(-x+tau)-1))


def composite_reward(actions, data):
    # [G,B,K] continuous actions score all [B,I,K] candidates.
    scores = torch.einsum("gbk,bik->gbi", actions, data.scores)
    posterior, prior = torch.zeros_like(scores[..., 0]), torch.zeros_like(scores[..., 0])
    for k in range(TASKS):
        relevance = data.scores[..., k] if k == 3 else data.labels[..., k]
        posterior += ndcg(scores, relevance[None].expand_as(scores), data.observed[..., k][None].expand_as(scores))/TASKS
        prior += ndcg(scores, data.scores[..., k][None].expand_as(scores))/TASKS
    opm = format_gate(actions[..., 2]-.5*actions[..., [0, 1, 3]].max(-1).values)
    cvr = format_gate(actions[..., 1]-.5*actions[..., [0, 3]].max(-1).values)
    format_reward = torch.where(posterior+prior>0, opm+cvr, 0.)
    return posterior+.3*prior+.05*format_reward


def group_advantages(reward):
    return (reward-reward.mean(0, keepdim=True))/reward.std(0, unbiased=False, keepdim=True).clamp_min(1e-8)


def train(args):
    data, test, source = datasets(args)
    if not 2 <= args.group_size <= 64 or args.period <= 0: raise ValueError("group size must be 2..64 and period positive")
    policy = DirichletPolicy(); before = [vector(policy)]
    optimizer = torch.optim.Adam(policy.parameters(), lr=.001)
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        scores = (policy(b.state)[:, None]*b.scores).sum(-1)
        pretrain_loss = sum(lambda_loss(scores, b.labels[..., k], b.observed[..., k]) for k in range(TASKS))
        update(optimizer, pretrain_loss, policy.parameters())
    reference = frozen(policy)
    for step in range(args.steps):
        b = sample(data, args.batch_size)
        concentration = concentration_schedule(step, args.period)
        with torch.no_grad():
            old_distribution = policy.distribution(b.state, concentration)
            actions = old_distribution.sample((args.group_size,))
            old_logp = old_distribution.log_prob(actions)
            rewards = composite_reward(actions, b)
            advantages = group_advantages(rewards)
        # Old density and sampled actions remain fixed across all four inner epochs.
        for _ in range(4):
            current = policy.distribution(b.state, concentration)
            ratio = (current.log_prob(actions)-old_logp).clamp(-10, 10).exp()
            surrogate = torch.minimum(ratio*advantages, ratio.clamp(.8, 1.2)*advantages).mean()
            kl = kl_divergence(current, reference.distribution(b.state, concentration)).mean()
            loss = -surrogate+.05*kl
            update(optimizer, loss, policy.parameters())
    with torch.no_grad():
        scores = (policy(test.state)[:, None]*test.scores).sum(-1)
        metrics = rank_metrics(scores, test)
        metrics.update(lambda_loss=pretrain_loss, grpo_loss=loss, reference_kl=kl,
                       composite_reward=rewards.mean(), advantage_std=advantages.std(unbiased=False),
                       simplex_error=(actions.sum(-1)-1).abs().max(), concentration=concentration)
    return finish(PAPER, [policy], before, metrics, args, source, distribution="continuous Dirichlet", concentration_period=args.period)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--group-size", type=int, default=8); p.add_argument("--period", type=int, default=50000); launch(p, train)
