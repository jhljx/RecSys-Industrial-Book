"""§30.3.4 TSCAC: independent critics, auxiliary anchors and main-policy KL constraints."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence
from common import (
    Critic, STATE, TASKS, datasets, finish, frozen, launch, mlp, parser, rank_metrics,
    sample, soft_update, update, vector
)

PAPER = "cai2023two"


class GaussianPolicy(nn.Module):
    def __init__(self):
        super().__init__(); self.net = mlp(STATE, TASKS)

    def forward(self, s): return self.net(s).sigmoid()
    def distribution(self, s): return Normal(self(s), .1)


def geometric_log_density(auxiliary, state, action, dual):
    logp = torch.stack([p.distribution(state).log_prob(action).sum(-1) for p in auxiliary], -1)
    return (logp*(dual/dual.sum().clamp_min(1e-6))).sum(-1)


def similarity(a, b):
    return (-.5*(a-b).square()).exp().sum(-1)


def train(args):
    data, test, source = datasets(args)
    if args.kl_limit <= 0: raise ValueError("KL limit must be positive")
    main = GaussianPolicy()
    aux = nn.ModuleList([GaussianPolicy() for _ in range(TASKS-1)])
    values = nn.ModuleList([mlp(STATE, 1) for _ in range(TASKS)])
    qmain = Critic()
    auxiliary_q = nn.ModuleList([Critic() for _ in range(TASKS-1)])
    target_auxiliary_q = frozen(auxiliary_q)
    target_auxiliary = frozen(aux)
    tv, tq = frozen(values), frozen(qmain)
    models = [main, aux, values, qmain, auxiliary_q]; before = [vector(m) for m in models]
    om = torch.optim.Adam(main.parameters(), lr=.001)
    oa = [torch.optim.Adam(p.parameters(), lr=.001) for p in aux]
    ov = torch.optim.Adam(values.parameters(), lr=.001)
    oq = torch.optim.Adam(qmain.parameters(), lr=.001)
    oaq = torch.optim.Adam(auxiliary_q.parameters(), lr=.001)
    # Stage one optimizes each auxiliary objective independently.
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        with torch.no_grad():
            target = b.feedback + .95*(1-b.session_end[:, None])*torch.cat([v(b.next_state) for v in tv], -1)
            advantage = target-torch.cat([v(b.state) for v in values], -1)
            behavior_logp = Normal(torch.full_like(b.action, .5), .15).log_prob(b.action).sum(-1)
        value_loss = F.mse_loss(torch.cat([v(b.state) for v in values], -1), target)
        update(ov, value_loss, values.parameters())
        for k, policy in enumerate(aux):
            if args.actor_mode == "deterministic":
                with torch.no_grad():
                    qy = b.feedback[:, k+1]+.95*(1-b.session_end)*target_auxiliary_q[k](b.next_state, target_auxiliary[k](b.next_state)).squeeze(-1)
                qloss = F.mse_loss(auxiliary_q[k](b.state, b.action).squeeze(-1), qy)
                update(oaq, qloss, auxiliary_q[k].parameters())
                loss = -auxiliary_q[k](b.state, policy(b.state)).mean()
            else:
                logp = policy.distribution(b.state).log_prob(b.action).sum(-1)
                ratio = (logp.detach()-behavior_logp).clamp(-5, 3).exp()
                loss = -(ratio*advantage[:, k+1]*logp).mean()
            update(oa[k], loss, policy.parameters())
        soft_update(tv, values)
        soft_update(target_auxiliary_q, auxiliary_q); soft_update(target_auxiliary, aux)
    anchors = frozen(aux)
    dual = torch.ones(TASKS-1)
    # Stage two learns the main response while maintaining fixed auxiliary anchors.
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        with torch.no_grad():
            y = b.feedback[:, 0]+.95*(1-b.session_end)*tv[0](b.next_state).squeeze(-1)
            advantage = y-values[0](b.state).squeeze(-1)
            reference = geometric_log_density(anchors, b.state, b.action, dual)
            behavior = Normal(torch.full_like(b.action, .5), .15).log_prob(b.action).sum(-1)
            # The weighted likelihood is the analytic constrained-policy solution.
            importance = (reference-behavior+advantage/dual.sum()).clamp(-8, 4).exp()
            qtarget = b.feedback[:, 0]+.95*(1-b.session_end)*tq(b.next_state, main(b.next_state)).squeeze(-1)
        value_loss = F.mse_loss(values[0](b.state).squeeze(-1), y)
        update(ov, value_loss, values.parameters())
        qloss = F.mse_loss(qmain(b.state, b.action).squeeze(-1), qtarget)
        update(oq, qloss, qmain.parameters())
        distribution = main.distribution(b.state)
        kl = torch.stack([kl_divergence(distribution, policy.distribution(b.state)).sum(-1).mean() for policy in anchors])
        if args.actor_mode == "likelihood":
            actor_loss = -(importance*distribution.log_prob(b.action).sum(-1)).mean()+(dual*kl).sum()
        else:
            action = main(b.state)
            h = torch.stack([similarity(action, p(b.state)) for p in anchors], -1)
            actor_loss = -(torch.exp((dual*h.clamp_min(1e-6).log()).sum(-1))*qmain(b.state, action).squeeze(-1)).mean()
        update(om, actor_loss, main.parameters())
        with torch.no_grad(): dual = (dual+.01*(kl.detach()-args.kl_limit)).clamp(.01, 10)
        soft_update(tv, values); soft_update(tq, qmain)
    with torch.no_grad():
        action = main(test.state)
        metrics = rank_metrics((test.scores*action[:, None]).sum(-1), test)
        metrics.update(value_loss=value_loss, main_q_loss=qloss, actor_loss=actor_loss,
                       max_auxiliary_kl=kl.max(), kl_violation=(kl-args.kl_limit).clamp_min(0).max(), dual_mean=dual.mean())
    return finish(PAPER, models, before, metrics, args, source, actor_mode=args.actor_mode)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--kl-limit", type=float, default=.2)
    p.add_argument("--actor-mode", choices=["likelihood", "deterministic"], default="likelihood"); launch(p, train)
