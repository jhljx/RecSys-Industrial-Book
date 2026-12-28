"""§30.3.1 BatchRL-MTF: CVAE + bounded perturbation + clipped twin Q."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from common import (
    Critic, MultiTaskExperts, STATE, TASKS, candidate_features, datasets, finish,
    frozen, launch, mlp, parser, rank_metrics, sample, soft_update, update, vector
)

PAPER = "zhang2022multi"


class ConditionalVAE(nn.Module):
    def __init__(self, latent=8):
        super().__init__(); self.latent = latent
        self.encoder = mlp(STATE+TASKS, 2*latent)
        self.decoder = mlp(STATE+latent, TASKS)

    def decode(self, s, z=None):
        if z is None: z = torch.randn(len(s), self.latent).clamp(-.5, .5)
        return self.decoder(torch.cat((s, z), -1)).sigmoid()

    def loss(self, s, a):
        mu, logvar = self.encoder(torch.cat((s, a), -1)).chunk(2, -1)
        logvar = logvar.clamp(-8, 4)
        z = mu + torch.randn_like(mu)*(logvar*.5).exp()
        reconstruction = F.mse_loss(self.decode(s, z), a)
        kl = -.5*(1+logvar-mu.square()-logvar.exp()).mean()
        return reconstruction+.5*kl


class Perturbation(nn.Module):
    def __init__(self, rho=.05):
        super().__init__(); self.rho = rho; self.net = mlp(STATE+TASKS, TASKS)

    def forward(self, s, a):
        return (a + self.rho*self.net(torch.cat((s, a), -1)).tanh()).clamp(.001, .999)


def candidate_actions(vae, perturb, s, count=10):
    repeated = s[:, None].expand(-1, count, -1).reshape(-1, STATE)
    actions = perturb(repeated, vae.decode(repeated)).reshape(len(s), count, TASKS)
    return repeated, actions


def choose(vae, perturb, critics, s, count=10):
    repeated, actions = candidate_actions(vae, perturb, s, count)
    values = torch.minimum(*(q(repeated, actions.reshape(-1, TASKS)) for q in critics)).reshape(len(s), count)
    selected = values.argmax(-1)
    return actions[torch.arange(len(s)), selected], values.max(-1).values


def mixed_exploration(policy, fraction=.5):
    split = int(len(policy)*fraction)
    random = (.5+torch.randn_like(policy[:split])*.1).clamp(.001, .999)
    noisy = (policy[split:]+torch.randn_like(policy[split:])*.1).clamp(.001, .999)
    return torch.cat((random, noisy)), split


def train(args):
    data, test, source = datasets(args)
    if not 0 < args.rho <= .2: raise ValueError("rho must be in (0,.2]")
    vae, perturb = ConditionalVAE(), Perturbation(args.rho)
    critics = nn.ModuleList([Critic(), Critic()])
    tv, tp, tq = frozen(vae), frozen(perturb), frozen(critics)
    base = MultiTaskExperts(ple=True)
    models = [vae, perturb, critics, base]; before = [vector(m) for m in models]
    ov = torch.optim.Adam(vae.parameters(), lr=.001)
    op = torch.optim.Adam(perturb.parameters(), lr=.001)
    oq = torch.optim.Adam(critics.parameters(), lr=.001)
    ob = torch.optim.Adam(base.parameters(), lr=.001)
    for _ in range(args.steps):
        b = sample(data, args.batch_size)
        prediction = base(candidate_features(b))
        base_loss = (F.binary_cross_entropy(prediction, b.labels, reduction="none")*b.observed).sum()/b.observed.sum().clamp_min(1)
        update(ob, base_loss, base.parameters())
        vae_loss = vae.loss(b.state, b.action); update(ov, vae_loss, vae.parameters())
        with torch.no_grad():
            _, next_value = choose(tv, tp, tq, b.next_state)
            target = b.feedback @ torch.tensor([1., .5, .2, .2]) + .95*(1-b.done)*next_value
        q_loss = sum(F.mse_loss(q(b.state, b.action).squeeze(-1), target) for q in critics)
        update(oq, q_loss, critics.parameters())
        with torch.no_grad(): generated = vae.decode(b.state)
        actor_loss = -critics[0](b.state, perturb(b.state, generated)).mean()
        update(op, actor_loss, perturb.parameters())
        for target_net, net in [(tv, vae), (tp, perturb), (tq, critics)]: soft_update(target_net, net)
    with torch.no_grad():
        action, q = choose(vae, perturb, critics, test.state)
        scores = (torch.log(test.scores+.01)*action[:, None]).sum(-1)
        metrics = rank_metrics(scores, test)
        metrics.update(vae_loss=float(vae_loss), critic_loss=float(q_loss), actor_loss=float(actor_loss),
                       ple_bce=float(base_loss), mean_q=float(q.mean()))
        exploration, split = mixed_exploration(action)
        metrics["exploration_mean_shift"] = float((exploration-action).abs().mean())
    return finish(PAPER, models, before, metrics, args, source, exploration_groups=[split, len(action)-split])


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--rho", type=float, default=.05); launch(p, train)
