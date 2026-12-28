"""§30.4.2 PAPERec: list-conditioned objective weights and real gradient-norm rewards."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from common import (
    FEATURE, ITEMS, STATE, datasets, finish, frozen, launch, mlp, parser, rank_metrics, sample,
    soft_update, update, vector
)

PAPER = "xie2021personalized"


class ListEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.interaction = nn.MultiheadAttention(FEATURE, 2, batch_first=True)
        self.behavior = nn.MultiheadAttention(FEATURE, 2, batch_first=True)
        self.gru = nn.GRU(2*FEATURE+2, 16, batch_first=True)
        self.initial = mlp(STATE+FEATURE, 16)

    def forward(self, data, prefix, weights):
        initial = self.initial(torch.cat((data.state, data.history.mean(1)), -1))
        if prefix.shape[1] == 0: return initial
        user = data.state[:, None]
        # A single key would make attention weights identically one and ignore
        # each prefix query. Include prefix items as context keys/values.
        context = torch.cat((user, prefix), 1)
        interaction, _ = self.interaction(prefix, context, context)
        history, _ = self.behavior(data.history, data.history, data.history)
        behavior = history.mean(1)[:, None].expand(-1, len(prefix[0]), -1)
        features = torch.cat((interaction, weights, behavior), -1)
        _, hidden = self.gru(features, initial.unsqueeze(0))
        return hidden[-1]


class PActor(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = ListEncoder(); self.head = nn.Linear(16+FEATURE, 2)

    def forward(self, data, prefix, weights, current):
        return F.relu(self.head(torch.cat((self.encoder(data, prefix, weights), current), -1))).softmax(-1)


class PCritic(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = ListEncoder(); self.head = mlp(16+FEATURE+2, 1)

    def forward(self, data, prefix, weights, current, action):
        # A signed output is necessary for the nonpositive gradient-norm reward.
        return self.head(torch.cat((self.encoder(data, prefix, weights), current, action), -1)).squeeze(-1)


class ObjectiveValues(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = ListEncoder(); self.heads = nn.ModuleList([mlp(16+FEATURE, 1) for _ in range(2)])

    def forward(self, data, prefix, weights, current):
        x = torch.cat((self.encoder(data, prefix, weights), current), -1)
        return torch.cat([F.softplus(head(x)) for head in self.heads], -1)


def gradient_reward(losses, parameters, weights):
    """Per-request gradients of the two TD losses wrt shared encoder parameters.

    These are computed from the current objective models, not analytic toy
    quadratics. Stop gradients through reward construction for the actor update.
    """
    parameters = list(parameters)
    rewards = []
    for row in range(len(losses)):
        gradients = []
        for task in range(2):
            values = torch.autograd.grad(losses[row, task], parameters, retain_graph=True, allow_unused=True)
            gradients.append(torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten() for g, p in zip(values, parameters)]))
        combined = (torch.stack(gradients)*weights[row, :, None].detach()).sum(0)
        rewards.append(-combined.square().sum().detach())
    return torch.stack(rewards)


def prefix_weights(actor, data, prefix):
    weights = torch.empty(len(data), 0, 2)
    for t in range(prefix.shape[1]):
        action = actor(data, prefix[:, :t], weights, prefix[:, t])
        weights = torch.cat((weights, action[:, None]), 1)
    return weights.detach()


@torch.no_grad()
def recommend(actor, values, data, length=5):
    available = torch.ones(len(data), ITEMS, dtype=torch.bool)
    prefix, weights = torch.empty(len(data), 0, FEATURE), torch.empty(len(data), 0, 2)
    selected = []
    for _ in range(length):
        predictions, actions = [], []
        for i in range(ITEMS):
            a = actor(data, prefix, weights, data.items[:, i]); actions.append(a)
            predictions.append((values(data, prefix, weights, data.items[:, i])*a).sum(-1))
        score = torch.stack(predictions, -1).masked_fill(~available, -torch.inf)
        chosen = score.argmax(-1); selected.append(chosen)
        a = torch.stack(actions, 1)[torch.arange(len(data)), chosen]
        prefix = torch.cat((prefix, data.items[torch.arange(len(data)), chosen][:, None]), 1)
        weights = torch.cat((weights, a[:, None]), 1)
        available[torch.arange(len(data)), chosen] = False
    return torch.stack(selected, -1), weights


def train(args):
    data, test, source = datasets(args)
    if not 2 <= args.list_length <= ITEMS: raise ValueError("list length must be 2..12")
    # Objective TD losses require known slate feedback, not unexposed negatives.
    exposed = data.observed[..., [0, 2]].bool().all(-1)
    if (exposed.sum(-1) < args.list_length).any():
        raise ValueError("PAPERec requires an observed slate at least as long as list length")
    order = exposed.long().argsort(dim=-1, descending=True, stable=True)
    for name in ["items", "scores", "labels", "observed"]:
        values = getattr(data, name)
        setattr(data, name, values.gather(1, order[..., None].expand_as(values)))
    actor, critic, objectives = PActor(), PCritic(), ObjectiveValues()
    ta, tq, to = frozen(actor), frozen(critic), frozen(objectives)
    models = [actor, critic, objectives]; before = [vector(m) for m in models]
    oa, oq, oo = [torch.optim.Adam(m.parameters(), lr=.001) for m in models]
    for _ in range(args.steps):
        b = sample(data, min(args.batch_size, 8))
        position = int(torch.randint(0, args.list_length, (1,)))
        prefix = b.items[:, :position]; weights = prefix_weights(actor, b, prefix)
        current = b.items[:, position]
        with torch.no_grad():
            action = actor(b, prefix, weights, current)
            next_prefix = b.items[:, :position+1]
            next_weights = torch.cat((weights, action[:, None]), 1)
            nxt = b.items[:, min(position+1, ITEMS-1)]
            terminal = float(position+1 >= args.list_length)
            objective_target = b.labels[:, position, [0, 2]] + .9*(1-terminal)*to(b, next_prefix, next_weights, nxt)
        losses = (objectives(b, prefix, weights, current)-objective_target).square()*b.observed[:, position, [0, 2]]
        model_loss = (action*losses).sum(-1).mean()
        update(oo, model_loss, objectives.parameters())
        # Alternate: refresh objective gradients after their parameter update.
        refreshed = (objectives(b, prefix, weights, current)-objective_target).square()
        reward = gradient_reward(refreshed, objectives.encoder.parameters(), action)
        with torch.no_grad():
            next_action = ta(b, next_prefix, next_weights, nxt)
            target = reward + .9*(1-terminal)*tq(b, next_prefix, next_weights, nxt, next_action)
        critic_loss = F.mse_loss(critic(b, prefix, weights, current, action), target)
        update(oq, critic_loss, critic.parameters())
        actor_loss = -critic(b, prefix, weights, current, actor(b, prefix, weights, current)).mean()
        update(oa, actor_loss, actor.parameters())
        for target_net, model in [(ta, actor), (tq, critic), (to, objectives)]: soft_update(target_net, model)
    with torch.no_grad():
        selection, actions = recommend(actor, objectives, test, args.list_length)
        # Full-candidate diagnostic score induced by sequential selected positions.
        score = torch.zeros(len(test), ITEMS)
        score.scatter_(1, selection, torch.arange(args.list_length, 0, -1).float().expand(len(test), -1))
        metrics = rank_metrics(score, test)
        metrics.update(model_td_loss=model_loss, pareto_critic_loss=critic_loss, actor_loss=actor_loss,
                       gradient_reward=reward.mean(), simplex_error=(actions.sum(-1)-1).abs().max())
    return finish(PAPER, models, before, metrics, args, source)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--list-length", type=int, default=5); launch(p, train)
