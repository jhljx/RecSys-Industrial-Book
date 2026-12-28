"""§30.6.1 UNEX-RL: forward CIC reconstruction, global critic, SG and training-only CQR."""
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import (
    ITEMS, STATE, TASKS, datasets, finish, frozen, launch, load_extra, mlp, parser,
    rank_metrics, soft_update, update, vector
)

PAPER = "zhang2024unex"


class Cascade(nn.Module):
    def __init__(self, stages=3):
        super().__init__(); self.stages = stages
        self.dimensions = [STATE+TASKS+i*2*TASKS for i in range(stages)]
        self.actors = nn.ModuleList([mlp(dim, TASKS) for dim in self.dimensions])

    def forward(self, state, scores, logged_actions=None, active=None, stop_gradient=False):
        """Only root state/candidates are input. Downstream observations are rebuilt.

        Top-k membership is hard and piecewise constant. Continuous paths through
        previous actions/observations remain differentiable; no fake derivative
        through the discrete index selection is introduced.
        """
        candidates = torch.arange(scores.shape[1]).expand(len(state), -1)
        observations, actions = [], []
        previous, previous_action = None, None
        for stage, actor in enumerate(self.actors):
            current_scores = scores.gather(1, candidates[..., None].expand(-1, -1, TASKS))
            new_information = current_scores.mean(1)
            observation = torch.cat((state, new_information), -1) if stage == 0 else torch.cat((previous, previous_action, new_information), -1)
            if active is not None and stage > active and stop_gradient:
                observation = observation.detach()
            action = actor(observation).sigmoid() if logged_actions is None else logged_actions[:, stage]
            if active is not None and stage != active:
                # Other policies' parameters stay fixed; with full CIC their outputs
                # can still carry derivatives with respect to upstream observations.
                if stage > active and stop_gradient: action = action.detach()
            fused = (current_scores*action[:, None]).sum(-1)
            keep = max(1, current_scores.shape[1]*2//3)
            indices = fused.argsort(-1, descending=True)[:, :keep]
            candidates = candidates.gather(1, indices)
            observations.append(observation); actions.append(action)
            previous, previous_action = observation, action
        return observations, torch.stack(actions, 1), candidates

    @staticmethod
    def critic_input(observations, actions):
        return torch.cat((*observations, actions.flatten(1)), -1)


class GlobalCritic(nn.Module):
    def __init__(self, cascade):
        super().__init__(); self.net = mlp(sum(cascade.dimensions)+cascade.stages*TASKS, 1)

    def forward(self, observations, actions):
        return self.net(Cascade.critic_input(observations, actions)).squeeze(-1)


class CategoryQuantiles:
    def __init__(self, reward, category):
        self.global_values = reward.sort().values.detach()
        self.groups = {int(k): reward[category==k].sort().values.detach() for k in category.unique()}

    def transform(self, reward, category):
        values = torch.empty_like(reward)
        for k in category.unique():
            group = self.groups.get(int(k), self.global_values)
            mask = category == k
            # Midrank empirical CDF treats ties symmetrically, fitted on train only.
            left = torch.searchsorted(group, reward[mask].contiguous(), right=False)
            right = torch.searchsorted(group, reward[mask].contiguous(), right=True)
            values[mask] = (left+right).float()/(2*len(group))
        return values


def train(args):
    data, test, source = datasets(args)
    if not 2 <= args.stages <= 4: raise ValueError("stages must be 2..4")
    cascade = Cascade(args.stages); critic = GlobalCritic(cascade)
    tc, tq = frozen(cascade), frozen(critic)
    models = [cascade, critic]; before = [vector(m) for m in models]
    oa = [torch.optim.Adam(a.parameters(), lr=.001) for a in cascade.actors]
    oq = torch.optim.Adam(critic.parameters(), lr=.001)
    if args.data:
        with np.load(args.data, allow_pickle=False) as z:
            if not {"stage_actions", "stage_reward", "cqr_category"} <= set(z.files): raise ValueError("UNEX-RL needs stage_actions, stage_reward and cqr_category in real NPZ")
            logged = torch.as_tensor(z["stage_actions"][:len(data)]).float()
            raw_reward = torch.as_tensor(z["stage_reward"][:len(data)]).float()
            category_values = torch.as_tensor(z["cqr_category"][:len(data)])
            if not torch.isfinite(category_values).all() or not (category_values == category_values.round()).all():
                raise ValueError("CQR categories must be finite integers")
            category = category_values.long()
        if logged.shape != (len(data), args.stages, TASKS) or raw_reward.shape != (len(data),) or not torch.isfinite(logged).all() or not torch.isfinite(raw_reward).all():
            raise ValueError("invalid logged stage action/reward shapes or values")
        if category.shape != (len(data),) or (category < 0).any(): raise ValueError("invalid CQR categories")
        if not ((logged > 0) & (logged < 1)).all(): raise ValueError("stage actions must be in (0,1)")
        next_scores = load_extra(args.data, "next_scores", len(data), (ITEMS, TASKS))
        if not ((next_scores >= 0) & (next_scores <= 1)).all(): raise ValueError("next scores must be in [0,1]")
    else:
        logged = (.5+.15*torch.randn(len(data), args.stages, TASKS)).clamp(.01, .99)
        with torch.no_grad():
            _, _, chosen = cascade(data.state, data.scores, logged)
            raw_reward = data.labels.gather(1, chosen[..., None].expand(-1, -1, TASKS)).sum(-1).mean(-1)
        category = data.activity*2+(data.state[:, 2]>0).long()  # [MOCK] category proxy
        next_scores = torch.roll(data.scores, -1, 0)
    quantiles = CategoryQuantiles(raw_reward, category)
    rewards = quantiles.transform(raw_reward, category)
    for _ in range(args.steps):
        indices = torch.randint(len(data), (min(args.batch_size, len(data)),)); b = data.take(indices)
        with torch.no_grad():
            next_observation, next_actions, _ = tc(b.next_state, next_scores[indices])
            y = rewards[indices]+.9*(1-b.session_end)*tq(next_observation, next_actions)
            historical_observations, historical_actions, _ = cascade(b.state, b.scores, logged[indices])
        critic_loss = F.mse_loss(critic(historical_observations, historical_actions), y)
        update(oq, critic_loss, critic.parameters())
        for stage, optimizer in enumerate(oa):
            # Fix other policies' weights, retaining full differentiable CIC inputs.
            for j, actor in enumerate(cascade.actors):
                for p in actor.parameters(): p.requires_grad_(j==stage)
            observations, actions, _ = cascade(b.state, b.scores, active=stage, stop_gradient=args.stop_gradient)
            actor_loss = -critic(observations, actions).mean()
            update(optimizer, actor_loss, cascade.actors[stage].parameters())
        for p in cascade.parameters(): p.requires_grad_(True)
        soft_update(tc, cascade); soft_update(tq, critic)
    with torch.no_grad():
        observations, actions, chosen = cascade(test.state, test.scores)
        final_scores = torch.full((len(test), ITEMS), -1.)
        final_scores.scatter_(1, chosen, torch.arange(chosen.shape[1], 0, -1).float().expand(len(test), -1))
        metrics = rank_metrics(final_scores, test)
        metrics.update(critic_loss=critic_loss, actor_loss=actor_loss, global_q=critic(observations, actions).mean(),
                       raw_reward_std=raw_reward.std(unbiased=False), cqr_reward_std=rewards.std(unbiased=False), final_candidates=chosen.shape[1])
    return finish(PAPER, models, before, metrics, args, source, stop_gradient=args.stop_gradient)


if __name__ == "__main__":
    p = parser(__doc__); p.add_argument("--stages", type=int, default=3); p.add_argument("--stop-gradient", action="store_true"); launch(p, train)
