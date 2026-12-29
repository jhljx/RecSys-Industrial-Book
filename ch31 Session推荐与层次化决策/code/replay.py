"""[MOCK] Fixed offline replay; train and test users use separate seeds."""

import argparse
import json
from copy import deepcopy
import torch as t
from torch import nn
from torch.nn import functional as F

D, N, B = 8, 16, 32
ix = t.arange(B)
items = F.normalize(t.randn(N, D, generator=t.Generator().manual_seed(31)))


def net(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, outputs))


def log(seed):
    g = t.Generator().manual_seed(seed)
    u = F.normalize(t.randn(B, D, generator=g))
    score = u @ items.T
    # Perturb preferences to form a logged, ordered slate without replacement.
    slate = (score + 0.5 * t.randn(B, N, generator=g)).topk(4).indices
    a = slate[:, 0]
    y = (score[ix, a] > 0.28).float()
    r = 2 * y - 1
    next_state = F.normalize(u + 0.3 * r[:, None] * items[a])
    discount = 0.9 * (t.rand(B, generator=g) > 0.25).float()
    hist = (score + 0.9 * t.randn(B, N, generator=g)).topk(6).indices
    return u, score, slate, a, y, r, next_state, discount, items[hist]


def quantiles(model, state):
    tau = t.rand(B, 12, 1)
    phi = model["phi"](t.cos(t.pi * t.arange(D) * tau))
    return (phi * model["enc"](state)[:, None]) @ items.T, tau


def regression(q, target, tau):
    error = target[:, None, :] - q[:, :, None]
    return (
        (tau - (error.detach() < 0).float()).abs()
        * F.smooth_l1_loss(error, t.zeros_like(error), reduction="none")
    ).mean()


def choose(logits):
    dist = t.distributions.Categorical(logits=logits)
    action = dist.sample() if t.is_grad_enabled() else logits.argmax(-1)
    return action, dist.log_prob(action)


def run(key, build, step):
    global items
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    t.set_num_threads(1)
    t.manual_seed(31)

    m = nn.ModuleDict(build())
    target = deepcopy(m).requires_grad_(False)
    opt = t.optim.Adam(m.parameters(), lr=0.003)

    def vector():
        return nn.utils.parameters_to_vector(m.parameters()).detach().clone()

    before = vector()
    for i in range(args.steps):
        batch = log(100 + i % 8)
        loss, _ = step(m, target, *batch, i / args.steps)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5)
        opt.step()
        with t.no_grad():
            for p, q in zip(target.parameters(), m.parameters()):
                p.lerp_(q, 0.1)
    m.eval()
    with t.no_grad():
        loss, pick = step(m, target, *log(500), 1.0)
        assert pick.shape == (B,) and ((pick >= 0) & (pick < N)).all()
        utility = log(500)[1][ix, pick].mean()
    print(
        json.dumps(
            dict(
                status="ok",
                paper=key,
                metrics=dict(test_loss=loss.item(), first_item_affinity=utility.item()),
                training=dict(
                    steps=args.steps, parameter_delta=(vector() - before).norm().item()
                ),
            ),
            allow_nan=False,
        )
    )
