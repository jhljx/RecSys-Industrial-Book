"""[MOCK] Hierarchical Reinforcement Learning for Integrated Recommendation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(channel=net(D, 4), item=net(D + 4, 4), ctr=net(D, N))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    c, lp = choose(m["channel"](u))
    local = m["item"](t.cat([u, F.one_hot(c, 4).float()], 1))
    pos, logp = choose(local)
    act = c * 4 + pos
    relevance = s[ix, act]
    diversity = 1 - (items[act] * h[:, -1]).sum(1)
    novelty = 1 - (h * items[act, None]).sum(2).amax(1)
    high = -(lp * (relevance > 0.28).float()).mean()
    low = -(logp * (relevance + 0.2 * diversity + 0.2 * novelty)).mean()
    ctr = F.binary_cross_entropy_with_logits(m["ctr"](u)[ix, a], y)
    behavior = (
        F.cross_entropy(m["channel"](u), a // 4)
        + F.cross_entropy(local, a % 4, reduction="none").mul(c == a // 4).mean()
    )
    return high + low + ctr + 0.1 * behavior, act


if __name__ == "__main__":
    run("xie2021hierarchical", build, step)
