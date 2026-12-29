"""[MOCK] Hierarchical Reinforcement Learning for Modeling User Novelty-Seeking Intent in Recommender Systems."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(high=net(D, 3), low=net(D + 3, N), baseline=net(D, 1))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    intent, lp = choose(m["high"](u))
    state = u
    seq = []
    loss = 0
    for i in range(4):
        logits = m["low"](t.cat([state, F.one_hot(intent, 3).float()], 1))
        if seq:
            logits = logits.scatter(1, t.stack(seq, 1), -1e6)
        act, logp = choose(logits)
        novelty = 1 - (h * items[act, None]).sum(2).amax(1)
        loss = loss - (logp * (s[ix, act] + 0.25 * intent * novelty)).mean()
        state = F.normalize(state + items[act])
        seq.append(act)
    ids = t.stack(seq, 1)
    reward = s.gather(1, ids).mean(1) + 0.2 * t.cdist(items[ids], items[ids]).mean(
        (1, 2)
    )
    b = m["baseline"](u).flatten()
    return loss + F.mse_loss(b, reward) - (lp * (reward - b.detach())).mean(), ids[:, 0]


if __name__ == "__main__":
    run("li2023hierarchical", build, step)
