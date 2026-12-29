"""[MOCK] Scalable Deep Q-Learning for Session-Based Slate Recommendation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(actor=net(D, D), choice=net(D, N), q=net(D, N))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def search(model, x):
        pool = (model["actor"](x) @ items.T).topk(6).indices
        pairs = pool[:, t.combinations(t.arange(6), 2)]
        p = model["choice"](x).exp()[ix[:, None, None], pairs]
        scores = (p * model["q"](x)[ix[:, None, None], pairs]).sum(2) / (1 + p.sum(2))
        return scores.amax(1), pairs[ix, scores.argmax(1)]

    value, pair = search(m, u)
    actor = F.mse_loss(m["actor"](u), items[pair].mean(1))
    td = F.mse_loss(m["q"](u)[ix, a], r + g * search(z, v)[0])
    return td + actor + F.cross_entropy(m["choice"](u), a), pair[:, 0]


if __name__ == "__main__":
    run("singha2023scalable", build, step)
