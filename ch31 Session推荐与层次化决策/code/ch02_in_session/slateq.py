"""[MOCK] SlateQ: A Tractable Decomposition for Reinforcement Learning with Recommendation Sets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(q=net(D, N), choice=net(D, N))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    pairs = t.combinations(t.arange(N), 2)

    def best(model, x):
        w = model["choice"](x).clamp(-8, 8).exp()[:, pairs]
        value = (w * model["q"](x)[:, pairs]).sum(2) / (1 + w.sum(2))
        return value.max(1)

    logits = m["choice"](u).gather(1, L[:, :2])
    label = t.where(y.bool(), 0, 2)
    ce = F.cross_entropy(F.pad(logits, (0, 1)), label)
    td = (m["q"](u)[ix, a] - r - g * best(z, v).values).square()
    return ce + (td * y).mean(), pairs[best(m, u).indices, 0]


if __name__ == "__main__":
    run("ie2019slateq", build, step)
