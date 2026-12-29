"""[MOCK] Batch-Constrained Distributional Reinforcement Learning for Session-based Recommendation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(behavior=net(D, N), phi=net(D, D), enc=net(D, D))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def select(x):
        p = m["behavior"](x).softmax(1)
        values = quantiles(m, x)[0].mean(1)
        return values.masked_fill(p < 0.4 * p.amax(1, keepdim=True), -t.inf).argmax(1)

    q, tau = quantiles(m, u)
    target = quantiles(z, v)[0][ix, :, select(v)]
    return F.cross_entropy(m["behavior"](u), a) + regression(
        q[ix, :, a], r[:, None] + g[:, None] * target, tau
    ), select(u)


if __name__ == "__main__":
    run("garg2020batch", build, step)
