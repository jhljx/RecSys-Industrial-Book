"""[MOCK] Recommendations with Negative Feedback via Pairwise Deep Reinforcement Learning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        pos=nn.GRU(D, D, batch_first=True),
        neg=nn.GRU(D, D, batch_first=True),
        q=net(2 * D, N),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    good = (h * u[:, None]).sum(-1) > 0

    def values(model, positive, negative):
        return model["q"](
            t.cat(
                [
                    model[k](x)[1][0]
                    for k, x in zip(["pos", "neg"], [positive, negative])
                ],
                1,
            )
        )

    p = h * good[..., None]
    n = h * (~good)[..., None]
    q = values(m, p, n)
    recent = items[a, None]
    nxt = values(
        z,
        t.where(y[:, None, None].bool(), t.cat([p[:, 1:], recent], 1), p),
        t.where(y[:, None, None].bool(), n, t.cat([n[:, 1:], recent], 1)),
    )
    competitor = (
        (items[a] @ items.T).masked_fill((s > 0.28) == y[:, None].bool(), -2)
    ).argmax(1)
    valid = (s[ix, competitor] > 0.28) != y.bool()
    gap = q[ix, a] - q[ix, competitor]
    return F.mse_loss(q[ix, a], r + g * nxt.amax(1)) - 0.01 * (
        gap.square() * valid
    ).mean(), q.argmax(1)


if __name__ == "__main__":
    run("zhao2018recommendations", build, step)
