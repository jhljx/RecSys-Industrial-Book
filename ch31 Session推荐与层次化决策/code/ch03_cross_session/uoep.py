"""[MOCK] Reinforcing Long-Term Performance in Recommender Systems with User-Oriented Exploration Policy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        phi=net(D, D),
        enc=net(D, D),
        actors=nn.ModuleList([net(D, N) for _ in range(3)]),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def decide(model, x, q):
        choices = t.stack([actor(x).argmax(1) for actor in model["actors"]], 1)
        best = q.mean(1).gather(1, choices).argmax(1)
        return choices[ix, best]

    q, tau = quantiles(m, u)
    nxt, _ = quantiles(z, v)
    target = r[:, None] + g[:, None] * nxt[ix, :, decide(z, v, nxt)]
    loss = regression(q[ix, :, a], target, tau)
    pop = []
    for actor, alpha in zip(m["actors"], [0.2, 0.6, 1.0]):
        mask = (tau <= 1 - progress * (1 - alpha)).float()
        value = (q.detach() * mask).sum(1) / mask.sum(1).clamp_min(1)
        p = actor(u).softmax(1)
        pop.append(p.mean(0))
        loss = loss - (value * p).sum(1).mean() + 0.1 * F.cross_entropy(actor(u), a)
    emb = t.stack(pop)
    kernel = (-100 * t.cdist(emb, emb).square()).exp()
    return loss - 0.01 * t.logdet(kernel + 0.01 * t.eye(3)), decide(m, u, q)


if __name__ == "__main__":
    run("zhang2024reinforcing", build, step)
