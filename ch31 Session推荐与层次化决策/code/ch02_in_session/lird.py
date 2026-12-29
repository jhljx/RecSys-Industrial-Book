"""[MOCK] Deep Reinforcement Learning for List-wise Recommendations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(actor=net(D, 4 * D), critic=net(5 * D, 1))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def policy(model, x):
        weights = model["actor"](x).view(B, 4, D)
        used = t.zeros(B, N, dtype=t.bool)
        out = []
        for w in weights.unbind(1):
            logits = (w @ items.T).masked_fill(used.clone(), -1e6)
            idx = logits.argmax(1)
            used[ix, idx] = True
            soft = logits.softmax(1) @ items
            out.append(items[idx] + soft - soft.detach())
        return t.cat(out, 1)

    def q(model, x, l):
        return model["critic"](t.cat([x, l], 1)).flatten()

    pred = policy(m, u)
    reward = (s.gather(1, L) * (0.8 ** t.arange(4))).sum(1)
    target = reward + g * q(z, v, policy(z, v))
    return F.mse_loss(q(m, u, items[L].flatten(1)), target) - 0.1 * q(
        m, u, pred
    ).mean(), (pred[:, :D] @ items.T).argmax(1)


if __name__ == "__main__":
    run("zhao2017deep", build, step)
