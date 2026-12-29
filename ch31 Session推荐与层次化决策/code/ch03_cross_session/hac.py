"""[MOCK] Exploration and Regularization of the Latent Action Space in Recommendation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        attention=nn.MultiheadAttention(D, 2, batch_first=True),
        actor=net(D, D),
        inverse=net(D, D),
        critic=net(2 * D, 1),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    x = u + m["attention"](h, h, h)[0][:, -1]

    def q(model, x, b):
        return model["critic"](t.cat([x, b], 1)).flatten()

    code = m["actor"](x)
    noisy = code + 0.1 * t.randn_like(code) if m.training else code
    logits = noisy @ items.T
    proposed = logits.topk(4).indices
    inverse = m["inverse"](items[L].mean(1))
    td = F.mse_loss(
        q(m, x, inverse),
        r
        + g
        * q(
            z, v, z["inverse"](items[(z["actor"](v) @ items.T).topk(4).indices].mean(1))
        ),
    )
    align = F.mse_loss(code, m["inverse"](items[proposed].mean(1)))
    sup = F.binary_cross_entropy_with_logits(
        logits.gather(1, L), (s.gather(1, L) > 0.28).float()
    )
    return td + align + sup - 0.1 * q(m, x, code).mean(), proposed[:, 0]


if __name__ == "__main__":
    run("liu2023exploration", build, step)
