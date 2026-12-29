"""[MOCK] Deep Reinforcement Learning for Page-wise Recommendations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        history=nn.GRU(D, D, batch_first=True),
        cnn=nn.Conv2d(D, D, 2),
        advance=nn.GRUCell(D, D),
        decoder=nn.ConvTranspose2d(D, D, 2),
        critic=net(2 * D, 1),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def page(model, l):
        return model["cnn"](l.transpose(1, 2).reshape(B, D, 2, 2)).flatten(1)

    def decode(model, x):
        return model["decoder"](x[:, :, None, None]).flatten(2).transpose(1, 2)

    def q(model, x, l):
        return model["critic"](t.cat([x, page(model, l)], 1)).flatten()

    x = m["history"](h)[1][0] + u
    proposed = decode(m, x)
    nxt = z["advance"](page(z, items[L] * s.gather(1, L)[:, :, None]), x.detach())
    target = r + g * q(z, nxt, decode(z, nxt))
    loss = (
        F.mse_loss(q(m, x, items[L]), target)
        - 0.1 * q(m, x, proposed).mean()
        + F.mse_loss(proposed, items[L])
    )
    return loss, (proposed[:, 0] @ items.T).argmax(1)


if __name__ == "__main__":
    run("zhao2018deep", build, step)
