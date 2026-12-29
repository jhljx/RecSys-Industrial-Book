"""[MOCK] Generative Slate Recommendation with Reinforcement Learning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        encoder=net(4 * D + 4, 2 * D),
        decoder=net(D, 4 * N + 4),
        actor=net(D, D),
        critic=net(2 * D, 1),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    clicks = (s.gather(1, L) > 0.28).float()
    mu, lv = m["encoder"](t.cat([items[L].flatten(1), clicks], 1)).chunk(2, 1)
    latent = mu + t.randn_like(mu) * (0.5 * lv).exp()
    out = m["decoder"](latent)
    vae = (
        F.cross_entropy(out[:, : 4 * N].reshape(-1, N), L.flatten())
        + F.binary_cross_entropy_with_logits(out[:, -4:], clicks)
        + 0.01 * (mu.square() + lv.exp() - lv - 1).mean()
    )

    def q(model, x, code):
        return model["critic"](t.cat([x, code], 1)).flatten()

    proposal = m["actor"](u)
    td = F.mse_loss(q(m, u, mu.detach()), r + g * q(z, v, z["actor"](v)))
    policy = td - 0.1 * q(m, u, proposal).mean()
    return vae if progress < 0.5 else policy, m["decoder"](proposal)[:, :N].argmax(1)


if __name__ == "__main__":
    run("deffayet2023generative", build, step)
