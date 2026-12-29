"""[MOCK] HiFI: Hierarchical Fairness-aware Integrated Ranking with Constrained Reinforcement Learning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        gal=net(2 * D, 1),
        cr=net(2 * D, 1),
        ir=net(D + 4, 4),
        cq=net(D, 4),
        cost=net(D, 4),
        iq=net(D + 4, 4),
        dual=nn.Embedding(1, 1),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def channel(model, x):
        candidates = items.view(1, 4, 4, D).expand(B, 4, 4, D)
        w = model["gal"](
            t.cat([x[:, None, None].expand_as(candidates), candidates], 3)
        ).softmax(2)
        pooled = (w * candidates).sum(2)
        return model["cr"](t.cat([x[:, None].expand_as(pooled), pooled], 2)).squeeze(2)

    def crr(logits, q, idx):
        adv = q[ix, idx] - (q * logits.softmax(1)).sum(1)
        return (
            F.cross_entropy(logits, idx, reduction="none")
            * adv.detach().clamp(-4, 4).exp()
        ).mean()

    c = a // 4
    cost = ((L // 4) == c[:, None]).float().mean(1)
    lam = F.softplus(m["dual"].weight.squeeze())
    policy = channel(m, u)
    p = channel(z, v).softmax(1)
    loss = 0
    for name, reward in [("cq", y), ("cost", cost)]:
        target = reward + g * (z[name](v) * p).sum(1)
        loss = loss + F.mse_loss(m[name](u)[ix, c], target)
    loss = (
        loss
        + crr(policy, m["cq"](u) - lam * m["cost"](u), c)
        - lam * (cost.mean() - 0.35)
    )

    def cond(x, k):
        return t.cat([x, F.one_hot(k, 4).float()], 1)

    x = cond(u, c)
    nxt = cond(v, c)
    target = y + g * (z["ir"](nxt).softmax(1) * z["iq"](nxt)).sum(1)
    loss = (
        loss
        + F.mse_loss(m["iq"](x)[ix, a % 4], target)
        + crr(m["ir"](x), m["iq"](x), a % 4)
    )
    chosen = policy.argmax(1)
    return loss, 4 * chosen + m["ir"](cond(u, chosen)).argmax(1)


if __name__ == "__main__":
    run("liu2024hifi", build, step)
