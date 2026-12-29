"""[MOCK] Hierarchical Reinforcement Learning for Point of Interest Recommendation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        high=net(D + 1, 2),
        low=net(3 * D, 2),
        rank=net(2 * D, 1),
        attention=net(2 * D, 1),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    def assess(target):
        item = items[target]
        features = t.cat([h, item[:, None].expand_as(h)], 2)
        weights = m["attention"](features).squeeze(-1)

        def rank(mask):
            pooled = (weights.masked_fill(~mask, -1e6).softmax(1)[:, :, None] * h).sum(
                1
            )
            return m["rank"](t.cat([pooled, item], 1)).flatten()

        base = rank(t.ones_like(weights, dtype=t.bool))
        edit, lp = choose(m["high"](t.cat([h.mean(1), base.detach()[:, None]], 1)))
        keep = []
        total = t.zeros_like(item)
        logs = 0
        for event in h.unbind(1):
            drop, logp = choose(m["low"](t.cat([event, item, total], 1)))
            keep.append(drop == 0)
            total = total + event * keep[-1][:, None]
            logs = logs + logp
        mask = t.stack(keep, 1)
        mask[ix, t.randint(6, (B,))] |= ~mask.any(1)
        revised = rank(mask)
        gain = (F.logsigmoid(revised) - F.logsigmoid(base)).detach() * edit
        sim = (h * item[:, None]).sum(2)
        bonus = edit * ((sim * mask).sum(1) / mask.sum(1) - sim.mean(1))
        return (
            t.where(edit.bool(), revised, base),
            base,
            -lp * gain - logs * (gain + bonus),
        )

    pred, base, pg = assess(a)
    loss = F.binary_cross_entropy_with_logits(base if progress < 0.25 else pred, y)
    if progress >= 0.25:
        loss = loss + (pg * y).mean()
    with t.no_grad():
        pick = t.stack([assess(t.full_like(a, i))[0] for i in range(N)], 1).argmax(1)
    return loss, pick


if __name__ == "__main__":
    run("xiao2024hierarchical", build, step)
