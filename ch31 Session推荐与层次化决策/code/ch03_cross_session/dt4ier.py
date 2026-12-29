"""[MOCK] Sequential Recommendation for Optimizing Both Immediate Feedback and Long-term Retention."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        returns=nn.Linear(2, D),
        decoder=nn.TransformerEncoderLayer(D, 2, 32, dropout=0, batch_first=True),
        head=nn.Linear(D, N),
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    clicks = (s.gather(1, L) > 0.28).float()
    retention = (g > 0).float()[:, None].expand_as(clicks)
    rtg = clicks.flip(1).cumsum(1).flip(1)
    states = t.cat([u[:, None], items[L[:, :-1]]], 1)

    def predict(goals):
        tokens = states + m["returns"](goals)
        mask = t.ones(4, 4, dtype=t.bool).triu(1)
        return m["head"](m["decoder"](tokens, src_mask=mask))

    logits = predict(t.stack([rtg, retention], 2))
    desired = t.tensor([3.0, 1.0]).expand(B, 4, 2)
    return F.cross_entropy(logits.transpose(1, 2), L), predict(desired)[:, 0].argmax(1)


if __name__ == "__main__":
    run("liu2024sequential", build, step)
