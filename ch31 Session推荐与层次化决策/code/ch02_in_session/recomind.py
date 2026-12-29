"""[MOCK] RecoMind: A Reinforcement Learning Framework for Optimizing In-Session User Satisfaction in Recommendation Systems."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(sim=net(2 * D, 3), q=net(D, N))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    pred = m["sim"](t.cat([u, items[a]], 1))
    sim = F.binary_cross_entropy_with_logits(
        pred, t.stack([y, (g == 0).float(), s[ix, a].sigmoid()], 1)
    )
    state = u
    loss = sim + F.mse_loss(m["q"](u)[ix, a], r + g * z["q"](v).amax(1))
    alive = t.ones(B)
    for _ in range(3):
        act = m["q"](state).argmax(1)
        click, exit_p, dwell = (
            z["sim"](t.cat([state, items[act]], 1)).sigmoid().unbind(1)
        )
        nxt = F.normalize(state + (click - 0.5)[:, None] * items[act])
        target = click + dwell - exit_p + 0.9 * (1 - exit_p) * z["q"](nxt).amax(1)
        loss = loss + (alive * (m["q"](state)[ix, act] - target).square()).mean()
        alive = alive * (1 - exit_p)
        state = nxt
    return loss, m["q"](u).argmax(1)


if __name__ == "__main__":
    run("ayed2025recomind", build, step)
