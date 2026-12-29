"""[MOCK] MaHRL: Multi-goals Abstraction Based Deep Hierarchical Reinforcement Learning for Recommendations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(
        high=net(D, 2 * D), low=net(2 * D, D), hq=net(3 * D, 2), lq=net(3 * D, 1)
    )


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    goals = m["high"](u).reshape(B, 2, D)
    logged = items[L].reshape(B, 2, 2, D).mean(2)
    gains = s.gather(1, L).reshape(B, 2, 2).sum(2)
    gains[:, 1] += 0.6 * gains[:, 0]
    high_target = gains + g[:, None] ** 4 * z["hq"](t.cat([v, z["high"](v)], 1))
    loss = (
        F.mse_loss(m["hq"](t.cat([u, logged.flatten(1)], 1)), high_target)
        - 0.1 * m["hq"](t.cat([u, goals.flatten(1)], 1)).mean()
    )
    state = u
    for i, act in enumerate(L.unbind(1)):
        goal = logged[:, i // 2]
        cond = t.cat([state, goal], 1)
        action = m["low"](cond)
        if i == 0:
            pick = (m["low"](t.cat([u, goals[:, 0]], 1)) @ items.T).argmax(1)
        reward = s[ix, act] + 0.3 * F.cosine_similarity(items[act], goal)
        state = F.normalize(state + items[act])
        nxt = t.cat([state, logged[:, min((i + 1) // 2, 1)]], 1)
        target = (
            reward + g * (i < 3) * z["lq"](t.cat([nxt, z["low"](nxt)], 1)).flatten()
        )
        loss = (
            loss
            + F.mse_loss(m["lq"](t.cat([cond, items[act]], 1)).flatten(), target)
            - 0.1 * m["lq"](t.cat([cond, action], 1)).mean()
        )
    return loss, pick


if __name__ == "__main__":
    run("zhao2020mahrl", build, step)
