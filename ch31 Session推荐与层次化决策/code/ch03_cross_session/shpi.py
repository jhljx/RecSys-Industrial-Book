"""[MOCK] Improving Long-Term Metrics in Recommendation Systems using Short-Horizon Reinforcement Learning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import B, D, N, F, nn, t, items, ix, run, quantiles, regression, choose, net


def build():
    return dict(policy=net(D, N), baseline=net(D, 1))


def step(m, z, u, s, L, a, y, r, v, g, h, progress):
    # Uniform logging and reference policy, two-step windows.
    state = u
    weight = t.ones(B)
    estimate = 0
    for i in range(2):
        act = t.randint(N, (B,))
        weight = (weight * N * m["policy"](state).softmax(1)[ix, act]).clamp(max=5)
        gain = (state * items[act]).sum(1)
        state = F.normalize(state + 0.2 * items[act])
        estimate = estimate + 0.9**i * weight * gain
    tail = z["baseline"](state).flatten()
    advantage = estimate + 0.81 * weight * tail - z["baseline"](u).flatten()
    # Synthetic continuation label for the reference value fit.
    ref = F.mse_loss(m["baseline"](u).flatten(), (u @ items.T).mean(1) / 0.1)
    return ref - advantage.mean(), m["policy"](u).argmax(1)


if __name__ == "__main__":
    run("mazoure2021improving", build, step)
