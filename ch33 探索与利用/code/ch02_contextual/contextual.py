"""[MOCK] Train shared LinUCB, then evaluate the frozen policy on independent logs."""
import numpy as np


def select(x, gram, b, alpha=0.6):
    prediction = x @ np.linalg.solve(gram, b)
    variance = (x * np.linalg.solve(gram, x.T).T).sum(1)
    return (prediction + alpha * np.sqrt(variance.clip(min=0))).argmax()


def evaluate(old, target, actions, rewards):
    if np.any((target > 0) & (old <= 0)):
        raise ValueError("target outside logging support")
    idx = np.arange(len(actions)), actions
    if np.any(old[idx] <= 0):
        raise ValueError("invalid logged propensity")
    weights = target[idx] / old[idx]
    if not weights.any():
        raise ValueError("no matching observations")
    total = weights @ rewards
    return dict(ips=total / len(actions), snips=total / weights.sum(),
                ess=weights.sum() ** 2 / (weights @ weights))


def simulate(n=4000):
    rng = np.random.default_rng(19)
    # Intercept and user/item interaction: opposite users prefer opposite items.
    x = np.array([[[1., -1], [1., 1]], [[1., 1], [1., -1]]])
    rates = x @ np.array([.4, .25])
    gram, b = np.eye(2), np.zeros(2)
    for user in rng.integers(2, size=n):
        arm = select(x[user], gram, b)
        features = x[user, arm]
        click = rng.random() < rates[user, arm]
        gram += np.outer(features, features)
        b += features * click
    users = rng.integers(2, size=n)
    target = np.eye(2)[[select(row, gram, b) for row in x]][users]
    old = np.tile([.75, .25], (n, 1))
    actions = rng.choice(2, size=n, p=old[0])
    rewards = rng.random(n) < rates[users, actions]
    return dict(oracle=(rates[users] * target).sum(1).mean(),
                **evaluate(old, target, actions, rewards))


if __name__ == "__main__":
    print(simulate())
