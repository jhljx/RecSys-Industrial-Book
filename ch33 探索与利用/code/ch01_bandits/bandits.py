"""[MOCK] Compare policies on identical potential click outcomes."""
import numpy as np


def choose(method, wins, counts, rng, epsilon=0.1):
    k = len(counts)
    mean = wins / counts.clip(min=1)
    if method == "epsilon":
        best = mean == mean.max()
        probs = epsilon / k + (1 - epsilon) * best / best.sum()
        return rng.choice(k, p=probs)
    if method == "ucb":
        unseen = np.flatnonzero(counts == 0)
        if unseen.size:
            return unseen[0]
        return np.argmax(mean + np.sqrt(2 * np.log(counts.sum() + 1) / counts))
    if method == "ts":
        return rng.beta(1 + wins, 1 + counts - wins).argmax()
    raise ValueError(method)


def replay(method, rates, outcomes, seed=42):
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(rates), int)
    wins = np.zeros_like(counts)
    for row in outcomes:
        a = choose(method, wins, counts, rng)
        counts[a] += 1
        wins[a] += row[a]  # Only the displayed arm has a mature label.
    return dict(exposures=counts.tolist(), clicks=int(wins.sum()),
                regret=float(counts @ (rates.max() - rates)))


if __name__ == "__main__":
    rates = np.array([.08, .12, .18])
    table = np.random.default_rng(7).random((5000, len(rates))) < rates
    for policy in ("epsilon", "ucb", "ts"):
        print(policy, replay(policy, rates, table))
