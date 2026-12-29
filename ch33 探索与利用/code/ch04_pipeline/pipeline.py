"""[MOCK] Trace a protected exploration slot through one request."""
import numpy as np


def serve(score, uncertainty, eligible, rng, budget, quota=2, bonus=.3):
    pool = np.flatnonzero(eligible)
    ordered = pool[np.argsort(-score[pool])]
    if len(pool) < 3 or budget <= 0 or quota <= 0:
        return ordered[:2], budget
    # Reserve one blend slot; do not bill candidates lost in pre-ranking.
    tail = ordered[2:]
    channel = rng.choice(tail, size=min(6, len(tail)), replace=False)
    shortlist = channel[:quota]
    explore = shortlist[np.argmax(score[shortlist] + bonus * uncertainty[shortlist])]
    return np.array([ordered[0], explore]), budget - 1


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    budget = 2
    for request in range(4):
        display, budget = serve(rng.random(20), rng.random(20),
                                rng.random(20) > .25, rng, budget)
        print(request, display, budget)
