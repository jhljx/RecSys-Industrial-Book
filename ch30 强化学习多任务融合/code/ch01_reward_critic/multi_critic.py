"""[MOCK] Independent tabular critics and a primary objective with a guardrail.

Fit vector returns, update a nonnegative dual variable, then evaluate all tiny
policies exactly. This is a teaching combination, not RMTL or TSCAC replication.
"""
from __future__ import annotations

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
import itertools
import json
import math
import random

from ch01_reward_critic.reward_mdp import Transition, td_target

# Two request states and three fusion configurations. Scores pick one item;
# synthetic feedback is separate from the upstream prediction scores.
WEIGHTS = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
PREDICTIONS = [[(0.95, 0.1), (0.7, 0.65), (0.15, 0.95)],
               [(0.9, 0.15), (0.65, 0.7), (0.1, 0.9)]]
FEEDBACK = [[(1.0, 0.1), (0.7, 0.7), (0.25, 1.0)],
            [(0.9, 0.2), (0.65, 0.75), (0.2, 0.95)]]


def reward(state: int, action: int) -> tuple[float, float]:
    """Rank three synthetic items, then reveal watch and interaction feedback."""
    weights = WEIGHTS[action]
    item = max(range(3), key=lambda i: sum(x * w for x, w in zip(PREDICTIONS[state][i], weights)))
    return FEEDBACK[state][item]


def policy_return(policy: tuple[int, int], gamma: float = 0.9) -> tuple[float, float]:
    """Evaluate the two-request, truly terminated episode exactly."""
    first, last = reward(0, policy[0]), reward(1, policy[1])
    return tuple(first[m] + gamma * last[m] for m in range(2))


def dual_update(multiplier: float, auxiliary: float, floor: float, rate: float = 0.2) -> float:
    """Increase penalty when the lower-bound auxiliary constraint is violated."""
    return max(0.0, multiplier + rate * (floor - auxiliary))


def fit_critics(steps: int, gamma: float, seed: int) -> list[list[list[float]]]:
    """Independent task tables with frozen batch targets and terminal masking."""
    if steps < 1 or not 0 <= gamma <= 1:
        raise ValueError("steps must be positive and gamma must be in [0,1]")
    rng = random.Random(seed)
    q = [[[0.0 for _ in WEIGHTS] for _ in range(2)] for _ in range(2)]
    # Full action coverage in this tiny offline teaching dataset.
    for _ in range(steps):
        frozen = [[row[:] for row in table] for table in q]
        samples = list(itertools.product(range(2), range(3)))
        rng.shuffle(samples)
        for s, a in samples:
            observed = reward(s, a)
            for m in range(2):
                # State 1 uses a known balanced behavior action for its bootstrap.
                target = td_target(Transition(observed[m], frozen[m][1][1], terminated=s == 1), gamma, "request")
                q[m][s][a] += 0.2 * (target - q[m][s][a])
    return q


def train(steps: int = 120, floor: float = 1.2, gamma: float = 0.9, seed: int = 42) -> dict:
    """Report learned proposal and an explicitly evaluated feasible selection."""
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("auxiliary floor must be finite and nonnegative")
    q = fit_critics(steps, gamma, seed)
    multiplier = 0.0
    violations = 0
    proposal = (0, 0)
    for _ in range(steps):
        proposal = tuple(max(range(3), key=lambda a: q[0][s][a] + multiplier * q[1][s][a]) for s in range(2))
        auxiliary = policy_return(proposal, gamma)[1]
        violations += auxiliary < floor
        multiplier = dual_update(multiplier, auxiliary, floor)
    evaluated = [(p, policy_return(p, gamma)) for p in itertools.product(range(3), repeat=2)]
    feasible = [(p, values) for p, values in evaluated if values[1] >= floor]
    if not feasible:
        raise ValueError(f"infeasible floor {floor:g}; maximum achievable auxiliary return {max(v[1] for _, v in evaluated):g}")
    selected, values = max(feasible, key=lambda pair: pair[1][0])
    return {"data": "[MOCK]", "critic_tables": q, "dual": multiplier,
            "training_violations": violations, "learned_proposal": proposal,
            "proposal_return": policy_return(proposal, gamma), "selected_policy": selected,
            "fusion_weights": [WEIGHTS[a] for a in selected],
            "selected_return": values, "auxiliary_floor": floor,
            "constraint_satisfied": values[1] >= floor,
            "selection": "exact finite-policy guardrail; not a dual convergence guarantee"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--floor", type=float, default=1.2)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(json.dumps(train(args.steps, args.floor, args.gamma, args.seed), indent=2))
    except ValueError as exc:
        parser.exit(2, f"invalid input: {exc}\n")


if __name__ == "__main__":
    main()
