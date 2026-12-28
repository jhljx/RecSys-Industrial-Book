"""[MOCK] Two-objective Pareto coordination and group-relative policy search.

Analytic minimum-norm gradients, bounded backtracking, Dirichlet action-library
exploration and clipped categorical updates expose mechanics without a GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
import json
import math
import random


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def min_norm(g1: list[float], g2: list[float]) -> tuple[float, list[float]]:
    """Solve the two-task simplex problem exactly, including identical gradients."""
    if not g1 or len(g1) != len(g2) or any(not math.isfinite(x) for x in g1 + g2):
        raise ValueError("equal nonempty finite gradients required")
    diff = [a - b for a, b in zip(g1, g2)]
    denominator = dot(diff, diff)
    weight = 0.5 if denominator == 0 else min(1.0, max(0.0, -dot(g2, diff) / denominator))
    return weight, [weight * a + (1 - weight) * b for a, b in zip(g1, g2)]


def losses(point: list[float]) -> list[float]:
    return [0.5 * ((point[0] - 1)**2 + point[1]**2),
            0.5 * ((point[0] + 1)**2 + point[1]**2)]


def pareto_demo(stationary: bool = False) -> dict:
    """Use a shared two-parameter model and reject finite steps hurting a task."""
    point = [0.0, 0.0] if stationary else [0.0, 2.0]
    before = losses(point)
    weight, direction = min_norm([point[0] - 1, point[1]], [point[0] + 1, point[1]])
    step = 4.0
    trials = 0
    if dot(direction, direction) < 1e-12:
        candidate, step, status = point[:], 0.0, "stationary_no_update"
    else:
        status = "no_acceptable_step"
        candidate = point[:]
        for trials in range(1, 21):
            proposal = [p - step * d for p, d in zip(point, direction)]
            after = losses(proposal)
            if all(new <= old + 1e-12 for new, old in zip(after, before)) and any(new < old - 1e-12 for new, old in zip(after, before)):
                candidate, status = proposal, "common_descent"
                break
            step *= 0.5
        if status == "no_acceptable_step":
            step = 0.0
    return {"point_before": point, "point_after": candidate, "loss_before": before,
            "loss_after": losses(candidate), "weights": [weight, 1 - weight],
            "pareto_reward": -dot(direction, direction), "step": step,
            "backtracking_trials": trials, "status": status}


def advantages(rewards: list[float]) -> list[float]:
    """Population-standardized group rewards; ties carry zero information."""
    if len(rewards) < 2 or any(not math.isfinite(x) for x in rewards):
        raise ValueError("group requires at least two finite rewards")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((x - mean)**2 for x in rewards) / len(rewards))
    return [0.0] * len(rewards) if std < 1e-12 else [(x - mean) / std for x in rewards]


def dirichlet(rng: random.Random, mean: list[float], concentration: float) -> list[float]:
    """Sample normalized Gamma variables; validate and guard underflow."""
    if not math.isfinite(concentration) or concentration <= 0 or not mean or any(not math.isfinite(x) or x <= 0 for x in mean) or abs(sum(mean) - 1) > 1e-9:
        raise ValueError("positive concentration and strictly positive simplex mean required")
    draws = [rng.gammavariate(concentration * x, 1) for x in mean]
    total = sum(draws)
    if total == 0 or not math.isfinite(total):
        raise ValueError("Dirichlet numerical underflow: increase concentration")
    return [x / total for x in draws]


def softmax(logits: list[float]) -> list[float]:
    exp = [math.exp(x - max(logits)) for x in logits]
    return [x / sum(exp) for x in exp]


def clipped_coefficient(ratio: float, advantage: float, clip: float = 0.2) -> float:
    """Derivative multiplier of min(ratio*A, clipped_ratio*A)."""
    if advantage > 0 and ratio > 1 + clip or advantage < 0 and ratio < 1 - clip:
        return 0.0
    return ratio * advantage


def group_search(seed: int = 42, concentration: float = 8.0, group_size: int = 12,
                 tied: bool = False, steps: int = 30) -> dict:
    """Train a categorical policy over a fixed Dirichlet-sampled fusion library."""
    if group_size < 2 or group_size > 1000 or steps < 1 or steps > 10000:
        raise ValueError("group size must be 2..1000 and steps 1..10000")
    rng = random.Random(seed)
    library = [dirichlet(rng, [0.5, 0.5], concentration) for _ in range(8)]
    # Analytic synthetic preference utility, deliberately not observed NDCG.
    utilities = [1.0 if tied else 1 - (w[0] - 0.75)**2 for w in library]
    logits = [0.0] * len(library)
    initial = sum(utilities) / len(utilities)
    zero_groups, clipped = 0, 0
    for _ in range(steps):
        old = softmax(logits)
        chosen = rng.choices(range(len(library)), weights=old, k=group_size)
        relative = advantages([utilities[i] for i in chosen])
        zero_groups += all(x == 0 for x in relative)
        # Multiple epochs keep the sampled old policy fixed, exposing clipping.
        for _ in range(4):
            current = softmax(logits)
            gradient = [0.0] * len(logits)
            for action, advantage in zip(chosen, relative):
                ratio = current[action] / old[action]
                coefficient = clipped_coefficient(ratio, advantage)
                clipped += coefficient == 0 and advantage != 0
                for j in range(len(logits)):
                    gradient[j] += coefficient * ((j == action) - current[j]) / group_size
            logits = [x + 0.2 * g for x, g in zip(logits, gradient)]
    policy = softmax(logits)
    return {"data": "[MOCK]", "concentration": concentration, "library": library,
            "initial_expected_utility": initial, "final_expected_utility": dot(policy, utilities),
            "probabilities": policy, "zero_advantage_groups": zero_groups,
            "clipped_samples": clipped, "scope": "fixed action-library categorical surrogate"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concentration", type=float, default=8.0)
    parser.add_argument("--group-size", type=int, default=12)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--scenario", choices=["normal", "stationary", "tied"], default="normal")
    args = parser.parse_args()
    try:
        print(json.dumps({"pareto": pareto_demo(args.scenario == "stationary"),
                          "group": group_search(args.seed, args.concentration, args.group_size,
                                                args.scenario == "tied", args.steps)}, indent=2))
    except ValueError as exc:
        parser.exit(2, f"invalid input: {exc}\n")


if __name__ == "__main__":
    main()
