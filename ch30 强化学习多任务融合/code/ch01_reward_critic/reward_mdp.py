"""[MOCK] Reward scaling, delayed credit, terminal masks and session discounts.

CPU-only teaching mechanics, not a paper reproduction or causal estimator.
"""
from __future__ import annotations

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Transition:
    """A missing successor is censored data, not evidence of termination."""
    reward: float
    next_value: float | None
    session_end: bool = False
    terminated: bool = False


def td_target(t: Transition, gamma: float = 0.9, mode: str = "cross_session") -> float:
    """Bootstrap across sessions; mask only true MDP termination."""
    if not 0 <= gamma <= 1 or mode not in {"cross_session", "request"}:
        raise ValueError("gamma must be in [0,1] and mode must be request or cross_session")
    if not math.isfinite(t.reward):
        raise ValueError("reward must be finite")
    if t.terminated:
        return t.reward
    if t.next_value is None or not math.isfinite(t.next_value):
        raise ValueError("nonterminal successor missing: quarantine censored transition")
    discount = gamma if mode == "request" or t.session_end else 1.0
    return t.reward + discount * t.next_value


def normalize_watch(seconds: float, reference: float = 60.0) -> float:
    """Bound a heavy-tailed watch signal with a fixed, versioned reference."""
    if not math.isfinite(seconds) or seconds < 0 or not math.isfinite(reference) or reference <= 0:
        raise ValueError("watch must be nonnegative and reference positive, both finite")
    return min(math.log1p(seconds) / math.log1p(reference), 1.0)


def retention_cost(hours: float, probability: float, threshold: float = 24.0,
                   cap: float = 3.0, epsilon: float = 0.01) -> float:
    """Normalize return delay as a COST; smaller is better, unlike watch reward."""
    if not all(math.isfinite(x) for x in (hours, probability, threshold, cap, epsilon)):
        raise ValueError("retention inputs must be finite")
    if hours < 0 or not 0 <= probability <= 1 or threshold <= 0 or cap <= 0 or epsilon <= 0:
        raise ValueError("invalid retention normalization parameters")
    return min(hours / max((1 - probability) * threshold, epsilon), cap)


def allocate_delayed(total: float, eligibility: list[float]) -> list[float]:
    """Conserve one delayed event; eligibility is an assumed credit heuristic."""
    if not math.isfinite(total) or not eligibility or any(not math.isfinite(x) or x < 0 for x in eligibility):
        raise ValueError("finite event and nonempty nonnegative eligibility required")
    mass = sum(eligibility)
    if mass == 0:
        raise ValueError("no eligible request: leave event unattributed")
    return [total * x / mass for x in eligibility]


def demo(gamma: float = 0.9, mode: str = "cross_session") -> dict:
    """Return observable scales and targets for a fixed synthetic trajectory."""
    feedback = [2.0, 20.0, 2000.0]
    credit = allocate_delayed(1.0, [0.2, 0.3, 0.5])
    transitions = [Transition(0.2, 2.0), Transition(0.3, 2.0, session_end=True),
                   Transition(0.5, 999.0, terminated=True)]
    targets = [td_target(t, gamma, mode) for t in transitions]
    return {"data": "[MOCK]", "watch_raw": feedback,
            "watch_scaled": [normalize_watch(x) for x in feedback],
            "delayed_credit": credit, "credit_total": sum(credit),
            "retention_cost": retention_cost(12, 0.5), "mode": mode,
            "targets": targets, "terminal_masked": targets[-1] == 0.5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--mode", choices=["cross_session", "request"], default="cross_session")
    parser.add_argument("--scenario", choices=["normal", "missing-next", "zero-credit"], default="normal")
    args = parser.parse_args()
    try:
        if args.scenario == "missing-next":
            td_target(Transition(1.0, None), args.gamma, args.mode)
        elif args.scenario == "zero-credit":
            allocate_delayed(1.0, [0.0, 0.0])
        print(json.dumps(demo(args.gamma, args.mode), indent=2))
    except ValueError as exc:
        parser.exit(2, f"invalid input: {exc}\n")


if __name__ == "__main__":
    main()
