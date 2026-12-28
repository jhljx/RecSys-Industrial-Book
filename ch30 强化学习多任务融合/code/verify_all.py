"""Run actual normal and rejected CLI paths with bounded subprocess timeouts."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    cases = [(["reward_mdp.py"], 0),
             (["reward_mdp.py", "--mode", "request"], 0),
             (["reward_mdp.py", "--scenario", "missing-next"], 2),
             (["reward_mdp.py", "--scenario", "zero-credit"], 2),
             (["multi_critic.py"], 0),
             (["multi_critic.py", "--floor", "0"], 0),
             (["multi_critic.py", "--floor", "5"], 2),
             (["pareto_group.py"], 0),
             (["pareto_group.py", "--scenario", "stationary"], 0),
             (["pareto_group.py", "--scenario", "tied"], 0),
             (["pareto_group.py", "--concentration", "0"], 2),
             (["pareto_group.py", "--group-size", "1"], 2)]
    for arguments, expected in cases:
        result = subprocess.run([sys.executable, "-B", *arguments], cwd=root,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=15)
        if result.returncode != expected:
            raise RuntimeError(f"{arguments}: expected {expected}, got {result.returncode}: {result.stderr}")
        if expected == 0:
            payload = json.loads(result.stdout)
            if arguments[0] == "multi_critic.py":
                assert payload["constraint_satisfied"]
            if arguments[0] == "pareto_group.py" and "tied" not in arguments:
                assert payload["group"]["final_expected_utility"] > payload["group"]["initial_expected_utility"]
        else:
            assert "invalid input:" in result.stderr
        print(f"PASS exit={result.returncode}: {' '.join(arguments)}")
        if expected != 0:
            print(result.stderr.strip())
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(root), "-p", "test*.py"],
                            cwd=root, timeout=30)
    if result.returncode:
        raise SystemExit(result.returncode)
    print(f"Verified {len(cases)} real CLI paths and mechanism tests.")


if __name__ == "__main__":
    main()
