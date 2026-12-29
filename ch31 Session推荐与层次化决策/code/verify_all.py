"""Run each [MOCK] training entry and its invalid-input check."""
import json
import math
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "paper-coverage.json").read_text(encoding="utf-8"))
    for paper in manifest["papers"]:
        if paper["status"] != "implemented":
            continue
        for case in paper["runs"]:
            result = subprocess.run(
                [sys.executable, "-B", *case["argv"]], cwd=root, timeout=case["timeout"],
                text=True, capture_output=True,
            )
            if (result.returncode != case["expected_exit"]
                    or case.get("output_contains", "") not in result.stdout + result.stderr):
                raise RuntimeError((case["argv"], result.stdout, result.stderr))
            if case["kind"] == "normal":
                row = json.loads(result.stdout.strip().splitlines()[-1])
                train = row["training"]
                if (row["paper"] != paper["citation"] or row["status"] != "ok"
                        or not train["steps"] > 0 or not train["parameter_delta"] > 0
                        or not math.isfinite(train["parameter_delta"])
                        or not row["metrics"] or not all(map(math.isfinite, row["metrics"].values()))):
                    raise ValueError(row)
                print(json.dumps(row), flush=True)
            else:
                print(paper["citation"], "boundary OK", flush=True)


if __name__ == "__main__":
    main()
