"""Convert explicit request JSONL into versioned NPZ, or export [MOCK] fixtures.

No sample gets a terminal flag merely because a log file ended. Incomplete
nonterminal successors are rejected rather than silently converted to done=1.
"""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import numpy as np
import torch
from common import Requests, synthetic, load_npz


def prepare(rows):
    if not rows: raise ValueError("empty request logs")
    rows = sorted(rows, key=lambda r: (str(r["user_id"]), r["timestamp"]))
    records = []
    for i, row in enumerate(rows):
        next_row = rows[i+1] if i+1 < len(rows) and rows[i+1]["user_id"] == row["user_id"] else None
        if next_row and next_row["timestamp"] <= row["timestamp"]:
            raise ValueError("timestamps must strictly increase per user")
        terminated = row.get("terminated")
        if not isinstance(terminated, bool): raise ValueError("explicit boolean terminated required")
        if not terminated and next_row is None: raise ValueError("nonterminal successor missing: censored user must be excluded or completed")
        session_end = terminated or row["session_id"] != next_row["session_id"]
        mature = bool(next_row) or bool(row.get("return_mature", False))
        gap = ((next_row["timestamp"]-row["timestamp"]) if next_row and session_end else row.get("gap", 0.))
        record = {f.name: row[f.name] for f in fields(Requests) if f.name not in {"next_state", "done", "session_end", "mature", "gap"}}
        record.update(next_state=([0.]*8 if terminated else next_row["state"]), done=float(terminated),
                      session_end=float(session_end), mature=float(mature), gap=float(gap))
        record["next_selected_item"] = [0.]*8 if terminated else next_row["items"][next_row["chosen"]]
        record["next_scores"] = np.zeros((12, 4)) if terminated else next_row["scores"]
        records.append(record)
    return {name: np.asarray([r[name] for r in records]) for name in records[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if bool(args.input) == args.mock: p.error("choose --input or --mock")
    try:
        if args.mock:
            data = synthetic(args.samples, args.seed)
            arrays = {f.name: getattr(data, f.name).numpy() for f in fields(data)}
            arrays["next_selected_item"] = torch.roll(data.items[torch.arange(len(data)), data.chosen], -1, 0).numpy()
            arrays["next_scores"] = torch.roll(data.scores, -1, 0).numpy()
            arrays["next_selected_item"][data.done.bool().numpy()] = 0
            arrays["next_scores"][data.done.bool().numpy()] = 0
        else:
            arrays = prepare([json.loads(line) for line in args.input.read_text().splitlines() if line.strip()])
        if args.output.exists(): raise ValueError("output already exists; choose a new path")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Validate before final output. Never leave invalid final data on failure.
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)/"data.npz"
            np.savez_compressed(temporary, **arrays); load_npz(temporary)
            args.output.write_bytes(temporary.read_bytes())
        print(json.dumps({"status": "ok", "requests": len(arrays["state"]), "mock": args.mock, "output": str(args.output)}))
    except (ValueError, KeyError, OSError) as error:
        p.error(str(error))


if __name__ == "__main__": main()
