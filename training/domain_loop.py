"""Log all decisions in development-only physical transfer rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from brain_act.transfer import load
from evaluate import run_trial
from sim import Sim
from task import COMMANDS
from training.domain_probe import DEV, GROUPS, arrange


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="S03")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--group", choices=GROUPS, default="mixed")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actor = load(f"checkpoints/{args.model}.pt")
    s = Sim(light_render=not args.full)
    output = args.out
    output.mkdir(exist_ok=True, parents=True)
    results = []

    def trace(obs):
        chunk = actor(obs)
        if actor.decision[0] != "continue":
            events.append(actor.decision)
        return chunk

    trace.reset = actor.reset
    try:
        for i in range(args.start, args.start + args.count):
            fruit = list(COMMANDS)[i % 6]
            arrange(s, DEV, i, args.group, fruit)
            events = []
            result = run_trial(s, trace, fruit, output / f"{i:02d}.npz")
            cells = sum(int(c["success"]) for c in result["cells"])
            win = result["success"] and actor.decision == ("stop",)
            print(
                i,
                fruit,
                win,
                cells,
                result["steps"],
                actor.decision,
                events.count(("repeat",)),
                np.round([c["center_error_mm"] for c in result["cells"]], 2),
                flush=True,
            )
            results.append(
                {"events": events, "trial": result, "win": win, "correct": cells}
            )
            (output / "summary.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n"
            )
    finally:
        s.close()
    print(
        "development wins",
        sum(t["win"] for t in results),
        "cells",
        sum(t["correct"] for t in results),
    )


if __name__ == "__main__":
    main()
