"""Light-render physics check on development layouts, separated from acceptance."""

import argparse
from pathlib import Path

import numpy as np

from brain_act.free_vla import load
from evaluate import run_trial, schedule
from free_layout import layout
from sim import Sim
from task import COMMANDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="VLA3")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    actor = load("checkpoints/" + args.name + ".pt")
    seed, _ = schedule(True)
    s = Sim(light_render=not args.full)
    output = Path("runs") / (
        "development-free-" + args.name + ("-full" if args.full else "")
    )
    output.mkdir(exist_ok=True, parents=True)
    wins = 0
    cells = 0

    def trace(obs):
        chunk = actor(obs)
        if actor.decision[0] != "continue":
            print(
                actor.decision,
                actor.board_view
                if actor.decision[0] in ("pick", "stop", "reject")
                else int(actor.view)
                if actor.view is not None
                else "-",
            )
        return chunk

    trace.reset = actor.reset
    try:
        for i in range(args.start, args.start + args.count):
            fruit = list(COMMANDS)[i % 6]
            print("trial", i, fruit)
            layout(s, seed, i, fruit)
            r = run_trial(s, trace, fruit, output / f"{i:02d}.npz")
            correct = sum(c["success"] for c in r["cells"])
            ok = r["success"] and actor.decision == ("stop",)
            print(
                "result",
                i,
                fruit,
                ok,
                "cells",
                correct,
                "steps",
                r["steps"],
                "mm",
                np.round([c["center_error_mm"] for c in r["cells"]], 2),
            )
            cells += correct
            wins += int(ok)
    finally:
        s.close()
    print("wins", wins, "cells", cells)


if __name__ == "__main__":
    main()
