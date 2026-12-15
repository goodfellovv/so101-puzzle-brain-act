"""Fixed development layouts with a lighter visual mesh. No acceptance here."""

import json
import sys
from pathlib import Path

from brain_act.hierarchy import load
from evaluate import run_trial, schedule
from sim import Sim
from task import layout


def check(name):
    seed, fruits = schedule(True)
    out = Path("runs") / f"light-{name}"
    out.mkdir(parents=True, exist_ok=False)
    actor = load(Path("checkpoints") / f"{name}.pt")
    s = Sim(light_render=True)
    rows = []
    try:
        for i, fruit in enumerate(fruits):
            decisions = []

            def trace(ob, decisions=decisions):
                a = actor(ob)
                decisions.append(actor.decision)
                return a

            trace.reset = actor.reset
            layout(s, seed, i, fruit)
            result = run_trial(s, trace, fruit, out / f"{i:02d}.npz")
            print(
                i,
                fruit,
                result["success"],
                result["steps"],
                [round(c["center_error_mm"], 2) for c in result["cells"]],
                decisions,
            )
            rows.append(dict(index=i, decisions=decisions, **result))
            (out / "results.json").write_text(
                json.dumps(
                    {"development": True, "light_render": True, "trials": rows},
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        s.close()
    print(
        "wins",
        sum(t["success"] for t in rows),
        "cells",
        sum(c["success"] for t in rows for c in t["cells"]),
    )


if __name__ == "__main__":
    check(sys.argv[1])
