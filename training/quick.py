"""Cheaper development only. Formal evaluation always uses evaluate.py unchanged."""

import json
import sys
from pathlib import Path

from brain_act.policy import load
from evaluate import run_trial, schedule
from sim import Sim
from task import layout


def main(name):
    seed, fruits = schedule(True)
    out = Path("runs") / f"light-{name}"
    out.mkdir(exist_ok=True, parents=True)
    s = Sim(light_render=True)
    actor = load(Path("checkpoints") / f"{name}.npz")
    trials = []
    try:
        for i, fruit in enumerate(fruits):
            layout(s, seed, i, fruit)
            result = run_trial(s, actor, fruit, out / f"{i:02d}.npz")
            trials.append(dict(index=i, **result))
            print(
                i,
                fruit,
                result["success"],
                result["steps"],
                [round(c["center_error_mm"], 2) for c in result["cells"]],
            )
            (out / "results.json").write_text(
                json.dumps(
                    {"development": True, "light_render": True, "trials": trials},
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        s.close()
    print("wins", sum(t["success"] for t in trials))


if __name__ == "__main__":
    main(sys.argv[1])
