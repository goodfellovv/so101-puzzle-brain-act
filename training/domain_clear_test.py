"""Measure the learned choice to clear a board and its physical result."""

import json
from pathlib import Path

import numpy as np
import torch

from brain_act.transfer import load
from sim import CUBES, Sim
from task import COMMANDS, on_table
from training.domain_probe import DEV, arrange, observe, probe, step


@torch.inference_mode()
def trial(s, actor, fruit):
    actor.reset()
    original = np.stack([s.data.body(n).xpos.copy() for n in CUBES])
    first = actor(observe(s, fruit))
    choice = actor.decision
    row = {"choice": choice, "success": False}
    if choice[0] != "clear":
        return row
    step(s, first)
    for _ in range(10):
        if not actor.pending:
            break
        action = actor(observe(s, fruit))
        if actor.decision[0] != "continue":
            row["abort"] = actor.decision
            return row
        step(s, action)
    pos = np.stack([s.data.body(n).xpos.copy() for n in CUBES])
    drift = float(max(np.linalg.norm(pos[c] - original[c]) for c in (0, 2, 3)) * 1000)
    x, y = pos[1, :2]
    sep = np.linalg.norm(pos[[0, 2, 3], :2] - [x, y], axis=1).min()
    usable = 0.1 <= x <= 0.32 and 0.082 <= abs(y) <= 0.125 and sep >= 0.060
    row.update(
        xy_mm=(pos[1, :2] * 1000).round(2).tolist(),
        drift_mm=round(drift, 3),
        success=bool(
            choice[1] == 1
            and usable
            and drift <= 2
            and on_table(s, s.data.body(CUBES[1]))
        ),
    )
    return row


def main():
    actor = load("checkpoints/S07.pt")
    s = Sim(light_render=True)
    records = {}
    try:
        for group in ("board", "blocked", "control", "close"):
            trials = records[group] = []
            for i in range(12):
                fruit = list(COMMANDS)[i % 6]
                arrange(s, DEV, i, group, fruit)
                if group == "close":
                    r = probe(s, actor, fruit)
                    r["success"] = r["clean"]
                else:
                    r = trial(s, actor, fruit)
                    if group == "control":
                        r["success"] = r["choice"][0] == "pick"
                trials.append(r)
            print(group, sum(t["success"] for t in trials), "/ 12", flush=True)
            Path("outputs/transfer/S07.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
    finally:
        s.close()


if __name__ == "__main__":
    main()
