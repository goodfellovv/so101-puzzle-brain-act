"""Diagnose displacement before/after opening. No trajectory enters training."""

import json
from pathlib import Path

import numpy as np

from sim import CELL_CENTERS


def inspect():
    for trial in json.loads(Path("experiments/unseen/results/u05.json").read_text()):
        path = Path(f"outputs/library/k{trial['set']}") / f"{trial['index']:02}.npz"
        cards = json.loads(path.with_suffix(".json").read_text())["cards"]
        with np.load(path) as log:
            modes = log["latent"][:, 0].astype(int)
            site = log["site"][0]
            print(trial["command"], site.round(4))
            for r in trial["readings"]:
                if r["mode"] < 5:
                    continue
                t, part = r["tick"], r["part"]
                code = part * 9 + 3 * (modes[t - 1] - 2) + r["mode"] - 5
                index = next(
                    card["body"] for card in cards if card["identity"] == r["held"]
                )
                states = log["qpos"][t : t + 170]
                loc = states[:, 6 + 7 * index : 9 + 7 * index] * 1000
                offset = loc - np.r_[site + CELL_CENTERS[part], 0.01994] * 1000
                opened = np.flatnonzero(states[:, 5] > 0.43)
                if not len(opened):
                    continue
                j = opened[0]
                print(
                    "key",
                    code,
                    "tick",
                    t,
                    "opening",
                    j,
                    "around opening and final mm",
                    offset[[j - 10, j - 5, j, j + 5, -1]].round(2).tolist(),
                )


if __name__ == "__main__":
    inspect()
