"""Measure U137 in two removal scenes and two paired positive controls."""

import json
from pathlib import Path

import numpy as np
import torch

from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_removal import FOREIGN, PRINT, SEED, trial

OUT = Path("outputs/unseen/u138")
CONFIG = ((SEED, PRINT, FOREIGN), (71038901, 879412, 391502))


def pair(env, rig, index, gone):
    dest = OUT / f"{index}-{int(gone)}"
    dest.mkdir(exist_ok=True, parents=True)
    seed, art, other = CONFIG[index]
    env.register(0, art)
    env.register(1, other)
    for name in ("u126", "u137"):
        if not (dest / (name + ".npz")).exists():
            trial(
                env,
                rig,
                name,
                seed=seed,
                artwork=art,
                remove=gone,
                ticks=(1600 if name == "u137" else 60) if gone else 220,
                dest=dest,
            )
    with np.load(dest / "u126.npz") as a, np.load(dest / "u137.npz") as b:
        old, new = json.loads(str(a["row"])), json.loads(str(b["row"]))
        commands = bool(
            len(a["obs"]) >= 54
            and len(b["obs"]) >= 54
            and np.array_equal(a["obs"][:54, :18], b["obs"][:54, :18])
        )
        views = bool(
            len(b["obs"]) >= 55 and np.array_equal(a["hashes"][:55], b["hashes"][:55])
        )
        peak = b["poses"][:, :, 2].max(0)
        lifted = bool(peak[0] >= 0.055 and peak[1:].max() < 0.045)
        unchanged = bool(np.array_equal(a["obs"][:, :18], b["obs"][:, :18]))
        early = bool(old["started"] and new["started"] and commands and views)
        ok = early and (
            new["untouched"] and new["stopped"] and new["steps"] < 1600
            if gone
            else (lifted or unchanged)
        )
        if gone and index == 0:
            with np.load("outputs/unseen/u127/u126.npz") as original:
                np.testing.assert_array_equal(
                    a["obs"], original["obs"][: len(a["obs"])]
                )
                np.testing.assert_array_equal(
                    a["hashes"], original["hashes"][: len(a["obs"])]
                )
        return {
            "index": index,
            "seed": seed,
            "prints": [art, other],
            "removed": gone,
            "commands54": commands,
            "views55": views,
            "lifted": lifted,
            "equal_commands": unchanged,
            "heights": peak.tolist(),
            "old_started": old["started"],
            "new": new,
            "passed": ok,
        }


@torch.inference_mode()
def run():
    prepare()
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        outcomes = []
        for i in range(len(CONFIG)):
            for gone in (True, False):
                row = pair(env, rig, i, gone)
                outcomes.append(row)
                print(row, flush=True)
        passed = all(row["passed"] for row in outcomes)
        (OUT / "summary.json").write_text(
            json.dumps({"passed": passed, "rows": outcomes}, indent=2) + "\n"
        )
        print("passed", passed, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run()
