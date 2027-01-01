"""Read-only post-trial inspection of old reference pilots. No control imports this."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from evaluate import checksum, write
from library_trial import KitTask
from reference_policy import load
from reference_protocol import schedule
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_turn_audit import episode
from training.vegetables import ARCHIVE, MANIFEST


@torch.inference_mode()
def inspect(probe=None):
    prepare()
    out = []
    for mode in (57, 59):
        folder = Path(f"outputs/library/k{mode}")
        protocol = (
            schedule()
            if mode == 57
            else schedule((ARCHIVE, MANIFEST), Path("outputs/library/k58"))
        )
        assert checksum(protocol.weights) == protocol.digest
        net = load(protocol.weights)
        observer = probe(mode) if probe else None
        sim = protocol.environment()
        rig = RandomMount(sim)
        try:
            for index in range(3):
                path = folder / f"{index:02}.npz"
                row = json.loads(path.with_suffix(".json").read_text())
                assert checksum(path) == row["trace_sha256"]
                task = KitTask(row["label"], [v["identity"] for v in row["cards"]])
                print(row["command"], row["success"], flush=True)
                with np.load(path) as log:
                    q = log["qpos"]
                    records = []
                    prior = None
                    for t, event, g in row["decisions"] + [[len(q) - 1, "end", None]]:
                        sim.data.qpos[:] = q[t]
                        mujoco.mj_forward(sim.model, sim.data)
                        score = task.score(
                            sim,
                            np.asarray(row["site"]),
                            q[: t + 1],
                            log,
                            row["decisions"],
                        )
                        placed = score["placed"]
                        part = next(
                            (
                                x
                                for x in score["cards"]
                                if x["wanted"] and x["part"] == prior
                            ),
                            {},
                        )
                        print(
                            t,
                            event,
                            g and g[0],
                            "ok",
                            placed,
                            "prior",
                            prior,
                            "error",
                            round(part.get("center_mm", -1), 2),
                            round(part.get("yaw_deg", -1), 2),
                            part.get("face"),
                            "want",
                            task.face,
                        )
                        records.append(
                            {
                                "tick": t,
                                "event": event,
                                "goal": g,
                                "placed": placed,
                                "prior": part,
                            }
                        )
                        prior = g[0] if g else None
                    points = episode(
                        sim,
                        rig,
                        net.act.core,
                        dict(row, command=task.command),
                        log,
                        memory=net.act.memory,
                        observer=observer,
                    )
                    print(
                        "probes",
                        len(points),
                        "errors",
                        [
                            (
                                a["tick"],
                                a["part"],
                                a["held"],
                                a["pose"],
                                a["read"],
                                a["mode"],
                            )
                            for a in points
                            if not a["valid"] or a["read"] != a["pose"]
                        ],
                        flush=True,
                    )
                    out.append(
                        {
                            "set": mode,
                            "index": index,
                            "command": row["command"],
                            "steps": records,
                            "readings": points,
                        }
                    )
        finally:
            sim.close()
    if not probe:
        write(Path("experiments/unseen/results/u01.json"), out)
    return out


if __name__ == "__main__":
    inspect()
