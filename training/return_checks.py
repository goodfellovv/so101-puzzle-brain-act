"""Score recorded decision boundaries offline, without modifying the trial."""

import json

import mujoco
import numpy as np

from evaluate import checksum, write
from training.paired_return import FOLDER, CheckScene, kit, require


def inspect(folder=FOLDER):
    trace = folder / "01.npz"
    row = json.loads(trace.with_suffix(".json").read_text())
    plan = json.loads((folder / "intervention.json").read_text())
    require(checksum(trace) == row["trace_sha256"], "record mismatch")
    task = kit()
    sim = CheckScene(render=False)
    report = []
    try:
        with np.load(trace) as record:
            q = record["qpos"]
            events = [(t, name) for t, name, _ in row["decisions"]]
            events.append((plan["at"], "displacement"))
            if not row["stopped"]:
                events.append((row["steps"], "limit"))
            events.append((len(q) - 1, "settled"))
            for t, name in sorted(events):
                sim.data.qpos[:] = q[t]
                mujoco.mj_forward(sim.model, sim.data)
                metrics = task.score(
                    sim, np.array(row["site"]), q[: t + 1], record, row["decisions"]
                )
                part = metrics["cards"][plan["body"]]
                require(part["part"] == plan["part"] and part["wanted"], "wrong part")
                report.append(
                    {
                        "tick": t,
                        "event": name,
                        "top": part["face"],
                        "target": task.face,
                        "center_mm": round(part["center_mm"], 4),
                        "yaw_deg": round(part["yaw_deg"], 4),
                        "placed": metrics["placed"],
                    }
                )
    finally:
        sim.close()
    require(report[-1]["placed"] == row["placed"], "final state mismatch")
    write(folder / "decisions.json", report)
    return report


if __name__ == "__main__":
    for result in inspect():
        print(result)
