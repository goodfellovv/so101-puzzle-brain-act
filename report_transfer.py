"""Offline-only audit of a finished tabletop-v1 run. Never imported by the actor."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim import CUBES, JOINTS, Sim


def returns_to_park(actions, park):
    """Count contiguous blocks ending near the commanded side pose, by duration."""
    rest = np.max(np.abs(actions - park), axis=1) < 1e-4
    transitions = np.flatnonzero(np.diff(np.r_[False, rest, False]))
    spans = transitions.reshape(-1, 2)
    return [int(end) for start, end in spans if end - start >= 2]


def describe(actions, qpos, park):
    ends = returns_to_park(actions, park)
    durations = np.diff([0, *ends])
    pieces = qpos[: len(actions) + 1, len(JOINTS) :].reshape(-1, len(CUBES), 7)
    high = pieces[:, :, 2] > 0.040
    lifts = (np.diff(high.astype(int), axis=0) > 0).sum(axis=0)
    movement = (
        np.max(np.linalg.norm(pieces[:, :, :2] - pieces[:1, :, :2], axis=2), axis=0)
        * 1000
    )
    return {
        "park_end_ticks": ends,
        "park_intervals": durations.tolist(),
        "intervals_305_ticks": int((durations == 305).sum()),
        "intervals_197_ticks": int((durations == 197).sum()),
        "crossings_above_40mm": lifts.tolist(),
        "max_horizontal_motion_mm": movement.round(3).tolist(),
    }


def audit(folder):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    if not report["complete"] or plan.get("distribution") != "tabletop-v1":
        raise ValueError("Expected complete tabletop-v1 logs")
    sim = Sim(render=False)
    try:
        park = sim.model.key(0).ctrl.copy()
    finally:
        sim.close()
    records = []
    for row in report["trials"]:
        idx = row["index"]
        with np.load(folder / f"{idx:02d}.npz", allow_pickle=False) as data:
            metrics = describe(data["action"], data["qpos"], park)
        records.append(
            {
                "index": idx,
                "fruit": plan["fruits"][idx],
                "correct": sum(c["success"] for c in row["cells"]),
                "assembled_and_stopped": row["success"]
                and row["stopped"]
                and row["terminal_decision"] == "stop",
                "terminal": row["terminal_decision"],
                "steps": row["steps"],
                **metrics,
            }
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, ensure_ascii=False))
